"""Local-session and backup tests use synthetic data, never weights or Drive."""
import json
from pathlib import Path
import unittest
import zipfile

import phoenix_pipeline_v2 as pipe
import phoenix_manual_training as manual
from test_phoenix_pipeline_v2 import CorpusTests


class ManualTrainingTests(unittest.TestCase):
    def setUp(self):
        fixture=CorpusTests('test_splits_dedup_metadata_integrity_and_idempotence')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture=fixture
        self.original=fixture.run
        cfg=pipe.read_json(self.original/'config.json')
        cfg['checkpoint_root']='/content/drive/MyDrive/Phoenix-AI/checkpoints'
        cfg['report_root']='/content/drive/MyDrive/Phoenix-AI/reports'
        pipe.save_json(self.original/'config.json',cfg)
        pipe.prepare(self.original)
        corpus_hash=pipe.digest(self.original/'corpus/manifest.json')
        tokenizer=self.original/'tokenizer';tokenizer.mkdir()
        pipe.save_json(tokenizer/'tokenizer.json',dict(synthetic=True))
        pipe.save_json(tokenizer/'manifest.json',dict(vocab_size=32,train_only=True,
            corpus_manifest_sha256=corpus_hash,hashes={'tokenizer.json':pipe.digest(tokenizer/'tokenizer.json')}))
        tokens=self.original/'tokens';tokens.mkdir()
        for split in pipe.SPLITS:(tokens/(split+'.bin')).write_bytes(b'\x01\x00')
        pipe.save_json(tokens/'manifest.json',dict(dtype='<u2',
            tokenizer_sha256=pipe.digest(tokenizer/'tokenizer.json'),corpus_manifest_sha256=corpus_hash,
            splits={s:{'tokens':1} for s in pipe.SPLITS},hashes={s+'.bin':pipe.digest(tokens/(s+'.bin')) for s in pipe.SPLITS}))
        self.input=fixture.base/'input.zip'
        with zipfile.ZipFile(self.input,'w') as z:z.writestr('synthetic','fixture only')

    def local(self):return manual.prepare_local_session(self.original,pipe)

    def backup(self):
        run=self.local()
        (run/'checkpoints').mkdir(exist_ok=True)
        (run/'checkpoints/last.pt').write_bytes(b'synthetic checkpoint, never torch.load')
        archive=manual.save_local_backup(run,self.input,self.fixture.base/'exports')
        return run,archive

    def test_fork_preserves_source_data_and_links_new_manifests(self):
        before={str(p.relative_to(self.original)):pipe.digest(p) for p in self.original.rglob('*') if p.is_file()}
        run=self.local()
        self.assertEqual(run,self.local())
        cfg=pipe.read_json(run/'config.json')
        self.assertEqual(Path(cfg['checkpoint_root']),run/'checkpoints')
        self.assertEqual(Path(cfg['report_root']),run/'reports')
        for stage in ('corpus','tokenizer','tokens'):
            _,report=pipe.check_artifact(run,stage)
            original=pipe.read_json(self.original/stage/'manifest.json')
            self.assertEqual(report['hashes'],original['hashes'])
        corpus_hash=pipe.digest(run/'corpus/manifest.json')
        self.assertEqual(pipe.read_json(run/'tokenizer/manifest.json')['corpus_manifest_sha256'],corpus_hash)
        self.assertEqual(pipe.read_json(run/'tokens/manifest.json')['corpus_manifest_sha256'],corpus_hash)
        after={str(p.relative_to(self.original)):pipe.digest(p) for p in self.original.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_backup_roundtrip_contains_input_and_restores_checkpoint(self):
        run,archive=self.backup()
        dataset,backup=manual.dataset_from_upload(archive,self.fixture.base/'scratch')
        self.assertEqual(pipe.digest(dataset),pipe.digest(self.input))
        self.assertEqual(backup,archive)
        (run/'checkpoints/last.pt').unlink()
        manual.restore_local_checkpoints(archive,run)
        self.assertEqual((run/'checkpoints/last.pt').read_bytes(),b'synthetic checkpoint, never torch.load')

    def test_changed_existing_checkpoint_is_preserved(self):
        run,archive=self.backup()
        path=run/'checkpoints/last.pt';path.write_bytes(b'preserve this')
        with self.assertRaisesRegex(RuntimeError,'diferente'):manual.restore_local_checkpoints(archive,run)
        self.assertEqual(path.read_bytes(),b'preserve this')

    def test_tampered_backup_rejected(self):
        run,archive=self.backup()
        corrupt=archive.with_name('corrupt.zip')
        with zipfile.ZipFile(archive) as src,zipfile.ZipFile(corrupt,'w') as dst:
            for name in src.namelist():dst.writestr(name,b'bad' if name=='checkpoints/last.pt' else src.read(name))
        with self.assertRaisesRegex(RuntimeError,'modificado'):manual.inspect_manual_backup(corrupt)

    def test_no_backup_before_first_checkpoint(self):
        with self.assertRaisesRegex(RuntimeError,'No hay checkpoint'):
            manual.save_local_backup(self.local(),self.input,self.fixture.base/'exports')


if __name__=='__main__':unittest.main(verbosity=2)
