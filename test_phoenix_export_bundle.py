"""Synthetic portability tests: no Drive, network, GPU, or user data."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import phoenix_export_bundle as bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='phoenix_bundle_test_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'workspace'
        self.run = self.base / 'training/pipeline_v2/fixture'
        self.package = self.base / 'data/curated/fixture'
        self.run.mkdir(parents=True)
        self.package.mkdir(parents=True)
        def write(path, obj):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj), encoding='utf-8')
        write(self.package/'approved/source.json', {'synthetic': True})
        write(self.package/'publisher_policy.json', dict(type='publisher-selection-v1',
            hashes={'approved/source.json':bundle.sha(self.package/'approved/source.json')}))
        write(self.run/'config.json', dict(base=str(self.base.resolve()),
            source_dir=str((self.package/'approved').resolve()),
            rights_csv=str((self.package/'publisher_policy.json').resolve())))
        write(self.run/'corpus/train.json', {'text':'synthetic'})
        write(self.run/'corpus/manifest.json', dict(config_sha256=bundle.sha(self.run/'config.json'),
            rights_matrix_sha256=bundle.sha(self.package/'publisher_policy.json'), counts={'train':1},
            hashes={'train.json':bundle.sha(self.run/'corpus/train.json')}))
        write(self.run/'tokenizer/tokenizer.json', {'synthetic': True})
        corpus_hash=bundle.sha(self.run/'corpus/manifest.json')
        write(self.run/'tokenizer/manifest.json', dict(vocab_size=32,corpus_manifest_sha256=corpus_hash,
            hashes={'tokenizer.json':bundle.sha(self.run/'tokenizer/tokenizer.json')}))
        (self.run/'tokens').mkdir()
        for split in ('train','validation','test'):
            (self.run/'tokens'/f'{split}.bin').write_bytes(b'\x01\x00')
        write(self.run/'tokens/manifest.json', dict(tokenizer_sha256=bundle.sha(self.run/'tokenizer/tokenizer.json'),
            corpus_manifest_sha256=corpus_hash,splits={s:{'tokens':1} for s in ('train','validation','test')},
            hashes={f'{s}.bin':bundle.sha(self.run/'tokens'/f'{s}.bin') for s in ('train','validation','test')}))
        self.modules={'synthetic_module.py':'value = 42\n'}

    def export(self):
        return bundle.export_bundle(self.run,self.package,self.root/'exports',self.modules)

    def test_roundtrip_reuse_and_excludes_unrelated_files(self):
        (self.base/'secret.txt').write_text('not exported')
        archive=self.export()
        self.assertEqual(archive,self.export())
        manifest=bundle.inspect_bundle(archive)
        self.assertFalse(any('secret' in name for name in manifest['hashes']))
        original=(self.run/'tokens/train.bin').read_bytes()
        (self.run/'tokens/train.bin').unlink()
        run,package,modules=bundle.restore_bundle(archive,self.base)
        self.assertEqual((run/'tokens/train.bin').read_bytes(),original)
        self.assertEqual(package,self.package.resolve())
        self.assertEqual((modules/'synthetic_module.py').read_text(),'value = 42\n')

    def test_source_or_stage_corruption_prevents_export(self):
        (self.run/'tokens/train.bin').write_bytes(b'bad')
        with self.assertRaisesRegex(RuntimeError,'Integridad'):self.export()

    def test_restore_refuses_changed_destination_before_writing(self):
        archive=self.export()
        (self.run/'tokens/train.bin').write_bytes(b'preserve me')
        (self.run/'tokens/test.bin').unlink()
        with self.assertRaisesRegex(RuntimeError,'diferente'):
            bundle.restore_bundle(archive,self.base)
        self.assertFalse((self.run/'tokens/test.bin').exists())
        self.assertEqual((self.run/'tokens/train.bin').read_bytes(),b'preserve me')

    def test_archive_tampering_and_traversal_rejected(self):
        archive=self.export()
        bad=self.root/'tampered.zip'
        with zipfile.ZipFile(archive) as src,zipfile.ZipFile(bad,'w') as dst:
            for name in src.namelist():
                dst.writestr(name,b'changed' if name.endswith('train.bin') else src.read(name))
        with self.assertRaisesRegex(RuntimeError,'modificado'):bundle.inspect_bundle(bad)
        bad=self.root/'traversal.zip'
        with zipfile.ZipFile(bad,'w') as dst:dst.writestr('../escape','bad')
        with self.assertRaises(ValueError):bundle.inspect_bundle(bad)

    def test_base_path_change_refused(self):
        archive=self.export()
        with self.assertRaisesRegex(ValueError,'misma ruta'):
            bundle.restore_bundle(archive,self.root/'another')


if __name__=='__main__':unittest.main(verbosity=2)
