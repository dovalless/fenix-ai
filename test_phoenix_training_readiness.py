import array
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import phoenix_pipeline_v2 as pipeline
from phoenix_training_readiness import training_readiness


class ReadinessTests(unittest.TestCase):
    def fixture(self,base):
        with contextlib.redirect_stdout(io.StringIO()):
            run=pipeline.configure(base,base/'input',base/'policy.json',session='ready',seq_len=8)
        for stage in ('corpus','tokens','tokenizer'):(run/stage).mkdir()
        for split in pipeline.SPLITS:
            with pipeline.gzip_writer(run/'corpus'/f'{split}.jsonl.gz') as f:
                f.write(json.dumps(dict(text='example',language='en',task='science'))+'\n')
        corpus_report=dict(hashes={p.name:pipeline.digest(p) for p in (run/'corpus').iterdir()})
        pipeline.save_json(run/'corpus/manifest.json',corpus_report)
        (run/'tokenizer/tokenizer.json').write_text('{}',encoding='utf-8')
        pipeline.save_json(run/'tokenizer/manifest.json',dict(vocab_size=300,
            hashes={'tokenizer.json':pipeline.digest(run/'tokenizer/tokenizer.json')}))
        for split in pipeline.SPLITS:
            values=array.array('H',range(20))
            if __import__('sys').byteorder!='little':values.byteswap()
            (run/'tokens'/f'{split}.bin').write_bytes(values.tobytes())
        manifest=dict(dtype='<u2',tokenizer_sha256=pipeline.digest(run/'tokenizer/tokenizer.json'),
            corpus_manifest_sha256=pipeline.digest(run/'corpus/manifest.json'),
            splits={s:dict(tokens=20,languages={'en':dict(documents=1,tokens=20)}) for s in pipeline.SPLITS},
            hashes={p.name:pipeline.digest(p) for p in (run/'tokens').iterdir()})
        pipeline.save_json(run/'tokens/manifest.json',manifest)
        return run

    def test_detects_coverage_and_reports_without_claiming_general_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp))
            with contextlib.redirect_stdout(io.StringIO()):result=training_readiness(run,pipeline)
            self.assertTrue(result['pilot_data_ready'])
            self.assertFalse(result['general_model_quality_demonstrated'])
            self.assertIn('de',result['underrepresented_languages'])
            self.assertEqual(result['training_documents_by_task'],{'science':1})

    def test_out_of_vocabulary_ids_are_rejected_even_when_file_hash_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp))
            data=run/'tokens/train.bin'
            data.write_bytes(b'\xff\xff'*20)
            manifest=pipeline.read_json(run/'tokens/manifest.json')
            manifest['hashes']['train.bin']=pipeline.digest(data)
            pipeline.save_json(run/'tokens/manifest.json',manifest)
            with self.assertRaisesRegex(RuntimeError,'vocabulario'):training_readiness(run,pipeline)


if __name__=='__main__':unittest.main(verbosity=2)
