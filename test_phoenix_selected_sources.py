import contextlib
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import phoenix_pipeline_v2 as pipeline
from phoenix_selected_sources import transform,sha,activate_selected,collect_selected,gzip_writer


class SelectedTests(unittest.TestCase):
    def test_science_uses_correct_choice_and_rejects_invalid_key(self):
        row=dict(question='Which process releases oxygen?',answerKey='B',
                 choices=dict(label=['A','B'],text=['Condensation','Photosynthesis']))
        result=transform(row,{'kind':'science'})
        self.assertEqual(result['messages'][1]['content'],'B: Photosynthesis')
        self.assertEqual(result['task'],'science')
        self.assertIsNone(transform(dict(row,answerKey='Z'),{'kind':'science'}))

    def test_gzip_reconstruction_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for folder in ('first','second'):
                target=root/folder;target.mkdir()
                with gzip_writer(target/'data.gz') as f:f.write('contenido idéntico\n')
            self.assertEqual(sha(root/'first/data.gz'),sha(root/'second/data.gz'))
    def test_cc0_filter_does_not_accept_unknown_or_generic_public_domain(self):
        spec={'kind':'cc0'}
        base=dict(text='Texto de ejemplo. '*30,language='es',identifier='doc-1')
        self.assertIsNone(transform(dict(base,license='unknown'),spec))
        self.assertIsNone(transform(dict(base,license='Public Domain'),spec))
        self.assertIsNotNone(transform(dict(base,license='CC0'),spec))

    def test_aya_known_languages_only(self):
        row=dict(inputs='Explica una suma',targets='Una suma combina cantidades.',language_code='spa')
        result=transform(row,{'kind':'aya'})
        self.assertEqual(result['language'],'es')
        self.assertEqual(len(result['messages']),2)
        self.assertIsNone(transform(dict(row,language_code='unsupported'),{'kind':'aya'}))

    def test_code_is_parsed_never_executed(self):
        self.assertIsNone(transform(dict(input='task',solution='def invalid('),{'kind':'code'}))
        item=transform(dict(input='task',solution='raise RuntimeError("do not execute")'),{'kind':'code'})
        self.assertIsNotNone(item)

    def test_translation_schema(self):
        item=transform(dict(src='Hello',trg='Hola',sl='en',tl='es'),{'kind':'translation'})
        self.assertIn('Translate from en to es',item['text'])
        self.assertEqual(item['language'],'es')

    def test_question_groups_do_not_collapse_huggingface_domain(self):
        a=dict(source_url='https://huggingface.co/datasets/x',provenance=dict(
            collection_policy='publisher-selection-v1',split_group='a'))
        b=dict(a,provenance=dict(collection_policy='publisher-selection-v1',split_group='b'))
        self.assertNotEqual(pipeline.source_group(a,'x'),pipeline.source_group(b,'y'))

    def test_collector_pins_train_and_skips_changed_noncommercial_license(self):
        with tempfile.TemporaryDirectory(prefix='phoenix_collector_') as temp:
            base=Path(temp);cache=base/'fake_downloads';cache.mkdir()
            def info(repo,**kwargs):
                license_value='cc-by-4.0'
                if repo=='CohereLabs/aya_dataset':license_value='cc-by-nc-4.0'
                if repo=='openai/gsm8k':license_value='mit'
                data={'license':license_value,'configs':[{'config_name':'smolsent__en_es'}]}
                return SimpleNamespace(gated=False,sha='b'*40,siblings=[],
                    card_data=SimpleNamespace(to_dict=lambda:data))
            def download(**kw):
                self.assertEqual(kw['revision'],'b'*40)
                card=cache/(kw['repo_id'].replace('/','__')+'.md')
                card.write_text('Common Corpus license and publisher documentation',encoding='utf-8')
                return str(card)
            calls=[]
            def load(repo,**kw):
                self.assertEqual(kw['split'],'train')
                self.assertEqual(kw['revision'],'b'*40)
                calls.append(repo)
                if repo=='openai/gsm8k':return iter([dict(question='math q',answer='math a')])
                if repo=='nvidia/OpenCodeGeneticInstruct':return iter([dict(input='code q',solution='x = 1')])
                if repo=='google-research-datasets/mbpp':return iter([dict(text='mbpp q',code='x = 2')])
                if repo=='google/smol':return iter([dict(src='Hello',trg='Hola',sl='en',tl='es')])
                if repo=='PleIAs/common_corpus':return iter([dict(text='Literature. '*40,license='CC0',language='es',identifier='cc0-1')])
                self.fail('Unexpected source loaded: '+repo)
            hub=SimpleNamespace(HfApi=lambda **kw:SimpleNamespace(dataset_info=info),hf_hub_download=download)
            metadata=base/'drive_metadata'
            with patch.dict('sys.modules',{'datasets':SimpleNamespace(load_dataset=load),'huggingface_hub':hub}):
                with contextlib.redirect_stdout(io.StringIO()):
                    with patch('phoenix_selected_sources.MAX_BYTES_PER_SOURCE',4096),patch('phoenix_selected_sources.MAX_BYTES_TOTAL',8192):
                        package=collect_selected(base,metadata_root=metadata,cache_dir=base/'cache')
                        again=collect_selected(base,metadata_root=metadata,cache_dir=base/'cache')
                        first_hash=sha(package/'publisher_policy.json')
                        # Simulate a lost local runtime while persistent metadata survives.
                        package.rename(package.with_name('saved_fixture_copy'))
                        package=collect_selected(base,metadata_root=metadata,cache_dir=base/'cache')
                        self.assertEqual(sha(package/'publisher_policy.json'),first_hash)
            self.assertEqual(again,package)
            manifest=json.loads((package/'publisher_policy.json').read_text(encoding='utf-8'))
            self.assertEqual(len(manifest['selected_files']),5)
            self.assertIn('CohereLabs/aya_dataset',manifest['failures'])
            self.assertNotIn('CohereLabs/aya_dataset',calls)
            self.assertFalse(manifest['legal_certification'])
            self.assertLessEqual(manifest['storage']['serialized_sample_bytes'],8192)
            self.assertTrue((metadata/'reconstruction_plan.json').exists())
            self.assertTrue((metadata/'publisher_policy.json').exists())
            self.assertFalse(any(metadata.rglob('*.jsonl.gz')))

    def test_checkpoint_and_report_storage_can_be_separate_from_corpus(self):
        with tempfile.TemporaryDirectory(prefix='phoenix_storage_') as temp:
            base=Path(temp)/'local';base.mkdir()
            persistent=Path(temp)/'drive'
            with contextlib.redirect_stdout(io.StringIO()):
                run=pipeline.configure(base,base/'data',base/'policy.json',session='storage',
                    checkpoint_root=str(persistent/'checkpoints'),report_root=str(persistent/'reports'))
            self.assertEqual(pipeline.checkpoint_directory(run),persistent/'checkpoints')
            pipeline.save_evaluation(run,'evaluation.json',{'loss':1.0})
            self.assertTrue((persistent/'reports/evaluation.json').exists())
            self.assertFalse((persistent/'corpus').exists())

    def test_publisher_policy_prepares_corpus_without_fabricating_human_review(self):
        with tempfile.TemporaryDirectory(prefix='phoenix_policy_') as temp:
            base=Path(temp);package=base/'data/curated/fixture'
            approved=package/'approved';approved.mkdir(parents=True)
            docs=package/'publisher_documents';docs.mkdir()
            proof=docs/'evidence.json'
            proof.write_text(json.dumps(dict(repository='openai/gsm8k',revision='a'*40)),encoding='utf-8')
            data=approved/'approved_math.jsonl.gz'
            with gzip.open(data,'wt',encoding='utf-8') as f:
                for i in range(400):
                    row=dict(text=f'Synthetic question {i} answer {i*i}',language='en',source='openai/gsm8k',
                        source_url='https://huggingface.co/datasets/openai/gsm8k',
                        provenance=dict(collection_policy='publisher-selection-v1',split_group=str(i)))
                    f.write(json.dumps(row)+'\n')
            report=dict(type='publisher-selection-v1',created_at_utc='2026-11-16T00:00:00Z',counts={},
                selected_files=[dict(file_path='approved/approved_math.jsonl.gz',sha256=sha(data),
                    repository='openai/gsm8k',license='mit',evidence_file='publisher_documents/evidence.json',
                    revision='a'*40,evidence_url='https://example.invalid/synthetic')],
                hashes={'approved/approved_math.jsonl.gz':sha(data),'publisher_documents/evidence.json':sha(proof)})
            (package/'publisher_policy.json').write_text(json.dumps(report),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):run,result=activate_selected(package,pipeline)
            self.assertTrue(result['publisher_policy_applied'])
            self.assertFalse(result['rights_review_recorded'])
            self.assertEqual(sum(result['counts'][s] for s in pipeline.SPLITS),400)
            self.assertTrue((run/'corpus/train.jsonl.gz').is_file())
            # A changed dataset must fail closed.
            data.write_bytes(b'tampered')
            with self.assertRaises(RuntimeError):activate_selected(package,pipeline)


if __name__=='__main__':unittest.main(verbosity=2)
