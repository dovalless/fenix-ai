import contextlib
import csv
import gzip
import io
import json
import unittest
from pathlib import Path

import phoenix_pipeline_v2 as pipeline
from phoenix_corpus_sources_v3 import canonical_source,build_derivative,activate_reviewed_groups
from test_phoenix_pipeline_v2 import CorpusTests


class DerivativeTests(unittest.TestCase):
    def setUp(self):
        self.fixture=CorpusTests()
        with contextlib.redirect_stdout(io.StringIO()):self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.f=self.fixture
        with gzip.open(self.f.file,'wt',encoding='utf-8') as out:
            for row in self.f.rows:
                row=dict(row,source='FineWeb-2 processed',source_file='data/processed/phoenix_en_clean001.jsonl.gz')
                out.write(json.dumps(row)+'\n')

    def test_english_source_mapping(self):
        repo,basis=canonical_source({'source':'FineWeb-2 processed',
            'source_file':'data/processed/phoenix_en_clean001.jsonl.gz'})
        self.assertEqual(repo,'HuggingFaceFW/fineweb')
        self.assertEqual(basis,'collector_source_file_path')

    def test_edu_not_misclassified_as_fineweb(self):
        self.assertEqual(canonical_source({'source_file':'data/raw/external/fineweb_edu_en.jsonl.gz'})[0],
                         'HuggingFaceFW/fineweb-edu')

    def test_derivative_preserves_originals_metadata_counts_and_pending_decisions(self):
        original=self.f.file.read_bytes();review=self.f.review.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            report=build_derivative(self.f.run,fetch_documents=False)
        self.assertEqual(report['documents'],401)
        self.assertEqual(report['sources'],{'HuggingFaceFW/fineweb':401})
        self.assertFalse(report['training_approved'])
        group=next(iter(report['groups'].values()))
        root=self.f.run/'source_derivative_v3'
        with gzip.open(root/group['file'],'rt',encoding='utf-8') as f:row=json.loads(next(f))
        self.assertEqual(row['source'],'HuggingFaceFW/fineweb')
        self.assertEqual(row['phoenix_provenance_v3']['original_declared_source'],'FineWeb-2 processed')
        self.assertIn('custom_evidence',row)
        with (root/'group_rights_review.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertTrue(all(r['decision']=='PENDING' and r['training_allowed']=='NO' for r in rows))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(activate_reviewed_groups(self.f.run,pipeline))
            self.assertEqual(build_derivative(self.f.run,fetch_documents=False),report)
        self.assertEqual(self.f.file.read_bytes(),original)
        self.assertEqual(self.f.review.read_bytes(),review)

    def test_reviewed_selection_connects_to_training_pipeline(self):
        with contextlib.redirect_stdout(io.StringIO()):build_derivative(self.f.run,fetch_documents=False)
        matrix=self.f.run/'source_derivative_v3/group_rights_review.csv'
        with matrix.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        # Synthetic fixture permission, not a review of any real source.
        for r in rows:r.update(training_allowed='yes',decision='approved',reviewer='synthetic-test',
            review_date_utc='2026-11-16',evidence_url='https://example.invalid/synthetic',observed_license='test-only')
        with matrix.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        with contextlib.redirect_stdout(io.StringIO()):
            # Human review edits are allowed; immutable data are still verified.
            build_derivative(self.f.run,fetch_documents=False)
            run,report=activate_reviewed_groups(self.f.run,pipeline)
        self.assertEqual(sum(report['counts'][k] for k in pipeline.SPLITS),400)
        self.assertTrue((run/'corpus/manifest.json').is_file())


if __name__=='__main__':unittest.main(verbosity=2)
