"""Data-integrity tests with synthetic data, never the user's Drive corpus."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import phoenix_pipeline_v2 as pipe


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="phoenix_checks_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.source = self.base / "data/processed/approved"
        self.source.mkdir(parents=True)
        self.file = self.source / "approved_es.jsonl.gz"
        self.rows = [dict(text=f"Documento único número {i}: ejemplo de investigación independiente {i*i}",
                         language="es", source="synthetic", license="test-only",
                         custom_evidence={"id":i}) for i in range(400)]
        # This duplicate differs in case/spacing; it must not leak into another split.
        self.rows.append(dict(self.rows[0], text=self.rows[0]["text"].upper()+"  "))
        with gzip.open(self.file,"wt",encoding="utf-8") as f:
            for row in self.rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        self.review = self.base / "review.csv"
        self.write_review()
        self.run = pipe.configure(self.base,self.source,self.review,session="fixture")

    def write_review(self, **overrides):
        row = dict(file_path=self.file.relative_to(self.base).as_posix(), sha256=pipe.digest(self.file),
            training_allowed="yes",decision="approved",reviewer="synthetic-test",
            evidence_url="https://example.invalid/test",observed_license="test-only",
            review_date_utc="2026-11-16")
        row.update(overrides)
        with self.review.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader();w.writerow(row)

    def test_pending_rights_blocks_before_writing_corpus(self):
        self.write_review(decision="pending")
        with self.assertRaises(RuntimeError): pipe.prepare(self.run)
        self.assertFalse((self.run/"corpus").exists())
        self.assertFalse((self.run/"corpus.partial").exists())

    def test_changed_reviewed_file_blocked(self):
        with self.file.open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError,"cambió"): pipe.prepare(self.run)

    def test_splits_dedup_metadata_integrity_and_idempotence(self):
        report=pipe.prepare(self.run)
        self.assertEqual(sum(report["counts"][k] for k in pipe.SPLITS),400)
        self.assertEqual(report["counts"]["exact_normalized"],1)
        sets=[]
        for split in pipe.SPLITS:
            records=list(pipe.records(self.run/"corpus"/f"{split}.jsonl.gz"))
            self.assertTrue(records)
            self.assertTrue(all("custom_evidence" in r and "phoenix_v2" in r for r in records))
            sets.append({r["phoenix_v2"]["content_sha256"] for r in records})
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        original=pipe.digest(self.file)
        self.assertEqual(pipe.prepare(self.run),report)
        self.assertEqual(pipe.digest(self.file),original)
        (self.run/"corpus/train.jsonl.gz").write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError,"Integridad"): pipe.check_artifact(self.run,"corpus")

    def test_config_change_requires_new_session(self):
        with self.assertRaises(RuntimeError):
            pipe.configure(self.base,self.source,self.review,session="fixture",seq_len=128)

    def test_split_groups_domain_and_repository(self):
        self.assertEqual(pipe.source_group({"url":"https://example.org/a"},"x"),
                         pipe.source_group({"url":"https://example.org/b"},"y"))
        self.assertEqual(pipe.source_group({"repository":"Org/Repo"},"a"),"repo:org/repo")

    def test_invalid_json_does_not_publish_partial_data(self):
        with gzip.open(self.file,"wt",encoding="utf-8") as f: f.write("{invalid json}\n")
        self.write_review()
        with self.assertRaises(json.JSONDecodeError): pipe.prepare(self.run)
        self.assertFalse((self.run/"corpus").exists())

    def test_completed_corpus_refuses_changed_review(self):
        pipe.prepare(self.run)
        self.write_review(reviewer="another reviewer")
        with self.assertRaisesRegex(RuntimeError,"Cambió"): pipe.prepare(self.run)


if __name__ == "__main__":
    unittest.main(verbosity=2)
