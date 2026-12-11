"""Recovery routing and preservation checks with fake stages; no network or model."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import phoenix_portable_recovery as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='phoenix_recovery_test_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root/'content'
        self.drive = self.root/'MyDrive/Phoenix-AI'
        self.drive.parent.mkdir()
        self.run = self.base/'training/pipeline_v2/fixture'
        self.package = self.base/'data/curated/fixture'
        self.metadata = self.drive/'training_metadata/fixture'
        self.policy = {'selected_files':[{'file_path':'approved/source.gz','sha256':'synthetic-1'}]}
        def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
        def save(path, obj):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(obj),encoding='utf-8')
        self.save = save
        self.pipeline = SimpleNamespace(read_json=read,save_json=save,
            tokenizer_stage=Mock(),tokenize_stage=Mock(),train_stage=Mock())
        def collect(base, **options):
            self.assertTrue(Path(base).is_dir())
            save(self.package/'publisher_policy.json',self.policy)
            save(self.metadata/'publisher_policy.json',self.policy)
            return self.package
        self.sources = SimpleNamespace(collect_selected=Mock(side_effect=collect),
            activate_selected=Mock(return_value=(self.run,{})))
        self.bundles = SimpleNamespace(inspect_bundle=Mock(),restore_bundle=Mock())
        self.dependencies = Mock()

    def recover(self):
        return recovery.recover_prepared(self.base,self.drive,'fixture',self.pipeline,
            self.sources,self.bundles,dependencies=self.dependencies)

    def test_missing_runtime_recreates_base_and_prepares_only_cpu_stages(self):
        self.save(self.metadata/'publisher_policy.json',self.policy)
        run, package, modules, mode = self.recover()
        self.assertEqual(mode,'reconstructed')
        self.assertEqual((run,package,modules),(self.run,self.package,None))
        self.dependencies.assert_called_once()
        self.pipeline.tokenizer_stage.assert_called_once_with(self.run)
        self.pipeline.tokenize_stage.assert_called_once_with(self.run)
        self.pipeline.train_stage.assert_not_called()
        report=json.loads((self.metadata/'reconstruction_comparison.json').read_text())
        self.assertTrue(report['same_selected_files'])

    def test_completed_local_stages_skip_downloads(self):
        for stage in ('corpus','tokenizer','tokens'):self.save(self.run/stage/'manifest.json',{})
        self.save(self.run/'config.json',{'rights_csv':str(self.package/'publisher_policy.json')})
        result=self.recover()
        self.assertEqual(result[-1],'local')
        self.sources.collect_selected.assert_not_called()
        self.dependencies.assert_not_called()

    def test_existing_export_restores_without_download_or_tokenizer_training(self):
        exports=self.drive/'exports';exports.mkdir(parents=True)
        archive=exports/'Phoenix_dataset_tokenizer_synthetic.zip';archive.write_bytes(b'fake')
        self.bundles.inspect_bundle.return_value=dict(workspace_base=str(self.base),
            run_relative='training/pipeline_v2/fixture')
        self.bundles.restore_bundle.return_value=(self.run,self.package,self.base/'portable_modules')
        result=self.recover()
        self.assertEqual(result[-1],'zip')
        self.bundles.restore_bundle.assert_called_once_with(archive,self.base)
        self.sources.collect_selected.assert_not_called()
        self.pipeline.tokenizer_stage.assert_not_called()

    def test_sample_change_stays_blocked_on_retry_and_preserves_baseline(self):
        old={'selected_files':[{'file_path':'approved/source.gz','sha256':'original'}]}
        self.save(self.metadata/'publisher_policy.json',old)
        for attempt in range(2):
            with self.assertRaisesRegex(RuntimeError,'difiere'):self.recover()
        self.pipeline.tokenizer_stage.assert_not_called()
        self.sources.activate_selected.assert_not_called()
        self.assertEqual(json.loads((self.metadata/'reconstruction_expected_policy.json').read_text()),old)

    def test_drive_must_be_mounted_before_reconstruction(self):
        absent=self.root/'unmounted/MyDrive/Phoenix-AI'
        with self.assertRaisesRegex(RuntimeError,'Monta Drive'):
            recovery.recover_prepared(self.base,absent,'fixture',self.pipeline,self.sources,self.bundles)
        self.assertFalse(self.base.exists())


if __name__=='__main__':unittest.main(verbosity=2)
