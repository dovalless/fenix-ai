"""Tests actual ZIP/module loading with synthetic stages; no PyTorch or Drive required."""
from pathlib import Path
import sys
from types import ModuleType
import unittest
import zipfile

import phoenix_colab_runtime as runtime
from test_phoenix_export_bundle import BundleTests


class RuntimeImportTests(unittest.TestCase):
    def setUp(self):
        fixture=BundleTests('test_roundtrip_reuse_and_excludes_unrelated_files')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture=fixture
        self.drive=fixture.root/'MyDrive/Phoenix-AI'
        self.drive.parent.mkdir()
        self.originals={name:sys.modules.get(name) for name in
                        ('phoenix_export_bundle','phoenix_pipeline_v2','phoenix_model_v2')}
        self.old_path=list(sys.path)
        self.addCleanup(self.restore_imports)
        fixture.modules={
            'phoenix_export_bundle.py':Path(runtime.__file__).with_name('phoenix_export_bundle.py').read_text(encoding='utf-8'),
            'phoenix_pipeline_v2.py':"marker = 'archived pipeline'\n",
            'phoenix_model_v2.py':"marker = 'archived model'\ndef smoke_test(): return 'synthetic only'\n"}

    def restore_imports(self):
        sys.path[:]=self.old_path
        for name,prior in self.originals.items():
            if prior is None:sys.modules.pop(name,None)
            else:sys.modules[name]=prior

    def load(self, archive):
        return runtime.restore_training_runtime(self.drive,self.fixture.base,'fixture',archive)

    def test_restores_with_missing_paths_and_replaces_stale_imports(self):
        archive=self.fixture.export()
        stale=ModuleType('phoenix_model_v2');stale.marker='wrong kernel module'
        sys.modules['phoenix_model_v2']=stale
        run,pipeline,model,selected=self.load(archive)
        self.assertEqual(run,self.fixture.run.resolve())
        self.assertEqual(pipeline.marker,'archived pipeline')
        self.assertEqual(model.marker,'archived model')
        self.assertEqual(Path(model.__file__).parent,self.fixture.base/'portable_modules')
        self.assertIs(sys.modules['phoenix_model_v2'],model)
        self.assertEqual(selected,archive)

    def test_missing_model_is_reported_before_imports(self):
        self.fixture.modules.pop('phoenix_model_v2.py')
        archive=self.fixture.export()
        with self.assertRaisesRegex(RuntimeError,'Falta modules/phoenix_model_v2.py'):
            self.load(archive)
        self.assertIs(sys.modules.get('phoenix_model_v2'),self.originals['phoenix_model_v2'])

    def test_changed_model_in_archive_is_rejected_before_execution(self):
        archive=self.fixture.export()
        altered=archive.with_name('altered.zip')
        with zipfile.ZipFile(archive) as src,zipfile.ZipFile(altered,'w') as out:
            for name in src.namelist():
                out.writestr(name,b'raise Exception("must not run")' if name=='modules/phoenix_model_v2.py' else src.read(name))
        with self.assertRaisesRegex(RuntimeError,'codigo del ZIP fue modificado'):
            self.load(altered)

    def test_discovery_uses_compatible_export(self):
        archive=self.fixture.export()
        exports=self.drive/'exports';exports.mkdir(parents=True)
        destination=exports/archive.name
        destination.write_bytes(archive.read_bytes())
        result=runtime.restore_training_runtime(self.drive,self.fixture.base,'fixture')
        self.assertEqual(result[-1],destination)

    def test_explicit_uploaded_zip_does_not_require_drive(self):
        archive=self.fixture.export()
        nonexistent_drive=self.fixture.root/'not_mounted/MyDrive/Phoenix-AI'
        self.assertFalse(nonexistent_drive.parent.exists())
        result=runtime.restore_training_runtime(nonexistent_drive,self.fixture.base,'fixture',archive)
        self.assertEqual(result[0],self.fixture.run.resolve())
        self.assertFalse(nonexistent_drive.parent.exists())


if __name__=='__main__':unittest.main(verbosity=2)
