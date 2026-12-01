import importlib.util
import os
import sys
import types
import unittest
from unittest import mock


def _load_setup_with_mocks(glob_fn, multiarch=None, system_name='Linux'):
    setup_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'setup.py',
    )
    stub_setuptools = types.ModuleType('setuptools')
    stub_setuptools.setup = lambda **kwargs: None
    stub_setuptools.Extension = lambda name, **kwargs: (name, kwargs)

    spec = importlib.util.spec_from_file_location('_test_setup_mod', setup_path)
    mod = importlib.util.module_from_spec(spec)

    with mock.patch.dict(sys.modules, {'setuptools': stub_setuptools}), \
         mock.patch('glob.glob', side_effect=glob_fn), \
         mock.patch('platform.system', return_value=system_name), \
         mock.patch('sysconfig.get_config_var', return_value=multiarch):
        spec.loader.exec_module(mod)
    return mod


class TestSetupLibDir(unittest.TestCase):

    def test_arm_debian_multiarch_detected(self):
        def fake_glob(pattern):
            if pattern in (
                '/usr/lib/arm-linux-gnueabihf/libsuitesparse*',
                '/usr/lib/*/libsuitesparse*',
            ):
                return ['/usr/lib/arm-linux-gnueabihf/libsuitesparseconfig.so']
            return []

        mod = _load_setup_with_mocks(fake_glob, multiarch='arm-linux-gnueabihf')
        self.assertEqual(mod.SUITESPARSE_LIB_DIR, '/usr/lib/arm-linux-gnueabihf')
        self.assertEqual(mod.BLAS_LIB_DIR, '/usr/lib/arm-linux-gnueabihf')

    def test_multiarch_glob_fallback_without_sysconfig(self):
        def fake_glob(pattern):
            if pattern == '/usr/lib/*/libsuitesparse*':
                return ['/usr/lib/arm-linux-gnueabihf/libsuitesparseconfig.so']
            return []

        mod = _load_setup_with_mocks(fake_glob, multiarch=None)
        self.assertEqual(mod.SUITESPARSE_LIB_DIR, '/usr/lib/arm-linux-gnueabihf')
        self.assertEqual(mod.BLAS_LIB_DIR, '/usr/lib/arm-linux-gnueabihf')

    def test_x86_64_and_lib64_and_default(self):
        mod_x86 = _load_setup_with_mocks(
            lambda p: ['/usr/lib/x86_64-linux-gnu/libsuitesparseconfig.so']
            if p == '/usr/lib/x86_64-linux-gnu/libsuitesparse*'
            else [],
            multiarch='x86_64-linux-gnu',
        )
        self.assertEqual(mod_x86.SUITESPARSE_LIB_DIR, '/usr/lib/x86_64-linux-gnu')

        mod_lib64 = _load_setup_with_mocks(
            lambda p: ['/usr/lib64/libsuitesparseconfig.so']
            if p == '/usr/lib64/libsuitesparse*'
            else [],
            multiarch=None,
        )
        self.assertEqual(mod_lib64.SUITESPARSE_LIB_DIR, '/usr/lib64')

        mod_default = _load_setup_with_mocks(lambda p: [], multiarch=None)
        self.assertEqual(mod_default.SUITESPARSE_LIB_DIR, '/usr/lib')


if __name__ == '__main__':
    unittest.main()
