from ctypes.util import find_library
import platform
import sys
import numpy as np
from numba import types
import unittest
from numba import jit, njit
from numba.core import config, vector_library
from numba.tests.support import (TestCase, linux_aarch64_only, linux_only,
                                 linux_x86_only, macos_arm64_only,
                                 windows_x86_only)


def _needs_veclib(name):
    soname = vector_library._LIBRARIES[name]
    if name == 'svml' and sys.platform == 'win32':
        soname = 'svml_dispmd'
    return unittest.skipUnless(
        find_library(soname) is not None,
        f'requires {name} ({soname})',
    )


def _needs_glibc(min_ver):
    ver = vector_library._glibc_version()
    return unittest.skipUnless(
        ver is not None and ver >= min_ver,
        f'requires glibc {min_ver[0]}.{min_ver[1]}+ (found {ver})',
    )


def _needs_glibc_below(min_ver):
    if min_ver is None:
        return unittest.skip('requires libmvec glibc floor')
    ver = vector_library._glibc_version()
    return unittest.skipUnless(
        ver is not None and ver < min_ver,
        f'requires glibc below {min_ver[0]}.{min_ver[1]} (found {ver})',
    )


_DEBUG = False
if _DEBUG:
    from llvmlite import binding as llvm
    # Prints debug info from the LLVMs vectorizer
    llvm.set_option("", "--debug-only=loop-vectorize")


_skylake_env = {
    "NUMBA_CPU_NAME": "skylake-avx512",
    "NUMBA_CPU_FEATURES": "",
}

# On Linux AArch64, pin the CPU to generic so the tests check fixed-width
# NEON calls (_ZGVnN2v_sin, _ZGVnN4v_sinf). With host CPU features, LLVM may
# emit scalable SVE calls instead (_ZGVsMxv_sin, _ZGVsMxv_sinf).
# See LLVM's libmvec mappings in VecFuncs.def:
# https://github.com/llvm/llvm-project/blob/release/22.x/llvm/include/llvm/Analysis/VecFuncs.def#L452-L462
_generic_env = {
    "NUMBA_CPU_NAME": "generic",
    "NUMBA_CPU_FEATURES": "",
}


@unittest.skipUnless(platform.machine().lower() in ('x86_64', 'amd64'),
                     'x86_64 only test')
class TestVectorization(TestCase):
    """
    Tests to assert that code which should vectorize does indeed vectorize
    """
    def gen_ir(self, func, args_tuple, fastmath=False):
        self.assertEqual(config.CPU_NAME, "skylake-avx512")
        self.assertEqual(config.CPU_FEATURES, "")

        jitted = njit(args_tuple, fastmath=fastmath)(func)
        return jitted.inspect_llvm(args_tuple)

    @TestCase.run_test_in_subprocess(envvars=_skylake_env)
    def test_nditer_loop(self):
        # see https://github.com/numba/numba/issues/5033
        def do_sum(x):
            acc = 0
            for v in np.nditer(x):
                acc += v.item()
            return acc

        llvm_ir = self.gen_ir(do_sum, (types.float64[::1],), fastmath=True)
        self.assertIn("vector.body", llvm_ir)
        self.assertIn("llvm.loop.isvectorized", llvm_ir)

    # SLP is off by default due to miscompilations, see #8705. Put this into a
    # subprocess to isolate any potential issues.
    @TestCase.run_test_in_subprocess(
        envvars={'NUMBA_SLP_VECTORIZE': '1', **_skylake_env},
    )
    def test_slp(self):
        # Sample translated from:
        # https://www.llvm.org/docs/Vectorizers.html#the-slp-vectorizer

        def foo(a1, a2, b1, b2, A):
            A[0] = a1 * (a1 + b1)
            A[1] = a2 * (a2 + b2)
            A[2] = a1 * (a1 + b1)
            A[3] = a2 * (a2 + b2)

        ty = types.float64
        llvm_ir = self.gen_ir(foo, ((ty,) * 4 + (ty[::1],)), fastmath=True)
        self.assertIn("2 x double", llvm_ir)

    @TestCase.run_test_in_subprocess(envvars=_skylake_env)
    def test_instcombine_effect(self):
        # Without instcombine running ahead of refprune, the IR has refops that
        # are trivially prunable (same BB) but the arguments are obfuscated
        # through aliases etc. The follow case triggers this situation as the
        # typed.List has a structproxy call for computing `len` and getting the
        # base pointer for use in iteration.

        def sum_sqrt_list(lst):
            acc = 0.0
            for item in lst:
                acc += np.sqrt(item)
            return acc

        llvm_ir = self.gen_ir(sum_sqrt_list, (types.ListType(types.float64),),
                              fastmath=True)
        self.assertIn("vector.body", llvm_ir)
        self.assertIn("llvm.loop.isvectorized", llvm_ir)


class TestVectorLibraryIntegration(TestCase):
    # Each test runs in a fresh process because LLVM loads runtimes.
    # Verify emitted calls and results with vector library use on and off.
    def _check_vector_library_call(self, dtypes):
        def sine(x):
            out = np.empty_like(x)
            for i in range(x.size):
                out[i] = np.sin(x[i])
            return out

        for dtype, expected_symbol in dtypes:
            with self.subTest(dtype=dtype):
                x = np.linspace(-2, 2, 1027, dtype=dtype)
                expected = np.sin(x)
                call = rf'\bcall\b[^\n]*@{expected_symbol}\('
                for enabled in (True, False):
                    with self.subTest(enable_veclib=enabled):
                        compiled = jit(enable_veclib=enabled)(sine)
                        np.testing.assert_array_max_ulp(compiled(x), expected,
                                                        maxulp=4)
                        ir = compiled.inspect_llvm(compiled.signatures[0])
                        if enabled:
                            self.assertRegex(ir, call)
                        else:
                            self.assertNotRegex(ir, call)

    @macos_arm64_only
    @TestCase.run_test_in_subprocess(
        envvars={'NUMBA_VECLIB': 'darwin_libsystem_m'})
    def test_libsystem_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '_simd_sin_f4'), (np.float64, '_simd_sin_d2')),
        )

    @macos_arm64_only
    @TestCase.run_test_in_subprocess(envvars={'NUMBA_VECLIB': 'accelerate'})
    def test_accelerate_vector_library_call(self):
        self._check_vector_library_call(((np.float32, 'vsinf'),))

    @linux_x86_only
    @_needs_glibc(vector_library._LIBMVEC_MIN_GLIBC['x86_64'])
    @_needs_veclib('libmvec')
    @TestCase.run_test_in_subprocess(
        envvars={**_skylake_env, 'NUMBA_VECLIB': 'libmvec'})
    def test_libmvec_x86_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '_ZGVdN8v_sinf'), (np.float64, '_ZGVdN4v_sin')),
        )

    @linux_x86_only
    @_needs_veclib('svml')
    @TestCase.run_test_in_subprocess(
        envvars={**_skylake_env, 'NUMBA_VECLIB': 'svml'})
    def test_svml_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '__svml_sinf8'), (np.float64, '__svml_sin4')),
        )

    @windows_x86_only
    @_needs_veclib('svml')
    @TestCase.run_test_in_subprocess(
        envvars={**_skylake_env, 'NUMBA_VECLIB': 'svml'})
    def test_svml_windows_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '__svml_sinf8'), (np.float64, '__svml_sin4')),
        )

    @linux_x86_only
    @_needs_veclib('amdlibm')
    @TestCase.run_test_in_subprocess(
        envvars={**_skylake_env, 'NUMBA_VECLIB': 'amdlibm'})
    def test_amdlibm_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, 'amd_vrs8_sinf'), (np.float64, 'amd_vrd4_sin')),
        )

    @linux_aarch64_only
    @_needs_glibc(vector_library._LIBMVEC_MIN_GLIBC['aarch64'])
    @_needs_veclib('libmvec')
    @TestCase.run_test_in_subprocess(
        envvars={**_generic_env, 'NUMBA_VECLIB': 'libmvec'})
    def test_libmvec_aarch64_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '_ZGVnN4v_sinf'), (np.float64, '_ZGVnN2v_sin')),
        )

    @linux_only
    @_needs_glibc_below(vector_library._LIBMVEC_MIN_GLIBC.get(
        platform.machine().lower()))
    @TestCase.run_test_in_subprocess(envvars={'NUMBA_VECLIB': 'libmvec'})
    def test_libmvec_unsupported_glibc(self):
        with self.assertRaisesRegex(RuntimeError, 'requires glibc'):
            vector_library.resolve('libmvec')
        self.assertNotEqual(vector_library.resolve('auto')[0], 'libmvec')

    @linux_aarch64_only
    @_needs_veclib('sleefgnuabi')
    @TestCase.run_test_in_subprocess(
        envvars={**_generic_env, 'NUMBA_VECLIB': 'sleefgnuabi'})
    def test_sleefgnuabi_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, '_ZGVnN4v_sinf'), (np.float64, '_ZGVnN2v_sin')),
        )

    @linux_aarch64_only
    @_needs_veclib('armpl')
    @TestCase.run_test_in_subprocess(
        envvars={**_generic_env, 'NUMBA_VECLIB': 'armpl'})
    def test_armpl_vector_library_call(self):
        self._check_vector_library_call(
            ((np.float32, 'armpl_vsinq_f32'), (np.float64, 'armpl_vsinq_f64')),
        )


if __name__ == '__main__':
    unittest.main()
