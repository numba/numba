import contextlib
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from unittest import mock
from ctypes import *

import numpy as np

import llvmlite.binding as ll

from numba.core import utils
from numba.tests.support import (TestCase, import_dynamic, temp_directory, has_blas,
                                 needs_setuptools, skip_if_py313plus_on_windows,
                                 skip_if_linux_aarch64, skip_if_freethreading,
                                 skip_if_windows)
from numba import cext

import unittest


_skip_reason = 'windows only'
_windows_only = unittest.skipIf(not sys.platform.startswith('win'),
                                _skip_reason)


base_path = os.path.dirname(os.path.abspath(__file__))


def unset_macosx_deployment_target():
    """Unset MACOSX_DEPLOYMENT_TARGET because we are not building portable
    libraries
    """
    if 'MACOSX_DEPLOYMENT_TARGET' in os.environ:
        del os.environ['MACOSX_DEPLOYMENT_TARGET']


@needs_setuptools
@skip_if_freethreading
class TestCompilerChecks(TestCase):

    # NOTE: THIS TEST MUST ALWAYS RUN ON WINDOWS, DO NOT SKIP
    @_windows_only
    def test_windows_compiler_validity(self):
        # When inside conda-build VSINSTALLDIR should be set and windows should
        # have a valid compiler available, `external_compiler_works()` should
        # agree with this. If this is not the case then error out to alert devs.

        # This is a local import to avoid deprecation warnings being generated
        # through the use of the numba.pycc module.
        from numba.pycc.platform import external_compiler_works
        is_running_conda_build = os.environ.get('CONDA_BUILD', None) is not None
        if is_running_conda_build:
            if os.environ.get('VSINSTALLDIR', None) is not None:
                self.assertTrue(external_compiler_works())


class TestExtensionLibs(TestCase):

    def test_get_extension_libs_is_sorted(self):
        fake_listing = ['setobject.c', 'listobject.c', 'utils.c',
                        'dictobject.c', 'README.txt']
        base = cext.get_path()
        with mock.patch('numba.cext.os.listdir', return_value=fake_listing):
            libs = cext.get_extension_libs()

        expected = sorted(
            os.path.join(base, fn) for fn in fake_listing if fn.endswith('.c')
        )
        self.assertEqual(libs, expected)
        self.assertEqual(libs, sorted(libs))


@skip_if_freethreading
class BasePYCCTest(TestCase):

    def setUp(self):
        unset_macosx_deployment_target()

        self.tmpdir = temp_directory('test_pycc')
        # Make sure temporary files and directories created by
        # distutils don't clutter the top-level /tmp
        tempfile.tempdir = self.tmpdir

    def tearDown(self):
        tempfile.tempdir = None
        # Since we're executing the module-under-test several times
        # from the same process, we must clear the exports registry
        # between invocations.

        # This is a local import to avoid deprecation warnings being generated
        # through the use of the numba.pycc module.
        from numba.pycc.decorators import clear_export_registry
        clear_export_registry()

    @contextlib.contextmanager
    def check_c_ext(self, extdir, name):
        sys.path.append(extdir)
        try:
            lib = import_dynamic(name)
            yield lib
        finally:
            sys.path.remove(extdir)
            sys.modules.pop(name, None)


@needs_setuptools
@skip_if_py313plus_on_windows
@skip_if_linux_aarch64
class TestCC(BasePYCCTest):

    def setUp(self):
        super(TestCC, self).setUp()
        self.skip_if_no_external_compiler() # external compiler needed
        from numba.tests import compile_with_pycc
        self._test_module = compile_with_pycc
        importlib.reload(self._test_module)

    @contextlib.contextmanager
    def check_cc_compiled(self, cc):
        #cc.verbose = True
        cc.output_dir = self.tmpdir
        cc.compile()

        with self.check_c_ext(self.tmpdir, cc.name) as lib:
            yield lib

    def check_cc_compiled_in_subprocess(self, lib, code):
        prolog = """if 1:
            import sys
            import types
            # to disable numba package
            sys.modules['numba'] = types.ModuleType('numba')
            try:
                from numba import njit
            except ImportError:
                pass
            else:
                raise RuntimeError('cannot disable numba package')

            sys.path.insert(0, %(path)r)
            import %(name)s as lib
            """ % {'name': lib.__name__,
                   'path': os.path.dirname(lib.__file__)}
        code = prolog.strip(' ') + code
        subprocess.check_call([sys.executable, '-c', code])

    def test_cc_properties(self):
        cc = self._test_module.cc
        self.assertEqual(cc.name, 'pycc_test_simple')

        # Inferred output directory
        d = self._test_module.cc.output_dir
        self.assertTrue(os.path.isdir(d), d)

        # Inferred output filename
        f = self._test_module.cc.output_file
        self.assertFalse(os.path.exists(f), f)
        self.assertTrue(os.path.basename(f).startswith('pycc_test_simple.'), f)
        if sys.platform.startswith('linux'):
            self.assertTrue(f.endswith('.so'), f)
            # This is a local import to avoid deprecation warnings being
            # generated through the use of the numba.pycc module.
            from numba.pycc.platform import find_pyext_ending
            self.assertIn(find_pyext_ending(), f)

    def test_compile(self):
        with self.check_cc_compiled(self._test_module.cc) as lib:
            res = lib.multi(123, 321)
            self.assertPreciseEqual(res, 123 * 321)
            res = lib.multf(987, 321)
            self.assertPreciseEqual(res, 987.0 * 321.0)
            res = lib.square(5)
            self.assertPreciseEqual(res, 25)
            self.assertIs(lib.get_none(), None)
            with self.assertRaises(ZeroDivisionError):
                lib.div(1, 0)

    def check_compile_for_cpu(self, cpu_name):
        cc = self._test_module.cc
        cc.target_cpu = cpu_name

        with self.check_cc_compiled(cc) as lib:
            res = lib.multi(123, 321)
            self.assertPreciseEqual(res, 123 * 321)
            self.assertEqual(lib.multi.__module__, 'pycc_test_simple')

    @unittest.skipUnless(os.environ.get('TBBROOT'), 'requires a oneTBB SDK')
    def test_parallel_tbb(self):
        self.check_parallel_backend('tbb')

    @unittest.skipUnless(os.environ.get('NUMBA_TEST_PYCC_OPENMP'),
                         'requires an OpenMP toolchain')
    def test_parallel_omp(self):
        self.check_parallel_backend('omp')

    def check_parallel_backend(self, backend):
        build_script = textwrap.dedent("""\
            import sys
            from numba import (get_num_threads, get_parallel_chunksize,
                               get_thread_id, jit, prange, set_num_threads,
                               set_parallel_chunksize)
            from numba.pycc import CC

            mode, output_dir, backend = sys.argv[1:]
            cc = CC('pycc_parallel_test', threading_layer=backend)
            cc.output_dir = output_dir

            @cc.export('sum_array', 'i8(i8[::1], i8)', parallel=True)
            def sum_array(a, start):
                total = 0
                for i in prange(start, a.size):
                    total += a[i]
                return total

            @cc.export('mark_workers', 'void(i8[::1], i8[::1])', parallel=True)
            @cc.export('mark_serial', 'void(i8[::1], i8[::1])')
            def mark_workers(ids, limits):
                for i in prange(ids.size):
                    ids[i] = get_thread_id()
                    limits[i] = get_num_threads() if get_parallel_chunksize() == 0 else -1

            @cc.export('set_controls', 'uintp(i8, uintp)')
            def set_controls(threads, chunksize):
                set_num_threads(threads)
                return set_parallel_chunksize(chunksize)

            @jit(parallel=True)
            def sum_helper(a):
                total = 0
                for i in prange(a.size):
                    total += a[i]
                return total

            @cc.export('sum_via_helper', 'i8(i8[::1])')
            def sum_via_helper(a):
                return sum_helper(a)

            if backend == 'omp':
                @jit(parallel=True)
                def mark_inner(ids):
                    for i in prange(ids.size):
                        ids[i] = get_thread_id()

                @cc.export('mark_nested', 'void(i8[:, ::1])', parallel=True)
                def mark_nested(ids):
                    for i in prange(ids.shape[0]):
                        mark_inner(ids[i])

            @jit
            def check_value(value):
                if value < 0:
                    raise ValueError("negative value", value)

            @cc.export('check_values', 'void(i8[::1])', parallel=True)
            def check_values(a):
                for i in prange(a.size):
                    check_value(a[i])

            if mode == 'setuptools':
                from setuptools import setup
                extension = cc.distutils_extension()
                cc.export('late', 'i8()')(lambda: 0)
                setup(name='pycc_parallel_test',
                      ext_modules=[extension],
                      script_args=['build_ext', '--build-lib', cc.output_dir,
                                   '--build-temp', 'build'])
            else:
                cc.compile()
            """)
        script_path = os.path.join(self.tmpdir, 'build_parallel.py')
        with open(script_path, 'w') as f:
            f.write(build_script)

        runtime_script = textwrap.dedent("""\
            import os
            import sys
            from concurrent.futures import ThreadPoolExecutor
            import numpy as np

            sys.modules['numba'] = sys.modules['llvmlite'] = None
            backend = sys.argv[1]
            if sys.platform == 'win32' and backend == 'tbb':
                tbb_dll_dir = os.add_dll_directory(
                    os.path.join(os.environ['TBBROOT'], 'bin'))
            import pycc_parallel_test as lib

            a = np.arange(4096, dtype=np.int64)
            assert lib.sum_array(a, 0) == a.sum()
            assert lib.sum_array(a, -2) == a.sum() + a[-2:].sum()
            assert lib.sum_array(a[:0], 0) == 0
            assert lib.sum_via_helper(a) == a.sum()
            assert not hasattr(lib, 'late')
            ids, limits = np.empty_like(a), np.empty_like(a)
            lib.mark_workers(ids, limits)
            assert np.all((ids >= 0) & (ids < 2))
            assert np.all(limits == 2)
            if backend == 'omp':
                assert np.any(ids == 1)
                nested_ids = np.full((2, 1024), -1, dtype=np.int64)
                lib.mark_nested(nested_ids)
                assert np.all((nested_ids >= 0) & (nested_ids < 2))
                if sys.platform.startswith('linux'):
                    assert np.any(nested_ids == 1)

            assert lib.set_controls(2, 7) == 0
            lib.mark_workers(ids, limits)
            assert np.all((ids >= 0) & (ids < 2))
            assert np.all(limits == 2)

            assert lib.set_controls(1, 7) == 7
            lib.mark_workers(ids, limits)
            assert np.all(ids == 0)
            assert np.all(limits == 1)
            lib.mark_serial(ids, limits)
            assert np.all(ids == 0)
            assert np.all(limits == -1)

            chunk = int(np.iinfo(np.uintp).max)
            assert lib.set_controls(1, chunk) == 7
            assert lib.set_controls(2, 0) == chunk
            try:
                lib.set_controls(3, 0)
            except ValueError:
                pass
            else:
                raise AssertionError('thread limit was not checked')

            try:
                lib.sum_array(a, -a.size - 1)
            except IndexError:
                pass
            else:
                raise AssertionError('worker IndexError was lost')
            a[-1] = -7
            try:
                lib.check_values(a)
            except ValueError as exc:
                assert exc.args == ("negative value", -7)
            else:
                raise AssertionError('dynamic worker exception was lost')

            with ThreadPoolExecutor(max_workers=2) as pool:
                totals = pool.map(lib.sum_array, [a, a], [0, 0])
                assert list(totals) == [a.sum(), a.sum()]

            if sys.platform.startswith('linux'):
                pid = os.fork()
                if pid == 0:
                    try:
                        if backend == 'tbb':
                            assert lib.sum_array(a, 0) == a.sum()
                        else:
                            try:
                                lib.sum_array(a, 0)
                            except RuntimeError as exc:
                                assert 'OpenMP' in str(exc) and 'spawn' in str(exc)
                            else:
                                raise AssertionError('OpenMP ran in a forked child')
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                assert os.waitpid(pid, 0)[1] == 0
                assert lib.sum_array(a, 0) == a.sum()
            """)
        env = dict(os.environ, NUMBA_BOUNDSCHECK='1', NUMBA_NUM_THREADS='2',
                   NUMBA_THREADING_LAYER='workqueue', OMP_DYNAMIC='FALSE',
                   OMP_THREAD_LIMIT='4', OMP_MAX_ACTIVE_LEVELS='1')
        repo_root = os.path.dirname(os.path.dirname(base_path))
        env['PYTHONPATH'] = os.pathsep.join(
            p for p in (repo_root, env.get('PYTHONPATH')) if p)
        for mode in ('direct', 'setuptools'):
            with self.subTest(mode=mode):
                output_dir = os.path.join(self.tmpdir, mode)
                os.mkdir(output_dir)
                subprocess.check_call(
                    [sys.executable, script_path, mode, output_dir, backend],
                    env=env, cwd=self.tmpdir)
                subprocess.check_call(
                    [sys.executable, '-c', runtime_script, backend],
                    env=env, cwd=output_dir, timeout=60)

        # An unparseable NUMBA_NUM_THREADS is reported at import time
        proc = subprocess.run(
            [sys.executable, '-c', 'import pycc_parallel_test'],
            env=dict(env, NUMBA_NUM_THREADS='notanumber'),
            cwd=os.path.join(self.tmpdir, 'direct'),
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('positive int', proc.stderr)

        if backend == 'tbb' and sys.platform.startswith('linux'):
            self.check_tbb_fork_state(env)

    def check_tbb_fork_state(self, env):
        script = textwrap.dedent("""\
            import importlib.util
            import os
            import sys
            from concurrent.futures import ThreadPoolExecutor
            from pathlib import Path
            import numpy as np

            order, first, second = sys.argv[1:]
            a = np.arange(64)
            functions = []

            def load_extension(directory):
                path = next(Path(directory).glob('pycc_parallel_test*.so'))
                spec = importlib.util.spec_from_file_location(
                    'pycc_parallel_test', path)
                lib = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(lib)
                return lib.sum_array

            def load_jit():
                from numba import jit, prange

                @jit(parallel=True)
                def sum_array(a, start):
                    total = 0
                    for i in prange(start, a.size):
                        total += a[i]
                    return total

                assert sum_array(a, 0) == a.sum()
                return sum_array

            if order == 'jit-first':
                functions.append(load_jit())
            functions.append(load_extension(first))
            if order == 'aot-first':
                functions.append(load_jit())
            functions.append(load_extension(second))

            for func in functions:
                assert func(a, 0) == a.sum()

            def check_fork(unsafe):
                pid = os.fork()
                if pid == 0:
                    try:
                        for func in functions:
                            if unsafe:
                                try:
                                    func(a, 0)
                                except RuntimeError as exc:
                                    assert 'TBB' in str(exc)
                                else:
                                    raise AssertionError('TBB ran after unsafe fork')
                            else:
                                assert func(a, 0) == a.sum()
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                assert os.waitpid(pid, 0)[1] == 0

            check_fork(False)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(check_fork, True).result()
            for func in functions:
                assert func(a, 0) == a.sum()
            """)
        orders = ['aot-only']
        if importlib.util.find_spec('numba.np.ufunc.tbbpool') is not None:
            orders.extend(['jit-first', 'aot-first'])
        for order in orders:
            with self.subTest(order=order):
                subprocess.check_call(
                    [sys.executable, '-c', script, order,
                     os.path.join(self.tmpdir, 'direct'),
                     os.path.join(self.tmpdir, 'setuptools')],
                    env=dict(env, NUMBA_THREADING_LAYER='tbb'),
                    cwd=self.tmpdir, timeout=60)

    def test_compile_for_cpu(self):
        # Compiling for the host CPU should always succeed
        self.check_compile_for_cpu(ll.get_host_cpu_name())

    def test_compile_for_cpu_host(self):
        # Compiling for the host CPU should always succeed
        self.check_compile_for_cpu("host")

    def test_compile_helperlib(self):
        with self.check_cc_compiled(self._test_module.cc_helperlib) as lib:
            res = lib.power(2, 7)
            self.assertPreciseEqual(res, 128)
            for val in (-1, -1 + 0j, np.complex128(-1)):
                res = lib.sqrt(val)
                self.assertPreciseEqual(res, 1j)
            for val in (4, 4.0, np.float64(4)):
                res = lib.np_sqrt(val)
                self.assertPreciseEqual(res, 2.0)
            res = lib.spacing(1.0)
            self.assertPreciseEqual(res, 2**-52)
            # Implicit seeding at startup should guarantee a non-pathological
            # start state.
            self.assertNotEqual(lib.random(-1), lib.random(-1))
            res = lib.random(42)
            expected = np.random.RandomState(42).random_sample()
            self.assertPreciseEqual(res, expected)
            res = lib.size(np.float64([0] * 3))
            self.assertPreciseEqual(res, 3)

            code = """if 1:
                from numpy.testing import assert_equal, assert_allclose
                res = lib.power(2, 7)
                assert res == 128
                res = lib.random(42)
                assert_allclose(res, %(expected)s)
                res = lib.spacing(1.0)
                assert_allclose(res, 2**-52)
                """ % {'expected': expected}
            self.check_cc_compiled_in_subprocess(lib, code)

    def test_compile_nrt(self):
        with self.check_cc_compiled(self._test_module.cc_nrt) as lib:
            # Sanity check
            self.assertPreciseEqual(lib.zero_scalar(1), 0.0)
            res = lib.zeros(3)
            self.assertEqual(list(res), [0, 0, 0])
            if has_blas:
                res = lib.vector_dot(4)
                self.assertPreciseEqual(res, 30.0)
            # test argsort
            val = np.float64([2., 5., 1., 3., 4.])
            res = lib.np_argsort(val)
            expected = np.argsort(val)
            self.assertPreciseEqual(res, expected)

            code = """if 1:
                from numpy.testing import assert_equal
                from numpy import float64, argsort
                res = lib.zero_scalar(1)
                assert res == 0.0
                res = lib.zeros(3)
                assert list(res) == [0, 0, 0]
                if %(has_blas)s:
                    res = lib.vector_dot(4)
                    assert res == 30.0
                val = float64([2., 5., 1., 3., 4.])
                res = lib.np_argsort(val)
                expected = argsort(val)
                assert_equal(res, expected)
                """ % dict(has_blas=has_blas)
            self.check_cc_compiled_in_subprocess(lib, code)

    def test_hashing(self):
        with self.check_cc_compiled(self._test_module.cc_nrt) as lib:
            res = lib.hash_literal_str_A()
            self.assertPreciseEqual(res, hash("A"))
            res = lib.hash_str("A")
            self.assertPreciseEqual(res, hash("A"))

            code = """if 1:
                from numpy.testing import assert_equal
                res = lib.hash_literal_str_A()
                assert_equal(res, hash("A"))
                res = lib.hash_str("A")
                assert_equal(res, hash("A"))
                """
            self.check_cc_compiled_in_subprocess(lib, code)

    def test_c_extension_usecase(self):
        # Test C-extensions
        with self.check_cc_compiled(self._test_module.cc_nrt) as lib:
            arr = np.arange(128, dtype=np.intp)
            got = lib.dict_usecase(arr)
            expect = arr * arr
            self.assertPreciseEqual(got, expect)

    def _check_reproducible_build(self, build_script, out_name):
        """Compile the CC defined by ``build_script`` in two fresh
        subprocesses and return the MD5 of each produced shared object.

        Re-running compilation in the same process re-uses the same
        Python objects, so any ``id(obj)``-based names happen to match
        by accident. To exercise the non-determinism path we must build
        in two fresh subprocesses.
        """
        import hashlib

        def build():
            outdir = tempfile.mkdtemp(dir=self.tmpdir)
            subprocess.check_call(
                [sys.executable, "-c", build_script, outdir]
            )
            with open(os.path.join(outdir, out_name), "rb") as fh:
                return hashlib.md5(fh.read()).hexdigest()

        return build(), build()

    # Windows needs /Brepro to get deterministic TimeDateStamp, which is not
    # related to the non-determinism issue reported in #10610
    @skip_if_windows
    def test_reproducible_build(self):
        """See https://github.com/numba/numba/issues/10610

        AOT-compiled extensions should be byte-for-byte reproducible
        across independent processes that compile the same source.
        """
        script = (
            "import sys\n"
            "sys.path.insert(0, %r)\n"
            "import importlib\n"
            "from numba.tests import compile_with_pycc\n"
            "importlib.reload(compile_with_pycc)\n"
            "cc = compile_with_pycc.cc\n"
            "cc.output_dir = sys.argv[1]\n"
            "cc.compile()\n"
        ) % (base_path,)
        h1, h2 = self._check_reproducible_build(
            script, self._test_module.cc.output_file,
        )
        self.assertEqual(h1, h2,
                         "AOT binary is not reproducible across builds")

    @unittest.expectedFailure
    @skip_if_windows
    def test_reproducible_build_jitclass(self):
        """See https://github.com/numba/numba/issues/10610

        AOT modules that use ``@jitclass`` previously embedded
        ``id(ClassType)`` into the mangled LLVM symbol names (via
        ``numba.core.types.misc.ClassType.__init__``), making the
        emitted binary non-reproducible.
        """
        script = textwrap.dedent("""
            import sys
            from numba.pycc import CC
            from numba.experimental import jitclass
            from numba import types

            @jitclass([('x', types.int64)])
            class Foo:
                def __init__(self, v):
                    self.x = v
                def get(self):
                    return self.x

            cc = CC('aot_repro_jitclass')
            cc.use_nrt = True

            @cc.export('use_foo', 'i8(i8)')
            def use_foo(v):
                return Foo(v).get()

            cc.output_dir = sys.argv[1]
            cc.compile()
        """)
        from numba.pycc import CC
        out_name = CC('aot_repro_jitclass').output_file
        h1, h2 = self._check_reproducible_build(script, out_name)
        self.assertEqual(h1, h2,
                         "AOT jitclass binary is not reproducible")

    @unittest.expectedFailure
    @skip_if_windows
    def test_reproducible_build_recursive_type(self):
        """See https://github.com/numba/numba/issues/10610

        AOT modules that use a recursive (deferred) jitclass previously
        embedded both ``id(ClassType)`` and ``id(DeferredType)`` into
        the mangled LLVM symbol names (see ``numba.core.types.misc``),
        making the emitted binary non-reproducible.
        """
        script = textwrap.dedent("""
            import sys
            from numba.pycc import CC
            from numba.experimental import jitclass
            from numba import types, deferred_type, optional

            node_type = deferred_type()

            @jitclass([('value', types.int64),
                       ('next', optional(node_type))])
            class Node:
                def __init__(self, v):
                    self.value = v
                    self.next = None

            node_type.define(Node.class_type.instance_type)

            cc = CC('aot_repro_recursive')
            cc.use_nrt = True

            @cc.export('mklen', 'i8(i8)')
            def mklen(n):
                head = Node(0)
                cur = head
                for i in range(1, n):
                    nxt = Node(i)
                    cur.next = nxt
                    cur = nxt
                count = 0
                p = head
                while p is not None:
                    count += 1
                    p = p.next
                return count

            cc.output_dir = sys.argv[1]
            cc.compile()
        """)
        from numba.pycc import CC
        out_name = CC('aot_repro_recursive').output_file
        h1, h2 = self._check_reproducible_build(script, out_name)
        self.assertEqual(h1, h2,
                         "AOT recursive-type binary is not reproducible")

    @unittest.expectedFailure
    @skip_if_windows
    def test_reproducible_build_stencil(self):
        """See https://github.com/numba/numba/issues/10610

        AOT modules that use ``@stencil`` previously embedded
        ``hex(id(the_array))`` into the generated stencil function
        name (see ``numba.stencils.stencil``), making the emitted
        binary non-reproducible.
        """
        script = textwrap.dedent("""
            import sys
            from numba import stencil
            from numba.pycc import CC

            @stencil
            def kernel(a):
                return 0.25 * (a[-1] + a[1] + a[0] + a[0])

            cc = CC('aot_repro_stencil')
            cc.use_nrt = True

            @cc.export('blur', 'f8[:](f8[:])')
            def blur(a):
                return kernel(a)

            cc.output_dir = sys.argv[1]
            cc.compile()
        """)
        from numba.pycc import CC
        out_name = CC('aot_repro_stencil').output_file
        h1, h2 = self._check_reproducible_build(script, out_name)
        self.assertEqual(h1, h2,
                         "AOT stencil binary is not reproducible")

    @skip_if_windows
    @unittest.expectedFailure
    def test_reproducible_build_set_iteration_order(self):
        """See https://github.com/numba/numba/issues/10610

        AOT modules where two @jitclass classes share the same ``__name__``
        and are created inside a set-of-strings iteration must produce
        byte-for-byte identical binaries regardless of PYTHONHASHSEED.

        Seeds 0 and 2 are known to produce different frozenset({"int64",
        "float64"}) iteration orders on CPython, so they reliably expose any
        counter-based (ordering-dependent) naming scheme.
        """
        import hashlib, os

        script = textwrap.dedent("""
            import sys
            from numba.pycc import CC
            from numba.experimental import jitclass
            from numba import types

            cc = CC('aot_counter_nondeterminism')
            cc.use_nrt = True

            # frozenset of strings: iteration order varies with PYTHONHASHSEED.
            # Both strings map to a distinct field type; the jitclass named
            # "Foo" is created for each in that (non-deterministic) order.
            # A content-based naming scheme must assign the same tag to the
            # int64 variant regardless of which string comes first.
            int64_Foo = None
            for key in frozenset({"int64", "float64"}):
                ft = types.int64 if key == "int64" else types.float64

                @jitclass([("x", ft)])
                class Foo:
                    def __init__(self, v):
                        self.x = v
                    def get(self):
                        return self.x

                if key == "int64":
                    int64_Foo = Foo

            @cc.export("use_int_foo", "i8(i8)")
            def use_int_foo(v):
                return int64_Foo(v).get()

            cc.output_dir = sys.argv[1]
            cc.compile()
        """)

        from numba.pycc import CC
        out_name = CC('aot_counter_nondeterminism').output_file

        def build_with_seed(seed):
            outdir = tempfile.mkdtemp(dir=self.tmpdir)
            env = {**os.environ, "PYTHONHASHSEED": str(seed)}
            subprocess.check_call(
                [sys.executable, "-c", script, outdir], env=env
            )
            with open(os.path.join(outdir, out_name), "rb") as fh:
                return hashlib.md5(fh.read()).hexdigest()

        h0 = build_with_seed(0)
        h2 = build_with_seed(2)
        self.assertEqual(h0, h2,
                         "AOT binary differs across PYTHONHASHSEED values — "
                         "ClassType naming is ordering-dependent")

    def test_dynamic_exc(self):
        """See https://github.com/numba/numba/issues/9948

        Dynamic exception uses a symbol that in PYCC compilation must become
        linkonce_odr linkage to prevent symbol collision.
        """
        with self.check_cc_compiled(self._test_module.cc_dynexc) as lib:
            # these cases do not raise
            a = np.zeros((2, 2), dtype=np.float64)
            b = np.ones((2, 2), dtype=np.float64)
            lib.do_setitem1(a, b)
            self.assertPreciseEqual(a, b)

            a = np.zeros((2, 2), dtype=np.float64)
            lib.do_setitem2(a, b)
            self.assertPreciseEqual(a, b)

            # these cases will raise a dynamic exc
            a = np.zeros((2, 2), dtype=np.float64)
            b = np.ones((2, 3), dtype=np.float64)
            with self.assertRaises(ValueError) as raises:
                lib.do_setitem1(a, b)

            self.assertIn(
                f"cannot assign slice of shape {a.shape} from "
                f"input of shape {b.shape}",
                str(raises.exception))

            a = np.zeros((4, 6), dtype=np.float64)
            b = np.ones((4, 5), dtype=np.float64)
            with self.assertRaises(ValueError) as raises:
                lib.do_setitem2(a, b)

            self.assertIn(
                f"cannot assign slice of shape {a.shape} from "
                f"input of shape {b.shape}",
                str(raises.exception))


@needs_setuptools
@skip_if_py313plus_on_windows
@skip_if_linux_aarch64
@skip_if_freethreading
class TestDistutilsSupport(TestCase):

    def setUp(self):
        super().setUp()
        self.skip_if_no_external_compiler() # external compiler needed

        unset_macosx_deployment_target()

        # Copy the test project into a temp directory to avoid
        # keeping any build leftovers in the source tree
        self.tmpdir = temp_directory('test_pycc_distutils')
        source_dir = os.path.join(base_path, 'pycc_distutils_usecase')
        self.usecase_dir = os.path.join(self.tmpdir, 'work')
        shutil.copytree(source_dir, self.usecase_dir)

    def check_setup_py(self, setup_py_file):
        # Compute PYTHONPATH to ensure the child processes see this Numba
        import numba
        numba_path = os.path.abspath(os.path.dirname(
                                     os.path.dirname(numba.__file__)))
        env = dict(os.environ)
        if env.get('PYTHONPATH', ''):
            env['PYTHONPATH'] = numba_path + os.pathsep + env['PYTHONPATH']
        else:
            env['PYTHONPATH'] = numba_path

        def run_python(args):
            p = subprocess.Popen([sys.executable] + args,
                                 cwd=self.usecase_dir,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,
                                 env=env)
            out, _ = p.communicate()
            rc = p.wait()
            if rc != 0:
                self.fail("python failed with the following output:\n%s"
                          % out.decode('utf-8', 'ignore'))

        run_python([setup_py_file, "build_ext", "--inplace"])
        code = """if 1:
            import pycc_compiled_module as lib
            assert lib.get_const() == 42
            res = lib.ones(3)
            assert list(res) == [1.0, 1.0, 1.0]
            """
        run_python(["-c", code])

    def check_setup_nested_py(self, setup_py_file):
        # Compute PYTHONPATH to ensure the child processes see this Numba
        import numba
        numba_path = os.path.abspath(os.path.dirname(
                                     os.path.dirname(numba.__file__)))
        env = dict(os.environ)
        if env.get('PYTHONPATH', ''):
            env['PYTHONPATH'] = numba_path + os.pathsep + env['PYTHONPATH']
        else:
            env['PYTHONPATH'] = numba_path

        def run_python(args):
            p = subprocess.Popen([sys.executable] + args,
                                 cwd=self.usecase_dir,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,
                                 env=env)
            out, _ = p.communicate()
            rc = p.wait()
            if rc != 0:
                self.fail("python failed with the following output:\n%s"
                          % out.decode('utf-8', 'ignore'))

        run_python([setup_py_file, "build_ext", "--inplace"])
        code = """if 1:
            import nested.pycc_compiled_module as lib
            assert lib.get_const() == 42
            res = lib.ones(3)
            assert list(res) == [1.0, 1.0, 1.0]
            """
        run_python(["-c", code])

    def test_setup_py_distutils(self):
        self.check_setup_py("setup_distutils.py")

    def test_setup_py_distutils_nested(self):
        self.check_setup_nested_py("setup_distutils_nested.py")

    def test_setup_py_setuptools(self):
        self.check_setup_py("setup_setuptools.py")

    def test_setup_py_setuptools_nested(self):
        self.check_setup_nested_py("setup_setuptools_nested.py")


if __name__ == "__main__":
    unittest.main()
