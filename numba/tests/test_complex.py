import itertools
import math
import sys

from numba import jit, types
from numba.tests.support import TestCase, skip_unless_py314_or_later
from .complex_usecases import *
import unittest

enable_pyobj_flags = {'forceobj': True}
no_pyobj_flags = {'nopython': True}


class BaseComplexTest(object):

    def basic_values(self):
        reals = [-0.0, +0.0, 1, -1, +1.5, -3.5,
                 float('-inf'), float('+inf')]
        if sys.platform != 'win32':
            reals += [float('nan')]
        return [complex(x, y) for x, y in itertools.product(reals, reals)]

    def more_values(self):
        reals = [-0.0, +0.0, 1, -1, -math.pi, +math.pi,
                 float('-inf'), float('+inf')]
        if sys.platform != 'win32':
            reals += [float('nan')]
        return [complex(x, y) for x, y in itertools.product(reals, reals)]

    def non_nan_values(self):
        reals = [-0.0, +0.0, 1, -1, -math.pi, +math.pi,
                 float('inf'), float('-inf')]
        return [complex(x, y) for x, y in itertools.product(reals, reals)]

    def run_unary(self, pyfunc, x_types, x_values, ulps=1, abs_tol=None,
                  flags=enable_pyobj_flags):
        for tx in x_types:
            cfunc = jit((tx,), **flags)(pyfunc)
            prec = 'single' if tx in (types.float32, types.complex64) else 'double'
            for vx in x_values:
                try:
                    expected = pyfunc(vx)
                except ValueError as e:
                    self.assertIn("math domain error", str(e))
                    continue
                got = cfunc(vx)
                msg = 'for input %r with prec %r' % (vx, prec)
                self.assertPreciseEqual(got, expected, prec=prec,
                                        ulps=ulps, abs_tol=abs_tol, msg=msg)

    def run_binary(self, pyfunc, value_types, values, ulps=1,
                   flags=enable_pyobj_flags):
        for tx, ty in value_types:
            cfunc = jit((tx, ty), **flags)(pyfunc)
            prec = ('single'
                    if set([tx, ty]) & set([types.float32, types.complex64])
                    else 'double')
            for vx, vy in values:
                try:
                    expected = pyfunc(vx, vy)
                except ValueError as e:
                    self.assertIn("math domain error", str(e))
                    continue
                except ZeroDivisionError:
                    continue
                got = cfunc(vx, vy)
                msg = 'for input %r with prec %r' % ((vx, vy), prec)
                self.assertPreciseEqual(got, expected, prec=prec,
                                        ulps=ulps, msg=msg)


class TestComplex(BaseComplexTest, TestCase):

    def test_real(self, flags=enable_pyobj_flags):
        self.run_unary(real_usecase, [types.complex64, types.complex128],
                       self.basic_values(), flags=flags)
        self.run_unary(real_usecase, [types.int8, types.int64],
                       [1, 0, -3], flags=flags)
        self.run_unary(real_usecase, [types.float32, types.float64],
                       [1.5, -0.5], flags=flags)

    def test_real_npm(self):
        self.test_real(flags=no_pyobj_flags)

    def test_imag(self, flags=enable_pyobj_flags):
        self.run_unary(imag_usecase, [types.complex64, types.complex128],
                       self.basic_values(), flags=flags)
        self.run_unary(imag_usecase, [types.int8, types.int64],
                       [1, 0, -3], flags=flags)
        self.run_unary(imag_usecase, [types.float32, types.float64],
                       [1.5, -0.5], flags=flags)

    def test_imag_npm(self):
        self.test_imag(flags=no_pyobj_flags)

    def test_conjugate(self, flags=enable_pyobj_flags):
        self.run_unary(conjugate_usecase, [types.complex64, types.complex128],
                       self.basic_values(), flags=flags)
        self.run_unary(conjugate_usecase, [types.int8, types.int64],
                       [1, 0, -3], flags=flags)
        self.run_unary(conjugate_usecase, [types.float32, types.float64],
                       [1.5, -0.5], flags=flags)

    def test_conjugate_npm(self):
        self.test_conjugate(flags=no_pyobj_flags)

    def test_div(self, flags=enable_pyobj_flags):
        """
        Test complex.__div__ implementation with non-trivial values.
        """
        # XXX Fold into test_operator?
        values = list(itertools.product(self.more_values(), self.more_values()))
        value_types = [(types.complex128, types.complex128),
                       (types.complex64, types.complex64)]
        self.run_binary(div_usecase, value_types, values, flags=flags)

    def test_div_npm(self):
        self.test_div(flags=no_pyobj_flags)


@skip_unless_py314_or_later
class TestComplexNaNRecovery(BaseComplexTest, TestCase):
    """
    Verify CPython NaN-recovery for complex mul / div.
    """

    def special_values(self):
        # 1e200 (large finite) is here so mul can overflow before recovering
        reals = [-0.0, +0.0, 1, -1, 1e200,
                 float('-inf'), float('+inf'), float('nan')]
        return [complex(x, y) for x, y in itertools.product(reals, reals)]

    def test_mul(self, flags=no_pyobj_flags):
        values = list(itertools.product(self.special_values(),
                                        self.special_values()))
        value_types = [(types.complex128, types.complex128)]
        self.run_binary(mul_usecase, value_types, values, flags=flags)

    def test_div(self, flags=no_pyobj_flags):
        values = list(itertools.product(self.special_values(),
                                        self.special_values()))
        value_types = [(types.complex128, types.complex128)]
        self.run_binary(div_usecase, value_types, values, flags=flags)

    def test_div_zero(self, flags=no_pyobj_flags):
        cfunc = jit((types.complex128, types.complex128), **flags)(div_usecase)
        for denom in [0j, complex(0.0, 0.0), complex(-0.0, -0.0),
                      complex(0.0, -0.0), complex(-0.0, 0.0)]:
            with self.assertRaises(ZeroDivisionError):
                cfunc(1+1j, denom)


@skip_unless_py314_or_later
class TestMixedRealComplex(BaseComplexTest, TestCase):
    def check(self, pyfunc, flags=no_pyobj_flags):
        reals = [-0.0, +0.0, 1.0, -1.0, 1e10,
                 float('-inf'), float('+inf'), float('nan')]
        complexes = [complex(x, y) for x, y in itertools.product(reals, reals)]
        ints = [0, 2, -3]
        for real_ty, complex_ty, real_values in [
                (types.float64, types.complex128, reals),
                (types.float32, types.complex64, reals[:5]),
                (types.int64, types.complex128, ints)]:
            self.run_binary(pyfunc, [(real_ty, complex_ty)],
                            list(itertools.product(real_values, complexes)),
                            flags=flags)
            self.run_binary(pyfunc, [(complex_ty, real_ty)],
                            list(itertools.product(complexes, real_values)),
                            flags=flags)

    def test_add(self):
        self.check(add_usecase)

    def test_sub(self):
        self.check(sub_usecase)

    def test_mul(self):
        self.check(mul_usecase)

    def test_div(self):
        self.check(div_usecase)

    def test_iadd(self):
        self.check(iadd_usecase)

    def test_isub(self):
        self.check(isub_usecase)

    def test_imul(self):
        self.check(imul_usecase)

    def test_idiv(self):
        self.check(idiv_usecase)

    def test_result_type(self):
        cases = [(types.float32, types.complex64),
                 (types.int8, types.complex64),
                 (types.boolean, types.complex64),
                 (types.int64, types.complex128),
                 (types.uint64, types.complex128),
                 (types.float64, types.complex128)]
        for pyfunc in (add_usecase, mul_usecase, div_usecase):
            for real_ty, complex_ty in cases:
                for argtys in ((real_ty, types.complex64),
                               (types.complex64, real_ty)):
                    cfunc = jit(argtys, **no_pyobj_flags)(pyfunc)
                    [sig] = cfunc.nopython_signatures
                    self.assertEqual(sig.return_type, complex_ty)

    def test_div_zero(self):
        cases = [((types.complex128, types.float64), (1+1j, 0.0)),
                 ((types.complex128, types.float64), (1+1j, -0.0)),
                 ((types.float64, types.complex128), (1.0, 0j))]
        for pyfunc in (div_usecase, idiv_usecase):
            for argtys, args in cases:
                cfunc = jit(argtys, **no_pyobj_flags)(pyfunc)
                with self.assertRaises(ZeroDivisionError) as raises:
                    pyfunc(*args)
                with self.assertRaises(ZeroDivisionError) as cm:
                    cfunc(*args)
                self.assertEqual(str(cm.exception), str(raises.exception))


class TestComplexFastmath(TestCase):
    """Check that fastmath does not leak between compilations of complex operations."""
    # See https://github.com/numba/numba/issues/11001

    def check_fastmath_isolation(self, fast_first):

        cases = [
            # CPython may use FMA for complex multiplication, so use a fixed
            # expected result. See https://github.com/numba/numba/issues/11055
            (lambda z, w: z * w,
             (complex(1e308, 1), complex(-math.inf, 1e308)),
             complex(-math.inf, math.nan)),
            (lambda z, w: z / w, (0j, complex(math.inf, math.inf)), None),
            (lambda z: abs(z), (complex(math.inf, math.nan),), None),
            (lambda x, z: x / z, (1.0, complex(math.inf, math.nan)), None),
        ]
        warmups = [
            (lambda z, w: z * w, (1 + 1j, 2 + 1j)),
            (lambda z, w: z / w, (1 + 1j, 2 + 1j)),
            (lambda z: abs(z), (1 + 1j,)),
            (lambda x, z: x / z, (1.0, 1 + 1j)),
        ]

        def warm_up():
            # Populate caches with fastmath versions to expose leakage into later calls.
            for pyfunc, args in warmups:
                fast = jit(fastmath=True)(pyfunc)
                fast(*args)
                if len(args) == 2:
                    fast(args[0], 2.0)

        if fast_first:
            warm_up()
        results = []
        for pyfunc, args, expected in cases:
            if expected is None:
                expected = pyfunc(*args)
            plain = jit(pyfunc)(*args)
            got = jit(fastmath=False)(pyfunc)(*args)
            self.assertPreciseEqual(plain, expected, ignore_sign_on_zero=True)
            self.assertPreciseEqual(got, plain)
            results.append(got)
        if not fast_first:
            warm_up()
            for (pyfunc, args, _), expected in zip(cases, results):
                got = jit(fastmath=False)(pyfunc)(*args)
                self.assertPreciseEqual(got, expected)

    @TestCase.run_test_in_subprocess()
    def test_fast_first(self):
        # Check results with fastmath disabled when fastmath=True is compiled first.
        self.check_fastmath_isolation(fast_first=True)

    @TestCase.run_test_in_subprocess()
    def test_strict_first(self):
        # Check results with fastmath disabled when fastmath=True is compiled later.
        self.check_fastmath_isolation(fast_first=False)


class TestCMath(BaseComplexTest, TestCase):
    """
    Tests for cmath module support.
    """

    def check_predicate_func(self, pyfunc, flags):
        self.run_unary(pyfunc, [types.complex128, types.complex64],
                       self.basic_values(), flags=flags)

    def check_unary_func(self, pyfunc, flags, ulps=1, abs_tol=None,
                         values=None):
        self.run_unary(pyfunc, [types.complex128],
                       values or self.more_values(), flags=flags, ulps=ulps,
                       abs_tol=abs_tol)
        # Avoid discontinuities around pi when in single precision.
        self.run_unary(pyfunc, [types.complex64],
                       values or self.basic_values(), flags=flags, ulps=ulps,
                       abs_tol=abs_tol)

    # Conversions

    def test_phase(self):
        self.check_unary_func(phase_usecase, enable_pyobj_flags)

    def test_phase_npm(self):
        self.check_unary_func(phase_usecase, no_pyobj_flags)

    def test_polar(self):
        self.check_unary_func(polar_usecase, enable_pyobj_flags)

    def test_polar_npm(self):
        self.check_unary_func(polar_usecase, no_pyobj_flags)

    def test_rect(self, flags=enable_pyobj_flags):
        def do_test(tp, seed_values):
            values = [(z.real, z.imag) for z in seed_values
                      if not math.isinf(z.imag) or z.real == 0]
            self.run_binary(rect_usecase, [(tp, tp)], values, flags=flags)
        do_test(types.float64, self.more_values())
        # Avoid discontinuities around pi when in single precision.
        do_test(types.float32, self.basic_values())

    def test_rect_npm(self):
        self.test_rect(flags=no_pyobj_flags)

    # Classification

    def test_isnan(self, flags=enable_pyobj_flags):
        self.check_predicate_func(isnan_usecase, enable_pyobj_flags)

    def test_isnan_npm(self):
        self.check_predicate_func(isnan_usecase, no_pyobj_flags)

    def test_isinf(self, flags=enable_pyobj_flags):
        self.check_predicate_func(isinf_usecase, enable_pyobj_flags)

    def test_isinf_npm(self):
        self.check_predicate_func(isinf_usecase, no_pyobj_flags)

    def test_isfinite(self, flags=enable_pyobj_flags):
        self.check_predicate_func(isfinite_usecase, enable_pyobj_flags)

    def test_isfinite_npm(self):
        self.check_predicate_func(isfinite_usecase, no_pyobj_flags)

    # Power and logarithms

    def test_exp(self):
        self.check_unary_func(exp_usecase, enable_pyobj_flags, ulps=2)

    def test_exp_npm(self):
        # Aggressive optimization fixes the following subnormal float problem.
        ## The two tests are failing due to subnormal float problems.
        ## We are seeing (6.9532198665326e-310+2.1221202807e-314j) != 0j
        self.check_unary_func(exp_usecase, no_pyobj_flags, ulps=2)

    def test_log(self):
        self.check_unary_func(log_usecase, enable_pyobj_flags)

    def test_log_npm(self):
        self.check_unary_func(log_usecase, no_pyobj_flags)

    def test_log_base(self, flags=enable_pyobj_flags):
        values = list(itertools.product(self.more_values(), self.more_values()))
        value_types = [(types.complex128, types.complex128),
                       (types.complex64, types.complex64)]
        self.run_binary(log_base_usecase, value_types, values, flags=flags,
                        ulps=3)

    def test_log_base_npm(self):
        self.test_log_base(flags=no_pyobj_flags)

    def test_log10(self):
        self.check_unary_func(log10_usecase, enable_pyobj_flags)

    def test_log10_npm(self):
        self.check_unary_func(log10_usecase, no_pyobj_flags)

    def test_sqrt(self):
        self.check_unary_func(sqrt_usecase, enable_pyobj_flags)

    def test_sqrt_npm(self):
        self.check_unary_func(sqrt_usecase, no_pyobj_flags)
        # issue #3499, check large complex128 values, values cross the float32
        # representation limit threshold
        values = [-10 ** i for i in range(36, 41)]
        self.run_unary(sqrt_usecase, [types.complex128],
                       values, flags=no_pyobj_flags)

    # Trigonometric functions

    def test_acos(self):
        self.check_unary_func(acos_usecase, enable_pyobj_flags, ulps=2)

    def test_acos_npm(self):
        self.check_unary_func(acos_usecase, no_pyobj_flags, ulps=2)

    def test_asin(self):
        self.check_unary_func(asin_usecase, enable_pyobj_flags, ulps=2)

    def test_asin_npm(self):
        self.check_unary_func(asin_usecase, no_pyobj_flags, ulps=2)

    def test_atan(self):
        self.check_unary_func(atan_usecase, enable_pyobj_flags, ulps=2,)

    def test_atan_npm(self):
        self.check_unary_func(atan_usecase, no_pyobj_flags, ulps=2,)

    def test_cos(self):
        self.check_unary_func(cos_usecase, enable_pyobj_flags, ulps=2)

    def test_cos_npm(self):
        self.check_unary_func(cos_usecase, no_pyobj_flags, ulps=2)

    def test_sin(self):
        # See test_sinh.
        self.check_unary_func(sin_usecase, enable_pyobj_flags, abs_tol='eps')

    def test_sin_npm(self):
        self.check_unary_func(sin_usecase, no_pyobj_flags, abs_tol='eps')

    def test_tan(self):
        self.check_unary_func(tan_usecase, enable_pyobj_flags, ulps=2)

    def test_tan_npm(self):
        self.check_unary_func(tan_usecase, enable_pyobj_flags, ulps=2)

    # Hyperbolic functions

    def test_acosh(self):
        self.check_unary_func(acosh_usecase, enable_pyobj_flags)

    def test_acosh_npm(self):
        self.check_unary_func(acosh_usecase, no_pyobj_flags)

    def test_asinh(self):
        self.check_unary_func(asinh_usecase, enable_pyobj_flags, ulps=2)

    def test_asinh_npm(self):
        self.check_unary_func(asinh_usecase, no_pyobj_flags, ulps=2)

    def test_atanh(self):
        self.check_unary_func(atanh_usecase, enable_pyobj_flags, ulps=2)

    def test_atanh_npm(self):
        self.check_unary_func(atanh_usecase, no_pyobj_flags, ulps=2)

    def test_cosh(self):
        self.check_unary_func(cosh_usecase, enable_pyobj_flags, ulps=2)

    def test_cosh_npm(self):
        self.check_unary_func(cosh_usecase, no_pyobj_flags, ulps=2)

    def test_sinh(self):
        self.check_unary_func(sinh_usecase, enable_pyobj_flags, abs_tol='eps')

    def test_sinh_npm(self):
        self.check_unary_func(sinh_usecase, no_pyobj_flags, abs_tol='eps')

    def test_tanh(self):
        self.check_unary_func(tanh_usecase, enable_pyobj_flags, ulps=2)

    def test_tanh_npm(self):
        self.check_unary_func(tanh_usecase, enable_pyobj_flags, ulps=2)


if __name__ == '__main__':
    unittest.main()
