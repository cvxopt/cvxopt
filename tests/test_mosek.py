import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

class TestMOSEK(unittest.TestCase):

    def setUp(self):
        try:
            from cvxopt import msk
        except:
            self.skipTest("MOSEK not available")

    def assertAlmostEqualLists(self,L1,L2,places=3):
        self.assertEqual(len(L1),len(L2))
        for u,v in zip(L1,L2): self.assertAlmostEqual(u,v,places)

    def test_conelp(self):
        from cvxopt import matrix, msk, solvers
        c = matrix([-6., -4., -5.])
        G = matrix([[ 16., 7.,  24.,  -8.,   8.,  -1.,  0., -1.,  0.,  0.,   7.,  -5.,   1.,  -5.,   1.,  -7.,   1.,   -7.,  -4.],
                    [-14., 2.,   7., -13., -18.,   3.,  0.,  0., -1.,  0.,   3.,   13.,  -6.,  13.,  12., -10.,  -6.,  -10., -28.],
                    [  5., 0., -15.,  12.,  -6.,  17.,  0.,  0.,  0., -1.,   9.,    6.,  -6.,   6.,  -7.,  -7.,  -6.,   -7., -11.]])
        h = matrix( [ -3., 5.,  12.,  -2., -14., -13., 10.,  0.,  0.,  0.,  68.,  -30., -19., -30.,  99.,  23., -19.,   23.,  10.] )
        dims = {'l': 2, 'q': [4, 4], 's': [3]}
        self.assertAlmostEqualLists(list(solvers.conelp(c, G, h, dims)['x']),list(msk.conelp(c, G, h, dims)[1]))

    def test_lp(self):
        from cvxopt import matrix, msk, solvers
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        self.assertAlmostEqualLists(list(solvers.lp(c, G, h)['x']),list(msk.lp(c, G, h)[1]))

    # TODO: test msk.qp() and msk.ilp()
    #def test_ilp(self):
    #    msk.ilp()
    #
    #def test_qp(self):
    #    msk.qp()

    def test_socp(self):
        from cvxopt import matrix, msk, solvers
        c = matrix([-2., 1., 5.])
        G = [ matrix( [[12., 13., 12.], [6., -3., -12.], [-5., -5., 6.]] ) ]
        G += [ matrix( [[3., 3., -1., 1.], [-6., -6., -9., 19.], [10., -2., -2., -3.]] ) ]
        h = [ matrix( [-12., -3., -2.] ),  matrix( [27., 0., 3., -42.] ) ]
        self.assertAlmostEqualLists(list(solvers.socp(c, Gq = G, hq = h)['x']),list(msk.socp(c, Gq = G, hq = h)[1]))

    def test_options(self):
        from cvxopt import matrix, msk, solvers
        msk.options = {msk.mosek.iparam.log: 0}
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        msk.lp(c, G, h)
        msk.lp(c, G, h, options={msk.mosek.iparam.log: 1})
        solvers.lp(c, G, h, solver='mosek', options={'mosek':{msk.mosek.iparam.log: 1}})


class _StubMatrix:
    def __init__(self, vals=0.0, size=(1, 1), tc='d'):
        if isinstance(vals, _StubMatrix):
            self.data = list(vals.data)
            self.size = vals.size
            self.typecode = vals.typecode
            return
        if isinstance(vals, (int, float)):
            self.size = size
            self.data = [float(vals)] * (size[0] * size[1])
        elif vals and isinstance(vals[0], list):
            ncols = len(vals)
            nrows = len(vals[0])
            self.size = (nrows, ncols)
            self.data = [float(v) for col in vals for v in col]
        else:
            self.data = [float(v) for v in vals]
            self.size = (len(self.data), 1) if size == (1, 1) else size
        self.typecode = tc

    def __pos__(self):
        return _StubMatrix(self)


class _StubSpMatrix:
    def __init__(self, vals, rows, cols, size=(0, 0), tc='d'):
        self.size = size
        self.typecode = tc


def _load_coneprog():
    coneprog_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'src',
        'python',
        'coneprog.py',
    )
    spec = importlib.util.spec_from_file_location('_test_coneprog', coneprog_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMOSEK9Compatibility(unittest.TestCase):

    def test_socp_mosek9_without_near_optimal(self):
        mosek_mod = types.ModuleType('mosek')

        class _SolSta:
            optimal = object()
            dual_infeas_cer = object()
            prim_infeas_cer = object()

        mosek_mod.solsta = _SolSta()

        coneprog = _load_coneprog()

        try:
            from cvxopt import base, blas, misc
            from cvxopt.base import matrix, spmatrix
            cvxopt_pkg = sys.modules['cvxopt']
        except ImportError:
            matrix = _StubMatrix
            spmatrix = _StubSpMatrix
            base = types.ModuleType('cvxopt.base')
            base.matrix = matrix
            base.spmatrix = spmatrix
            base.gemv = lambda *a, **kw: None
            base.symv = lambda *a, **kw: None

            blas = types.ModuleType('cvxopt.blas')
            blas.nrm2 = lambda x: 1.0
            blas.dot = lambda x, y: 1.0
            blas.axpy = lambda *a, **kw: None
            blas.copy = lambda *a, **kw: None
            blas.scal = lambda *a, **kw: None

            misc = types.ModuleType('cvxopt.misc')
            misc.max_step = lambda *a, **kw: 0.0

            cvxopt_pkg = types.ModuleType('cvxopt')
            cvxopt_pkg.base = base
            cvxopt_pkg.blas = blas
            cvxopt_pkg.misc = misc

        msk_mod = types.ModuleType('cvxopt.msk')
        msk_mod.socp = lambda c, Gl, hl, Gq, hq, **kw: (
            mosek_mod.solsta.optimal,
            matrix([1.0, 0.0]),
            matrix(0.0, (0, 1)),
            [matrix([0.0, 0.0])],
        )
        msk_mod.lp = lambda c, G, h, A, b, **kw: (
            mosek_mod.solsta.optimal,
            matrix([1.0]),
            matrix([0.0]),
            matrix(0.0, (0, 1)),
        )
        msk_mod.qp = lambda P, q, G, h, A, b, **kw: (
            mosek_mod.solsta.optimal,
            matrix([1.0]),
            matrix(0.0, (0, 1)),
            matrix(0.0, (0, 1)),
        )
        cvxopt_pkg.msk = msk_mod

        patched = {
            'mosek': mosek_mod,
            'cvxopt': cvxopt_pkg,
            'cvxopt.base': base,
            'cvxopt.blas': blas,
            'cvxopt.misc': misc,
            'cvxopt.msk': msk_mod,
        }
        with mock.patch.dict(sys.modules, patched):
            c = matrix([1.0, 0.0])
            Gq = [matrix([[1.0, 0.0], [0.0, 1.0]])]
            hq = [matrix([1.0, 0.0])]
            res = coneprog.socp(c, Gq=Gq, hq=hq, solver='mosek')
            self.assertEqual(res['status'], 'optimal')

            res_lp = coneprog.lp(
                matrix([1.0]),
                matrix([[-1.0]]),
                matrix([0.0]),
                solver='mosek',
            )
            self.assertEqual(res_lp['status'], 'optimal')

            res_qp = coneprog.qp(
                matrix([[1.0]]),
                matrix([0.0]),
                solver='mosek',
            )
            self.assertEqual(res_qp['status'], 'optimal')


if __name__ == '__main__':
    unittest.main()
