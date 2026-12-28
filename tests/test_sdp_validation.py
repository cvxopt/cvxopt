import unittest
from cvxopt import matrix, spmatrix, solvers


class TestSDPValidation(unittest.TestCase):

    def test_invalid_semidefinite_constraint_size(self):
        c = matrix([1.0])
        for G in [matrix([1.0, 2.0, 3.0]), spmatrix([1.0], [0], [0], (3, 1))]:
            with self.assertRaises(TypeError) as cm:
                solvers.sdp(c, Gs=[matrix([1.0]), G],
                            hs=[matrix([1.0]), matrix([1.0])])
            self.assertIn("Gs[1]", str(cm.exception))

    def test_valid_semidefinite_constraint(self):
        previous = solvers.options.get('show_progress', True)
        solvers.options['show_progress'] = False
        try:
            sol = solvers.sdp(matrix([1.0]), Gs=[matrix([-1.0])],
                              hs=[matrix([1.0])])
        finally:
            solvers.options['show_progress'] = previous
        self.assertEqual(sol['status'], 'optimal')
        self.assertAlmostEqual(sol['x'][0], -1.0, places=4)


if __name__ == '__main__':
    unittest.main()
