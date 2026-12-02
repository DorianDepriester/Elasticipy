import unittest

import scipy
from scipy.spatial.transform import Rotation
from orix.quaternion import Orientation

from elasticipy.tensors.second_order import SecondOrderTensor, SymmetricSecondOrderTensor, SkewSymmetricSecondOrderTensor
import numpy as np
from pytest import approx


class TestSecondOrderTensor(unittest.TestCase):
    def test_set_item(self):
        """Check setting a tensor in a tensor array"""
        stress = SecondOrderTensor.zeros((3, 3))
        stress[0,0] = np.ones(3)
        matrix = np.zeros((3, 3, 3, 3))
        matrix[0, 0, :, :] = 1
        np.testing.assert_array_equal(stress.matrix, matrix)

    def test_add_sub_mult_strain(self):
        """Check addition, subtraction and float multiplication of tensors"""
        shape = (3,3,3)
        a = SecondOrderTensor.ones(shape)
        b = 2 * SecondOrderTensor.ones(shape)
        c = 3 * SecondOrderTensor.ones(shape)
        d = a + b - c + 5 - 5 - a
        np.testing.assert_array_equal(d.matrix, -np.ones(shape + (3,3)))

    def test_flatten(self):
        """Check flattening of a tensor array"""
        shape = (3,3,3)
        a = SecondOrderTensor.rand(shape=shape)
        a_flat = a.flatten()

        # Fist, check that the shapes are consistent
        assert a_flat.shape == np.prod(shape)

        # Then, check out each element
        for p in range(0, np.prod(shape)):
            i, j, k = np.unravel_index(p, shape)
            np.testing.assert_array_equal(a_flat[p].matrix, a[i,j,k].matrix)

    def test_ddot(self):
        """
        Test the ddot method.
        """
        shape = (4, 3, 2)
        tens1 = SecondOrderTensor.rand(shape)
        tens2 = SecondOrderTensor.rand(shape[1:])   # Force tens2 to have a different shape, just to check broadcasting
        ddot = tens1.ddot(tens2)
        for i in range(0, shape[0]):
            for j in range(0, shape[1]):
                for k in range(0, shape[2]):
                    ddot_th = np.trace(np.matmul(tens1.matrix[i,j,k].T, tens2.matrix[j,k]))
                    assert ddot_th == approx(ddot[i, j, k])

    def test_randn(self):
        """Test normal random distribution"""
        shape = (50, 40, 30)
        mean = np.random.random((3,3))
        std = np.random.random((3,3))
        t = SecondOrderTensor.randn(mean=mean, std=std, shape=shape)
        tmean = t.mean()
        tstd = t.std()
        tol = 1e-5
        np.testing.assert_array_almost_equal(tmean.matrix, mean, decimal=tol)
        np.testing.assert_array_almost_equal(tstd.matrix, std, decimal=tol)

    def test_rand(self):
        """Test uniform random generation"""
        # Test two ways to define a rand tensor
        shape = (5,4)
        seed = 1324 # Ensure reproducibility
        t1 = SecondOrderTensor.rand(shape=shape, seed=seed)
        rng = np.random.default_rng(seed)
        t2 = SecondOrderTensor(rng.random(shape + (3,3)))
        assert np.all(t1==t2)

    def test_inv(self):
        """Test inverse method"""
        shape = (3,4)
        t = SecondOrderTensor.rand(shape=shape)
        tinv = t.inv()
        for i in range(shape[0]):
            for j in range(shape[1]):
                np.testing.assert_array_almost_equal(tinv[i,j].matrix, np.linalg.inv(t.matrix[i,j]))

    def test_stack(self):
        size = 5
        a = SecondOrderTensor.rand(shape=size)
        b = SecondOrderTensor.rand(shape=size)
        c = SecondOrderTensor.stack((a, b))
        assert c.shape == (2, size)
        assert np.all(c[0] == a) and np.all(c[1] == b)
        c2 = SecondOrderTensor.stack((a,b), axis=1)
        assert c2.shape == (size, 2)
        assert np.all(c2[:,0] == a) and np.all(c2[:,1] == b)
        c3 = SecondOrderTensor.stack((a,b), axis=-1)
        assert np.all(c3 == c2)

    def test_skew_symmetric_parts(self):
        t = SecondOrderTensor.rand(shape=(1))
        sym_part = t.symmetric_part()
        skew_part = t.skew_part()

        assert isinstance(sym_part, SymmetricSecondOrderTensor)
        assert isinstance(skew_part, SkewSymmetricSecondOrderTensor)

        reconstr_t = sym_part + skew_part
        assert isinstance(reconstr_t, SecondOrderTensor)
        assert (not isinstance(reconstr_t, SymmetricSecondOrderTensor)) and (not isinstance(reconstr_t, SkewSymmetricSecondOrderTensor))
        np.testing.assert_array_almost_equal(t.matrix, reconstr_t.matrix)

    def test_polar_decomposition(self):
        # Test with single tensor
        F = SecondOrderTensor.rand()
        R, U = F.polar()
        assert isinstance(R, np.ndarray)
        assert isinstance(U, SymmetricSecondOrderTensor)
        np.testing.assert_array_almost_equal(F.matrix, np.matmul(R, U.matrix))

        R, V = F.polar(side='left')
        assert isinstance(R, np.ndarray)
        assert isinstance(V, SymmetricSecondOrderTensor)
        np.testing.assert_array_almost_equal(F.matrix, np.matmul(V.matrix, R))
        
        # Test with tensor array (stacked matrices)
        shape = (2, 3)
        F_array = SecondOrderTensor.rand(shape=shape)
        R_array, U_array = F_array.polar()
        assert isinstance(R_array, np.ndarray)
        assert isinstance(U_array, SymmetricSecondOrderTensor)
        assert R_array.shape == shape + (3, 3)
        assert U_array.shape == shape
        np.testing.assert_array_almost_equal(F_array.matrix, np.matmul(R_array, U_array.matrix))

        R_array, V_array = F_array.polar(side='left')
        assert isinstance(R_array, np.ndarray)
        assert isinstance(V_array, SymmetricSecondOrderTensor)
        assert R_array.shape == shape + (3, 3)
        assert V_array.shape == shape
        np.testing.assert_array_almost_equal(F_array.matrix, np.matmul(V_array.matrix, R_array))

    def test_diag(self):
        T = SecondOrderTensor.diag([1,2,3])
        assert T == np.diag([1,2,3])

        depth = 4
        mat = np.random.randn(3, depth)
        T = SecondOrderTensor.diag(mat)
        assert T.shape == (depth,)
        for i in range(0, depth):
            assert T[i] == np.diag(mat[...,i])

    def test_exp_log(self):
        zeros = SymmetricSecondOrderTensor.zeros()
        eye = SymmetricSecondOrderTensor.eye()
        assert zeros.exp() ==  eye
        assert isinstance(zeros.exp(), SymmetricSecondOrderTensor)
        assert eye.log() == zeros
        assert isinstance(eye.log(), SecondOrderTensor) and not isinstance(eye.log(), SymmetricSecondOrderTensor)

        shape = (4, 3)
        A = SecondOrderTensor.rand(shape)
        A_exp = A.exp()
        assert isinstance(A_exp, SecondOrderTensor) and not isinstance(A_exp, SymmetricSecondOrderTensor)
        for i in range(0, shape[0]):
            for j in range(0, shape[1]):
                assert A_exp[i,j] == scipy.linalg.expm(A.matrix[i,j])

class TestSymmetricSecondOrderTensor(unittest.TestCase):
    def test_constructor(self):
        """Test constructor for symmetric second Order tensors"""

        # When a symmetric matrix is passed to the constructor
        mat = np.random.random((3,3))
        sym_mat = mat + mat.T
        t = SymmetricSecondOrderTensor(sym_mat)
        np.testing.assert_array_equal(t.matrix, sym_mat)

        # When an upper-diagonal matrix is passed to the constructor
        upper_mat = sym_mat
        upper_mat[np.tril_indices(3, -1)] = 0 # Set lower part to zero
        t2 = SymmetricSecondOrderTensor(upper_mat)
        assert t == t2

        # Expect error in any other case
        expected_error = ('The input array must be either slices of symmetric matrices, of slices of upper-diagonal '
                          'matrices.')
        with self.assertRaises(ValueError) as context:
            _ = SymmetricSecondOrderTensor(mat)
        self.assertEqual(str(context.exception), expected_error)

    def test_inv(self):
        shape = (3,4)
        t = SymmetricSecondOrderTensor.rand(shape=shape)
        tinv = t.inv()
        for i in range(shape[0]):
            for j in range(shape[1]):
                np.testing.assert_array_almost_equal(tinv[i,j].matrix, np.linalg.inv(t.matrix[i,j]))

class TestSkewSymmetricSecondOrderTensor(unittest.TestCase):
    def test_constructor(self):
        """Test constructor for symmetric second Order tensors"""

        # When a symmetric matrix is passed to the constructor
        mat = np.random.random((3,3))
        skew_sym_mat = mat - mat.T
        t = SkewSymmetricSecondOrderTensor(skew_sym_mat)
        np.testing.assert_array_equal(t.matrix, skew_sym_mat)

        # When an upper-diagonal matrix is passed to the constructor
        upper_mat = skew_sym_mat
        upper_mat[np.tril_indices(3)] = 0 # Set lower part to zero
        t2 = SkewSymmetricSecondOrderTensor(upper_mat)
        assert t == t2

        # Expect error in any other case
        expected_error = ('The input array must be either slices of symmetric matrices, of slices of upper-diagonal '
                          'matrices.')
        with self.assertRaises(ValueError) as context:
            _ = SymmetricSecondOrderTensor(mat)
        self.assertEqual(str(context.exception), expected_error)

class TestSecondOrderTensorRotation(unittest.TestCase):
    def test_rotate_scipy(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.from_euler('z', 90, degrees=True)
        expected = np.array([[3, 0, 0], [-2, 1, 0], [0, 0, 4]])
        np.testing.assert_allclose((T * g).matrix, expected, atol=1e-12)

    def test_mul_equals_rotate(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.from_euler('z', 90, degrees=True)
        assert T * g == T.rotate(g)

    def test_rotate_roundtrip(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.random(random_state=42)
        np.testing.assert_allclose(((T * g) * g.inv()).matrix, T.matrix, atol=1e-12)

    def test_rotate_array_pair(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.from_euler('z', 90, degrees=True)
        gs = Rotation.from_euler('z', np.array([[0.], [90.]]), degrees=True)
        T_rot = T * gs
        assert T_rot.shape == (2,)
        np.testing.assert_allclose(T_rot[0].matrix, T.matrix, atol=1e-12)
        np.testing.assert_allclose(T_rot[1].matrix, (T * g).matrix, atol=1e-12)

    def test_rotate_cross(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.from_euler('z', 90, degrees=True)
        gs = Rotation.from_euler('z', np.array([[0.], [90.]]), degrees=True)
        Ta = SecondOrderTensor(np.stack([T.matrix, 2 * T.matrix]))
        T_cross = Ta.rotate(gs, mode='cross')
        assert T_cross.shape == (2, 2)
        np.testing.assert_allclose(T_cross[1, 1].matrix, (2 * T * g).matrix, atol=1e-12)

    def test_rotate_orix_orientation(self):
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        g = Rotation.from_euler('z', 90, degrees=True)
        o = Orientation.from_scipy_rotation(g)
        np.testing.assert_allclose((T * o).matrix, (T * g.inv()).matrix, atol=1e-12)

if __name__ == '__main__':
    unittest.main()
