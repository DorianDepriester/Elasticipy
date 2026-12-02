import sys
import unittest

import numpy as np
import pytest

# mtex (Python port of MTEX) requires Python >= 3.12: the tests are skipped on older versions
pytestmark = pytest.mark.skipif(sys.version_info < (3, 12), reason="mtex requires Python >= 3.12")
mtex = pytest.importorskip("mtex", reason="mtex is an optional dependency")

from mtex import rotation, orientation, crystalFrame, vector3d, degree
from orix.quaternion import Orientation
from orix.vector import Vector3d
from orix.crystal_map import Phase

from elasticipy.crystal_texture import DiscreteTexture, orientations_from_MTEX
from elasticipy.tensors.elasticity import StiffnessTensor
from elasticipy.tensors.second_order import SecondOrderTensor

PHASE = Phase(point_group="m-3m")
C = StiffnessTensor.cubic(C11=186, C12=134, C44=77)
C_MONO = StiffnessTensor.monoclinic(phase_name='TiNi',
                                     C11=231, C12=127, C13=104,
                                     C22=240, C23=131, C33=175,
                                     C44=81, C55=11, C66=85,
                                     C15=-18, C25=1, C35=-3, C46=3)


class TestFromMTEX(unittest.TestCase):
    def test_same_bunge_angles_as_orix(self):
        # MTEX is crystal2lab, orix is used as lab2crystal: from_MTEX conjugates the quaternion,
        # so the same Bunge-Euler angles give the same orientation as Orientation.from_euler
        angles = [35.26438968, 45., 0.]
        rot = rotation.byEuler(angles[0] * degree, angles[1] * degree, angles[2] * degree)
        t = DiscreteTexture.from_MTEX(rot, phase=PHASE)
        expected = Orientation.from_euler(angles, degrees=True)
        assert np.allclose(t.orientation.to_matrix()[0], expected.to_matrix()[0])

    def test_orientation_byEuler(self):
        cs = crystalFrame('m-3m')
        ori = orientation.byEuler(0 * degree, 45 * degree, 0 * degree, cs)
        t = DiscreteTexture.from_MTEX(ori, phase=PHASE)
        goss = DiscreteTexture.Goss()
        assert np.allclose(t.orientation.to_matrix()[0], goss.orientation.to_matrix()[0])
        assert np.allclose((C_MONO * t)._matrix, (C_MONO * goss)._matrix)

    def test_crystal_to_sample_mapping(self):
        # ~orientation (orix) must map crystal directions to the sample frame exactly as MTEX does
        rot = rotation.byEuler(90 * degree, 35.26438968 * degree, 45 * degree)
        t = DiscreteTexture.from_MTEX(rot)
        v_mtex = (rot * vector3d(1, 0, 0)).data
        v_orix = (~t.orientation * Vector3d([1, 0, 0])).data[0]
        assert np.allclose(v_orix, v_mtex)

    def test_tensor_rotated_by_mtex_matrix(self):
        from scipy.spatial.transform import Rotation
        rot = rotation.byEuler(90 * degree, 35.26438968 * degree, 45 * degree)
        t = DiscreteTexture.from_MTEX(rot)
        expected = C_MONO.rotate(Rotation.from_matrix(rot.matrix()))
        assert np.allclose((C_MONO * t)._matrix, expected._matrix)

    def test_quaternion_array(self):
        angles = np.array([0., 10., 20.])
        rot = rotation.byEuler(angles * degree, 45 * degree, 0 * degree)
        t = DiscreteTexture.from_MTEX(rot)
        expected = Orientation.from_euler(np.stack([angles, np.full(3, 45.), np.zeros(3)], axis=1), degrees=True)
        assert t.orientation.shape == (3,)
        assert np.allclose(t.orientation.to_matrix(), expected.to_matrix())

    def test_invalid_input(self):
        with pytest.raises(TypeError):
            DiscreteTexture.from_MTEX([1, 2, 3])
        with pytest.raises(TypeError):
            DiscreteTexture.from_MTEX("not a rotation")


class TestOrientationsFromMTEX(unittest.TestCase):
    def test_single_rotation(self):
        rot = rotation.byEuler(35.26438968 * degree, 45 * degree, 0 * degree)
        o = orientations_from_MTEX(rot)
        assert isinstance(o, Orientation)
        assert o.shape == (1,)
        expected = Orientation.from_euler([35.26438968, 45., 0.], degrees=True)
        assert np.allclose(o.to_matrix()[0], expected.to_matrix()[0])

    def test_discrete_orientations_array(self):
        angles = np.array([0., 10., 20.])
        rot = rotation.byEuler(angles * degree, 45 * degree, 0 * degree)
        o = orientations_from_MTEX(rot)
        assert o.shape == (3,)
        expected = Orientation.from_euler(np.stack([angles, np.full(3, 45.), np.zeros(3)], axis=1), degrees=True)
        assert np.allclose(o.to_matrix(), expected.to_matrix())

    def test_raw_quaternion_array(self):
        rot = rotation.byEuler(np.array([0., 10.]) * degree, 45 * degree, 0 * degree)
        o = orientations_from_MTEX(rot.data)
        assert o.shape == (2,)
        assert np.allclose(o.to_matrix(), orientations_from_MTEX(rot).to_matrix())

    def test_rotate_tensors_elementwise(self):
        angles = np.array([0., 10., 20.])
        rot = rotation.byEuler(angles * degree, 45 * degree, 0 * degree)
        o = orientations_from_MTEX(rot)
        C_rot = C * o
        assert C_rot.shape == (3,)
        for i in range(3):
            single = orientations_from_MTEX(rotation.byEuler(angles[i] * degree, 45 * degree, 0 * degree))
            assert np.allclose(C_rot[i]._matrix, (C * single)._matrix)
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        T_rot = T * o
        assert T_rot.shape == (3,)
        assert np.allclose(T_rot[2].matrix, (T * o[2]).matrix)

    def test_invalid_input(self):
        with pytest.raises(TypeError):
            orientations_from_MTEX([1, 2, 3])
        with pytest.raises(TypeError):
            orientations_from_MTEX("not a rotation")


class TestTensorTimesMTEXRotation(unittest.TestCase):
    def test_second_order_tensor_times_mtex_rotation(self):
        rot = rotation.byEuler(90 * degree, 35.26438968 * degree, 45 * degree)
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        o = orientations_from_MTEX(rot)
        np.testing.assert_allclose((T * rot).matrix, (T * o).matrix, atol=1e-12)

    def test_fourth_order_tensor_times_mtex_rotation(self):
        rot = rotation.byEuler(90 * degree, 35.26438968 * degree, 45 * degree)
        o = orientations_from_MTEX(rot)
        np.testing.assert_allclose((C_MONO * rot)._matrix, (C_MONO * o)._matrix, atol=1e-8)

    def test_tensor_times_mtex_rotation_array(self):
        rots = rotation.byEuler(np.array([0., 10., 20.]) * degree, 45 * degree, 0 * degree)
        o = orientations_from_MTEX(rots)
        C_rot = C_MONO * rots
        assert C_rot.shape == (3,)
        np.testing.assert_allclose(C_rot._matrix, (C_MONO * o)._matrix, atol=1e-8)
        T = SecondOrderTensor([[1, 2, 0], [0, 3, 0], [0, 0, 4]])
        T_rot = T * rots
        assert T_rot.shape == (3,)
        np.testing.assert_allclose(T_rot.matrix, (T * o).matrix, atol=1e-12)
