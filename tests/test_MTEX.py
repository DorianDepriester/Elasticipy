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
from scipy.spatial.transform import Rotation

from elasticipy.crystal_texture import DiscreteTexture
from elasticipy.tensors.elasticity import StiffnessTensor

PHASE = Phase(point_group="m-3m")
C = StiffnessTensor.cubic(C11=186, C12=134, C44=77)


class TestFromMTEX(unittest.TestCase):
    def test_rotation_byEuler(self):
        rot = rotation.byEuler(35.26438968 * degree, 45 * degree, 0 * degree)
        t = DiscreteTexture.from_MTEX(rot, phase=PHASE)
        assert np.allclose(t.orientation.to_matrix()[0], rot.matrix())

    def test_orientation_byEuler(self):
        cs = crystalFrame('m-3m')
        ori = orientation.byEuler(0 * degree, 45 * degree, 0 * degree, cs)
        t = DiscreteTexture.from_MTEX(ori, phase=PHASE)
        assert np.allclose(t.orientation.to_matrix()[0], ori.matrix())
        expected = C * Orientation.from_scipy_rotation(Rotation.from_matrix(ori.matrix()))
        assert np.allclose((C * t)._matrix, expected._matrix)

    def test_same_physical_rotation(self):
        rot = rotation.byEuler(90 * degree, 35.26438968 * degree, 45 * degree)
        t = DiscreteTexture.from_MTEX(rot)
        v_mtex = (rot * vector3d(1, 0, 0)).data
        v_orix = (t.orientation * Vector3d([1, 0, 0])).data[0]
        assert np.allclose(v_orix, v_mtex)

    def test_quaternion_array(self):
        rot = rotation.byEuler(np.array([0., 10., 20.]) * degree, 45 * degree, 0 * degree)
        t = DiscreteTexture.from_MTEX(rot)
        assert t.orientation.shape == (3,)
        assert np.allclose(t.orientation.to_matrix(), rot.matrix())

    def test_invalid_input(self):
        with pytest.raises(TypeError):
            DiscreteTexture.from_MTEX([1, 2, 3])
        with pytest.raises(TypeError):
            DiscreteTexture.from_MTEX("not a rotation")
