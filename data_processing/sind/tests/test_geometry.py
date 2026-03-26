import unittest

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None

try:
    from data_processing.sind.geometry import (
        apply_agent_transform_inplace,
        crop_lanes_by_radius,
        estimate_intersection_center,
        resample_polyline,
    )
except ModuleNotFoundError:  # pragma: no cover
    apply_agent_transform_inplace = None
    crop_lanes_by_radius = None
    estimate_intersection_center = None
    resample_polyline = None


@unittest.skipIf(np is None or resample_polyline is None, "numpy (and project deps) required")
class TestGeometry(unittest.TestCase):
    def test_resample_polyline_shapes(self):
        pts = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
        out = resample_polyline(pts, n=20)
        self.assertEqual(out.shape, (20, 2))
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(out[0], pts[0])
        np.testing.assert_allclose(out[-1], pts[-1])

    def test_estimate_intersection_center_nonempty(self):
        road_points = np.zeros((3, 20, 2), dtype=np.float64)
        road_points[0, 0] = [0.0, 0.0]
        road_points[0, -1] = [10.0, 0.0]
        road_points[1, 0] = [0.0, 0.0]
        road_points[1, -1] = [0.0, 10.0]
        road_points[2, 0] = [0.0, 0.0]
        road_points[2, -1] = [-10.0, 0.0]
        c = estimate_intersection_center(road_points, bin_size_m=5.0, min_count=2)
        self.assertIsNotNone(c)
        self.assertEqual(np.asarray(c).shape, (2,))

    def test_crop_lanes_by_radius(self):
        road_points = np.zeros((2, 20, 2), dtype=np.float64)
        road_points[0] += np.array([1.0, 1.0])
        road_points[1] += np.array([100.0, 100.0])
        lane_types = np.ones((2, 3), dtype=np.float64)

        rp, lt = crop_lanes_by_radius(road_points, lane_types, radius_m=10.0)
        self.assertEqual(rp.shape[0], 1)
        self.assertEqual(lt.shape[0], 1)

    def test_apply_agent_transform_inplace(self):
        agent_states = np.array([[1.0, 2.0, 0.0, 1.0, 0.0, 4.0, 2.0]], dtype=np.float64)
        apply_agent_transform_inplace(agent_states, rotation_rad=0.0, flip_x=True, flip_y=False, dx=3.0, dy=-1.0)
        # x flipped then translated
        self.assertAlmostEqual(agent_states[0, 0], -1.0 + 3.0)
        self.assertAlmostEqual(agent_states[0, 1], 2.0 - 1.0)
        # heading x component flipped
        self.assertAlmostEqual(agent_states[0, 3], -1.0)


if __name__ == "__main__":
    unittest.main()
