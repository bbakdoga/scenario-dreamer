import unittest

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None

try:
    from data_processing.sind.features import (
        build_agents_at_frame,
        build_lane_lane_types,
        full_edge_index,
        onehot3,
        onehot6_waymo,
    )
except ModuleNotFoundError:  # pragma: no cover
    build_agents_at_frame = None
    build_lane_lane_types = None
    full_edge_index = None
    onehot3 = None
    onehot6_waymo = None


class _MiniDF:
    """Tiny DataFrame-like object sufficient for build_agents_at_frame tests."""

    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, key):
        # Support df[df["frame_id"] == frame_id]
        if isinstance(key, np.ndarray):
            rows = [r for r, keep in zip(self._rows, key.tolist()) if keep]
            return _MiniDF(rows)
        if isinstance(key, str):
            return np.array([r.get(key) for r in self._rows])
        raise TypeError(type(key))

    def iterrows(self):
        for i, r in enumerate(self._rows):
            yield i, r


@unittest.skipIf(np is None or build_agents_at_frame is None, "numpy/torch (and project deps) required")
class TestFeatures(unittest.TestCase):
    def test_onehots(self):
        v6 = onehot6_waymo("self")
        self.assertEqual(v6.shape, (6,))
        self.assertAlmostEqual(float(v6.sum()), 1.0)

        v3 = onehot3("lane")
        self.assertEqual(v3.shape, (4,))
        self.assertAlmostEqual(float(v3.sum()), 1.0)

    def test_full_edge_index(self):
        ei = full_edge_index(2, 3)
        self.assertEqual(tuple(ei.shape), (2, 6))

    def test_build_lane_lane_types(self):
        road_points = np.zeros((2, 20, 2), dtype=np.float64)
        road_points[0, 0] = [0.0, 0.0]
        road_points[0, -1] = [1.0, 0.0]
        road_points[1, 0] = [1.1, 0.0]
        road_points[1, -1] = [2.0, 0.0]

        types = build_lane_lane_types(road_points, succ_thresh=0.5)
        self.assertEqual(types.shape, (4, 6))
        self.assertTrue(np.allclose(types.sum(axis=1), 1.0))

    def test_build_agents_at_frame_minidf(self):
        veh = _MiniDF([
            {"frame_id": 0, "x": 0.0, "y": 0.0, "vx": 1.0, "vy": 0.0, "length": 4.0, "width": 2.0},
            {"frame_id": 1, "x": 10.0, "y": 0.0, "vx": 1.0, "vy": 0.0, "length": 4.0, "width": 2.0},
        ])
        ped = _MiniDF([
            {"frame_id": 0, "x": 0.0, "y": 1.0, "vx": 0.0, "vy": 1.0},
        ])

        A, T = build_agents_at_frame(veh, ped, frame_id=0, max_agents=64)
        self.assertEqual(A.shape[1], 7)
        self.assertEqual(T.shape[1], 3)
        self.assertGreaterEqual(A.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
