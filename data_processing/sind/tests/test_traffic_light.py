import unittest

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None

try:
    import pandas as pd
except ModuleNotFoundError:  # pragma: no cover
    pd = None

try:
    from data_processing.sind.traffic_light import (
        extract_sind_tl_wide_schema,
        get_tl_frame_mapping,
        tl_state_to_lane_type,
    )
except ModuleNotFoundError:  # pragma: no cover
    extract_sind_tl_wide_schema = None
    get_tl_frame_mapping = None
    tl_state_to_lane_type = None


@unittest.skipIf(pd is None or np is None or tl_state_to_lane_type is None, "pandas/numpy required")
class TestTrafficLight(unittest.TestCase):
    def test_tl_state_to_lane_type(self):
        self.assertEqual(tl_state_to_lane_type("green"), "green_light")
        self.assertEqual(tl_state_to_lane_type("red"), "red_light")
        self.assertEqual(tl_state_to_lane_type("yellow"), "yellow_light")
        self.assertEqual(tl_state_to_lane_type(3), "yellow_light")
        self.assertEqual(tl_state_to_lane_type(1), "green_light")
        self.assertEqual(tl_state_to_lane_type(0), "red_light")

    def test_wide_schema_and_mapping(self):
        df = pd.DataFrame(
            {
                "RawFrameID": [0, 1],
                "timestamp(ms)": [100.0, 200.0],
                "Traffic light 1": [1, 0],
                "Traffic light 2": [0, 3],
            }
        )
        frame_col, ts_col, tl_cols = extract_sind_tl_wide_schema(df)
        self.assertEqual(frame_col, "RawFrameID")
        self.assertEqual(ts_col, "timestamp(ms)")
        self.assertEqual([tid for tid, _ in tl_cols], [1, 2])

        mapping = get_tl_frame_mapping(df)
        self.assertEqual(mapping[(0, 1)], "green_light")
        self.assertEqual(mapping[(1, 1)], "red_light")
        self.assertEqual(mapping[(0, 2)], "red_light")
        self.assertEqual(mapping[(1, 2)], "yellow_light")


if __name__ == "__main__":
    unittest.main()
