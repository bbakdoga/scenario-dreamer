import unittest
import tempfile
from pathlib import Path

try:
  import numpy as np
except ModuleNotFoundError:  # pragma: no cover
  np = None

try:
  from data_processing.sind.io_utils import parse_lanelet_osm
except ModuleNotFoundError:  # pragma: no cover
  parse_lanelet_osm = None


@unittest.skipIf(np is None or parse_lanelet_osm is None, "numpy (and project deps) required")
class TestIOUtils(unittest.TestCase):
    def test_parse_lanelet_osm_minimal(self):
        # Minimal OSM with two ways and one lanelet relation.
        osm = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6" generator="unit-test">
  <node id="1" lat="0.0" lon="0.0" />
  <node id="2" lat="0.0" lon="0.0001" />
  <node id="3" lat="0.0001" lon="0.0" />
  <node id="4" lat="0.0001" lon="0.0001" />

  <way id="10">
    <nd ref="1"/>
    <nd ref="2"/>
  </way>
  <way id="11">
    <nd ref="3"/>
    <nd ref="4"/>
  </way>

  <relation id="20">
    <tag k="type" v="lanelet"/>
    <member type="way" ref="10" role="left"/>
    <member type="way" ref="11" role="right"/>
  </relation>
</osm>
"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "map.osm"
            p.write_text(osm)
            road_points, lane_types, tl = parse_lanelet_osm(p, max_lanes=256)

        self.assertEqual(road_points.ndim, 3)
        self.assertEqual(road_points.shape[1:], (20, 2))
        self.assertEqual(lane_types.shape[1], 4)
        self.assertIsInstance(tl, dict)


if __name__ == "__main__":
    unittest.main()
