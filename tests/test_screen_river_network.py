import json
import os
import tempfile
import unittest

from pyearthmesh.utility.preprocess.river_network import (
    preprocess_river_network,
    screen_river_network,
)


def _write_geojson_lines(path: str, lines: list[list[tuple[float, float]]]) -> None:
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"id": i},
                "geometry": {"type": "LineString", "coordinates": coords},
            }
            for i, coords in enumerate(lines)
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f)


class TestScreenRiverNetwork(unittest.TestCase):
    def test_detects_acute_angle_and_short_segments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "rivers.geojson")
            # Sharp ~14 deg bend at (0.05, 0.0) and a parallel branch ~1.1 km north
            _write_geojson_lines(
                src,
                [
                    [(0.0, 0.0), (0.05, 0.0), (0.0, 0.012)],
                    [(0.0, 0.025), (0.05, 0.025)],
                ],
            )
            report = screen_river_network(src, target_resolution_km=5.0)
            self.assertEqual(report["counts"]["segments"], 3)
            self.assertGreaterEqual(report["angles_deg"]["n_acute"], 1)
            self.assertLess(report["angles_deg"]["min"], 20.0)
            self.assertEqual(report["hotspots"]["sharpest_angles"][0]["kind"], "bend")
            self.assertGreater(report["clearance_m"]["n_pairs_closer_than_target"], 0)
            self.assertGreater(len(report["warnings"]), 0)
            rec = report["recommendation"]
            self.assertGreater(rec["dResolution_river_network_km"], 0.0)
            self.assertGreater(rec["hfun_hmin_km"], 0.0)

    def test_preprocess_river_network_includes_screening_and_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "rivers.geojson")
            _write_geojson_lines(
                src,
                [
                    [(0.0, 0.0), (0.05, 0.0), (0.0, 0.012)],
                ],
            )
            with self.assertLogs(
                "pyearthmesh.utility.preprocess.river_network", level="INFO"
            ) as cm:
                res = preprocess_river_network(
                    src,
                    tmpdir,
                    min_edge_length_meter=None,
                    rasterize=False,
                    resolution_km=5.0,
                    screen=True,
                )
            self.assertIsNotNone(res["screening"])
            joined = "\n".join(cm.output)
            self.assertIn("River network pre-screening summary", joined)
            self.assertIn("dResolution_river_network=", joined)


if __name__ == "__main__":
    unittest.main()
