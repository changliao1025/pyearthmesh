import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    from osgeo import ogr as _real_ogr  # noqa: F401
except ModuleNotFoundError:
    _osgeo_mod = types.ModuleType("osgeo")
    _ogr_mod = types.ModuleType("osgeo.ogr")
    _ogr_mod.Open = MagicMock()
    _ogr_mod.Feature = MagicMock()
    _ogr_mod.wkbPolygon = 3
    _osgeo_mod.ogr = _ogr_mod
    sys.modules.setdefault("osgeo", _osgeo_mod)
    sys.modules.setdefault("osgeo.ogr", _ogr_mod)

import pyearthmesh.utility.coastline.extend_land_mask_to_rivers as extend_mod


def _make_pyearth_modules():
    pyearth_mod = types.ModuleType("pyearth")
    gis_mod = types.ModuleType("pyearth.gis")
    gdal_mod = types.ModuleType("pyearth.gis.gdal")
    vec_support_mod = types.ModuleType("pyearth.gis.gdal.gdal_vector_format_support")
    vec_support_mod.get_vector_driver_from_filename = MagicMock()
    geom_mod = types.ModuleType("pyearth.gis.geometry")
    dist_mod = types.ModuleType(
        "pyearth.gis.geometry.calculate_distance_based_on_longitude_latitude"
    )
    dist_mod.calculate_distance_based_on_longitude_latitude = MagicMock()

    toolbox_mod = types.ModuleType("pyearth.toolbox")
    mgmt_mod = types.ModuleType("pyearth.toolbox.management")
    vec_mod = types.ModuleType("pyearth.toolbox.management.vector")
    merge_mod = types.ModuleType("pyearth.toolbox.management.vector.merge_features")
    merge_mod.merge_features = MagicMock()
    rem_mod = types.ModuleType(
        "pyearth.toolbox.management.vector.remove_internal_polygon"
    )
    rem_mod.remove_internal_polygon = MagicMock()

    return {
        "pyearth": pyearth_mod,
        "pyearth.gis": gis_mod,
        "pyearth.gis.gdal": gdal_mod,
        "pyearth.gis.gdal.gdal_vector_format_support": vec_support_mod,
        "pyearth.gis.geometry": geom_mod,
        "pyearth.gis.geometry.calculate_distance_based_on_longitude_latitude": dist_mod,
        "pyearth.toolbox": toolbox_mod,
        "pyearth.toolbox.management": mgmt_mod,
        "pyearth.toolbox.management.vector": vec_mod,
        "pyearth.toolbox.management.vector.merge_features": merge_mod,
        "pyearth.toolbox.management.vector.remove_internal_polygon": rem_mod,
    }


class TestExtendLandMaskToRivers(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_import_does_not_require_pyearthbuffer(self):
        with patch.dict(sys.modules, {"pyearthbuffer": None}):
            reloaded = importlib.reload(extend_mod)
            self.assertTrue(hasattr(reloaded, "extend_land_mask_to_rivers"))

    def test_geometries_bbox_overlap(self):
        self.assertTrue(
            extend_mod.geometries_bbox_overlap(
                (0.0, 2.0, 0.0, 2.0), (1.0, 3.0, 1.0, 3.0)
            )
        )
        self.assertFalse(
            extend_mod.geometries_bbox_overlap(
                (0.0, 1.0, 0.0, 1.0), (2.0, 3.0, 2.0, 3.0)
            )
        )

    def test_missing_pyearthbuffer_has_helpful_error(self):
        modules = _make_pyearth_modules()
        modules["pyearthbuffer"] = None
        land_file = str(self.workspace / "land.geojson")
        out_file = str(self.workspace / "land_updated.geojson")

        with patch.dict(sys.modules, modules):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                extend_mod.extend_land_mask_to_rivers([], land_file, out_file)
        self.assertIn("pyearthbuffer", str(ctx.exception))

    def test_missing_land_file_raises(self):
        modules = _make_pyearth_modules()
        pkg_mod = types.ModuleType("pyearthbuffer")
        pkg_mod.gcsbuffer = MagicMock()
        modules["pyearthbuffer"] = pkg_mod

        land_file = str(self.workspace / "does_not_exist.geojson")
        out_file = str(self.workspace / "land_updated.geojson")

        with patch.dict(sys.modules, modules):
            with self.assertRaises(FileNotFoundError):
                extend_mod.extend_land_mask_to_rivers([], land_file, out_file)


if __name__ == "__main__":
    unittest.main()
