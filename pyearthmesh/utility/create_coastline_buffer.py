import os

from osgeo import ogr


def _prepare_coastline_vector(
    sFilename_in,
    sFilename_out,
    iFlag_antarctic=0,
    iFlag_simplify_coastline=0,
    dTolerance_simplify=0.001,
):
    """Filter Antarctic polygons and/or simplify coastline vertices using OGR."""
    pDs_in = ogr.Open(sFilename_in, 0)
    if pDs_in is None:
        raise RuntimeError(f"Failed to open coastline vector file: {sFilename_in}")

    try:
        pLayer_in = pDs_in.GetLayer()
        if pLayer_in is None:
            raise RuntimeError(
                f"No layer found in coastline vector file: {sFilename_in}"
            )

        pDriver = pDs_in.GetDriver()
        if os.path.exists(sFilename_out):
            pDriver.DeleteDataSource(sFilename_out)

        pDs_out = pDriver.CreateDataSource(sFilename_out)
        if pDs_out is None:
            raise RuntimeError(
                f"Failed to create prepared coastline file: {sFilename_out}"
            )

        try:
            pSrs = pLayer_in.GetSpatialRef()
            pLayer_out = pDs_out.CreateLayer(
                pLayer_in.GetName(), srs=pSrs, geom_type=pLayer_in.GetGeomType()
            )
            pLayer_defn = pLayer_in.GetLayerDefn()
            for i in range(pLayer_defn.GetFieldCount()):
                pLayer_out.CreateField(pLayer_defn.GetFieldDefn(i))

            pOut_defn = pLayer_out.GetLayerDefn()
            for pFeat in pLayer_in:
                pGeom = pFeat.GetGeometryRef()
                if pGeom is None:
                    continue

                if not iFlag_antarctic:
                    _, _, _, max_y = pGeom.GetEnvelope()
                    if max_y < -60.0:
                        continue

                pGeom_out = pGeom.Clone()
                if iFlag_simplify_coastline:
                    pGeom_out = pGeom_out.SimplifyPreserveTopology(dTolerance_simplify)

                pFeat_out = ogr.Feature(pOut_defn)
                for i in range(pOut_defn.GetFieldCount()):
                    pFeat_out.SetField(i, pFeat.GetField(i))
                pFeat_out.SetGeometry(pGeom_out)
                pLayer_out.CreateFeature(pFeat_out)
                pFeat_out = None
        finally:
            pDs_out = None
    finally:
        pDs_in = None

    return sFilename_out


def create_coastline_buffer(
    dThreshold_area_island,
    dDistance_buffer_meter,
    sFilename_out,
    iFlag_antarctic_in=0,
    sResolution_nature_earth_coastline_in="110m",
    iFlag_simplify_in=1,
    iFlag_simplify_coastline_in=0,
    dTolerance_simplify_in=0.001,
    iFlag_verbose_in=0,
):
    """
    Create buffer zones around coastlines from Natural Earth data using pyearth and pyearthbuffer.

    Parameters
    ----------
    dThreshold_area_island : float
        Minimum island area in square meters to include
    dDistance_buffer_meter : float
        Buffer distance in meters
    sFilename_out : str
        Output file path
    iFlag_antarctic_in : int, optional
        Include Antarctic coastline (default: 0 = no)
    sResolution_nature_earth_coastline_in : str, optional
        Natural Earth resolution: "110m", "50m", or "10m" (default: "110m")
    iFlag_simplify_in : int, optional
        Buffer simplification mode (default: 1 = dissolve and split)
        - 0: No simplification (individual overlapping buffers)
        - 1: Dissolve overlapping buffers and split into individual polygons
    iFlag_simplify_coastline_in : int, optional
        Coastline vertex simplification flag (default: 0 = no simplification)
    dTolerance_simplify_in : float, optional
        Tolerance in degrees for coastline simplification (default: 0.001)
    iFlag_verbose_in : int, optional
        Verbosity level (default: 0)

    Returns
    -------
    int
        Number of buffer features created
    """
    from pyearth.toolbox.data.ocean.define_land_ocean_mask import (
        create_land_ocean_vector_mask_naturalearth,
    )
    from pyearth.toolbox.management.vector.remove_small_polygon import (
        remove_small_polygon,
    )

    try:
        from pyearthbuffer.utility.create_gcs_buffer_zone import (
            create_buffer_zone_polygon_file,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "pyearthbuffer":
            raise
        raise ModuleNotFoundError(
            "create_coastline_buffer requires pyearthbuffer; "
            "install it with `pip install pyearthbuffer` or `pip install pyearthmesh[buffer]`."
        ) from exc

    sWorkspace_output = os.path.dirname(sFilename_out)
    if not sWorkspace_output:
        sWorkspace_output = os.getcwd()
    os.makedirs(sWorkspace_output, exist_ok=True)

    sFilename_naturalearth = os.path.join(
        sWorkspace_output, "land_ocean_mask_naturalearth.parquet"
    )
    create_land_ocean_vector_mask_naturalearth(
        sFilename_naturalearth,
        sResolution_coastal=sResolution_nature_earth_coastline_in,
    )

    sFilename_wo_island = os.path.join(
        sWorkspace_output, "land_ocean_mask_wo_island.parquet"
    )
    remove_small_polygon(
        sFilename_naturalearth, sFilename_wo_island, dThreshold_area_island
    )

    sFilename_coastline = sFilename_wo_island
    if not iFlag_antarctic_in or iFlag_simplify_coastline_in:
        sFilename_prepared = os.path.join(
            sWorkspace_output, "land_ocean_mask_prepared.parquet"
        )
        sFilename_coastline = _prepare_coastline_vector(
            sFilename_wo_island,
            sFilename_prepared,
            iFlag_antarctic=iFlag_antarctic_in,
            iFlag_simplify_coastline=iFlag_simplify_coastline_in,
            dTolerance_simplify=dTolerance_simplify_in,
        )

    create_buffer_zone_polygon_file(
        sFilename_coastline,
        sFilename_out,
        dThreshold_area_island,
        dDistance_buffer_meter,
        iFlag_simplify=iFlag_simplify_in,
        verbose=iFlag_verbose_in,
    )

    n_buffered = 0
    pDs = ogr.Open(sFilename_out, 0)
    if pDs is not None:
        pLayer = pDs.GetLayer()
        if pLayer is not None:
            n_buffered = pLayer.GetFeatureCount()
        pDs = None

    return n_buffered
