"""Pure river-network preprocessing (minimum edge length conditioning and rasterization)."""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def screen_river_network(
    river_network_vector: Sequence[str] | str,
    target_resolution_km: float | None = None,
    acute_angle_deg: float = 30.0,
    warning_angle_deg: float = 45.0,
    max_hotspots: int = 10,
) -> dict[str, Any]:
    """Pre-screen a river network vector to diagnose geometry hotspots and recommend mesh resolution.

    Inspects segment lengths, bend/confluence angles, and non-adjacent channel
    clearance on the sphere before running JIGSAW so users can select an
    appropriate ``dResolution_river_network``, ``min_edge_length_river_network``,
    and ``hfun_hmin`` (or simplify problematic bends/channels upfront).

    Parameters
    ----------
    river_network_vector : Sequence[str] | str
        Path(s) to river flowline vector file(s) (raw or conditioned).
    target_resolution_km : float | None, default=None
        Optional planned ``dResolution_river_network`` in kilometers to validate
        against the network's segment lengths and inter-channel clearances.
    acute_angle_deg : float, default=30.0
        Critical threshold (degrees) for sharp bends or acute confluences that
        tend to produce sliver/non-Delaunay triangles.
    warning_angle_deg : float, default=45.0
        Warning threshold (degrees) for tight bends or confluences.
    max_hotspots : int, default=10
        Maximum number of sharpest-angle and tightest-clearance hotspots to
        include in the returned report.

    Returns
    -------
    dict[str, Any]
        Structured diagnostic report with keys ``files``, ``counts``,
        ``segment_length_m``, ``angles_deg``, ``clearance_m``, ``hotspots``,
        ``recommendation``, and ``warnings``.
    """
    from osgeo import ogr
    from pyearth.system.define_global_variables import earth_radius
    from scipy.spatial import cKDTree

    if isinstance(river_network_vector, str):
        raw_candidates = [river_network_vector]
    else:
        raw_candidates = list(river_network_vector)

    candidates: list[str] = []
    for path in raw_candidates:
        if path and os.path.isfile(path) and path not in candidates:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No existing river network vector files found in: {river_network_vector!r}"
        )

    polylines: list[list[tuple[float, float]]] = []
    for path in candidates:
        ds = ogr.Open(path, 0)
        if ds is None:
            raise RuntimeError(f"Failed to open river network vector: {path}")
        try:
            layer = ds.GetLayer(0)
            if layer is None:
                continue
            for feat in layer:
                geom = feat.GetGeometryRef()
                if geom is None:
                    continue
                gname = geom.GetGeometryName()
                if gname == "LINESTRING":
                    pts = [
                        (geom.GetX(i), geom.GetY(i))
                        for i in range(geom.GetPointCount())
                    ]
                    if len(pts) >= 2:
                        polylines.append(pts)
                elif gname == "MULTILINESTRING":
                    for j in range(geom.GetGeometryCount()):
                        sub = geom.GetGeometryRef(j)
                        pts = [
                            (sub.GetX(i), sub.GetY(i))
                            for i in range(sub.GetPointCount())
                        ]
                        if len(pts) >= 2:
                            polylines.append(pts)
        finally:
            ds = None

    if not polylines:
        raise ValueError(f"No valid LINESTRING geometries found in: {candidates!r}")

    # Build unique vertex graph (1e-7 deg ~ 1 cm snap tolerance)
    node_map: dict[tuple[float, float], int] = {}
    nodes: list[tuple[float, float]] = []
    segments: list[tuple[int, int]] = []
    seen_edges: set[tuple[int, int]] = set()
    adj: dict[int, list[int]] = {}
    n_zero_len = 0
    n_dup_seg = 0

    def _get_node(lon: float, lat: float) -> int:
        key = (round(lon, 7), round(lat, 7))
        idx = node_map.get(key)
        if idx is None:
            idx = len(nodes)
            node_map[key] = idx
            nodes.append((lon, lat))
        return idx

    for pts in polylines:
        for i in range(len(pts) - 1):
            u = _get_node(pts[i][0], pts[i][1])
            v = _get_node(pts[i + 1][0], pts[i + 1][1])
            if u == v:
                n_zero_len += 1
                continue
            ekey = (u, v) if u < v else (v, u)
            if ekey in seen_edges:
                n_dup_seg += 1
                continue
            seen_edges.add(ekey)
            segments.append((u, v))
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

    nodes_arr = np.asarray(nodes, dtype=np.float64)
    lon_rad = np.deg2rad(nodes_arr[:, 0])
    lat_rad = np.deg2rad(nodes_arr[:, 1])
    u_nodes = np.column_stack(
        [
            np.cos(lat_rad) * np.cos(lon_rad),
            np.cos(lat_rad) * np.sin(lon_rad),
            np.sin(lat_rad),
        ]
    )

    # 1. Geodesic segment lengths
    seg_arr = np.asarray(segments, dtype=np.int64)
    seg_dots = np.clip(
        np.einsum("ij,ij->i", u_nodes[seg_arr[:, 0]], u_nodes[seg_arr[:, 1]]),
        -1.0,
        1.0,
    )
    seg_lens_m = np.arccos(seg_dots) * float(earth_radius)
    seg_stats = {
        "min": float(np.min(seg_lens_m)),
        "p01": float(np.percentile(seg_lens_m, 1)),
        "p05": float(np.percentile(seg_lens_m, 5)),
        "median": float(np.percentile(seg_lens_m, 50)),
        "p95": float(np.percentile(seg_lens_m, 95)),
        "max": float(np.max(seg_lens_m)),
    }

    # 2. Bend & confluence angles (tangent-plane angles at every vertex of degree >= 2)
    angle_records: list[tuple[float, int, int]] = []
    for n_idx, nbrs in adj.items():
        deg = len(nbrs)
        if deg < 2:
            continue
        p = u_nodes[n_idx]
        tvecs = []
        for nb in nbrs:
            d = u_nodes[nb] - p
            t = d - float(np.dot(d, p)) * p
            tn = float(np.linalg.norm(t))
            if tn > 0.0:
                tvecs.append(t / tn)
        for i in range(len(tvecs)):
            for j in range(i + 1, len(tvecs)):
                ang = math.degrees(
                    math.acos(max(-1.0, min(1.0, float(np.dot(tvecs[i], tvecs[j])))))
                )
                angle_records.append((ang, n_idx, deg))

    angle_records.sort(key=lambda x: x[0])
    if angle_records:
        ang_vals = np.array([a[0] for a in angle_records], dtype=np.float64)
        angle_stats = {
            "min": float(ang_vals[0]),
            "p01": float(np.percentile(ang_vals, 1)),
            "p05": float(np.percentile(ang_vals, 5)),
            "median": float(np.percentile(ang_vals, 50)),
            "n_acute": int((ang_vals < acute_angle_deg).sum()),
            "n_acute_bends": int(
                sum(1 for a, _, d in angle_records if a < acute_angle_deg and d == 2)
            ),
            "n_acute_confluences": int(
                sum(1 for a, _, d in angle_records if a < acute_angle_deg and d >= 3)
            ),
            "n_warning": int((ang_vals < warning_angle_deg).sum()),
        }
    else:
        angle_stats = {
            "min": 180.0,
            "p01": 180.0,
            "p05": 180.0,
            "median": 180.0,
            "n_acute": 0,
            "n_acute_bends": 0,
            "n_acute_confluences": 0,
            "n_warning": 0,
        }

    angle_hotspots = [
        {
            "angle_deg": round(ang, 2),
            "degree": deg,
            "kind": "bend" if deg == 2 else "confluence",
            "lon": round(float(nodes_arr[n_idx, 0]), 6),
            "lat": round(float(nodes_arr[n_idx, 1]), 6),
            "wkt": f"POINT ({nodes_arr[n_idx, 0]:.6f} {nodes_arr[n_idx, 1]:.6f})",
        }
        for ang, n_idx, deg in angle_records[:max_hotspots]
    ]

    # 3. Non-adjacent vertex clearance (excluding 1-hop and 2-hop graph neighbors)
    target_m = (
        float(target_resolution_km) * 1000.0
        if target_resolution_km is not None
        else seg_stats["median"]
    )
    search_radius_m = max(target_m * 1.5, min(seg_stats["median"] * 1.5, 25000.0))
    tree = cKDTree(u_nodes)
    raw_pairs = tree.query_pairs(search_radius_m / float(earth_radius))
    nbr_sets = {n: set(ns) for n, ns in adj.items()}

    clearance_records: list[tuple[float, int, int]] = []
    for i, j in raw_pairs:
        if (i, j) in seen_edges:
            continue
        if nbr_sets.get(i, set()) & nbr_sets.get(j, set()):
            continue
        d_m = math.acos(
            max(-1.0, min(1.0, float(np.dot(u_nodes[i], u_nodes[j]))))
        ) * float(earth_radius)
        clearance_records.append((d_m, i, j))

    clearance_records.sort(key=lambda x: x[0])
    if clearance_records:
        c_vals = np.array([c[0] for c in clearance_records], dtype=np.float64)
        clearance_stats = {
            "search_radius_m": float(search_radius_m),
            "min": float(c_vals[0]),
            "p05": float(np.percentile(c_vals, 5)),
            "median": float(np.percentile(c_vals, 50)),
            "n_pairs_within_search": int(len(c_vals)),
            "n_pairs_closer_than_target": int((c_vals < target_m).sum()),
        }
    else:
        clearance_stats = {
            "search_radius_m": float(search_radius_m),
            "min": float(search_radius_m),
            "p05": float(search_radius_m),
            "median": float(search_radius_m),
            "n_pairs_within_search": 0,
            "n_pairs_closer_than_target": 0,
        }

    clearance_hotspots = [
        {
            "distance_m": round(d_m, 1),
            "lon1": round(float(nodes_arr[i, 0]), 6),
            "lat1": round(float(nodes_arr[i, 1]), 6),
            "lon2": round(float(nodes_arr[j, 0]), 6),
            "lat2": round(float(nodes_arr[j, 1]), 6),
            "wkt": (
                f"LINESTRING ({nodes_arr[i, 0]:.6f} {nodes_arr[i, 1]:.6f}, "
                f"{nodes_arr[j, 0]:.6f} {nodes_arr[j, 1]:.6f})"
            ),
        }
        for d_m, i, j in clearance_records[:max_hotspots]
    ]

    # 4. Derive recommended mesh resolution parameters & actionable warnings
    scale_m = min(seg_stats["p05"], clearance_stats["p05"])
    rec_res_km = max(0.5, round((scale_m / 1000.0) * 2.0) / 2.0)
    rec_min_edge_m = rec_res_km * 1000.0
    rec_hfun_hmin_km = max(
        0.25,
        round(min(0.5 * rec_res_km, max(0.25, 0.5 * seg_stats["min"] / 1000.0)), 2),
    )

    warnings: list[str] = []
    if n_zero_len > 0 or n_dup_seg > 0:
        warnings.append(
            f"Found {n_zero_len} zero-length and {n_dup_seg} duplicate river segment(s)."
        )
    if angle_stats["n_acute"] > 0:
        warnings.append(
            f"Found {angle_stats['n_acute']} sharp angle(s) < {acute_angle_deg:.0f} deg "
            f"(min={angle_stats['min']:.1f} deg; {angle_stats['n_acute_bends']} bends, "
            f"{angle_stats['n_acute_confluences']} confluences) — high risk of "
            "sliver/non-Delaunay triangles."
        )
    if target_resolution_km is not None:
        n_short = int((seg_lens_m < target_m).sum())
        if n_short > 0:
            warnings.append(
                f"{n_short}/{len(seg_lens_m)} segments are shorter than "
                f"target_resolution_km={target_resolution_km:.2f} km "
                f"(min={seg_stats['min']:.0f} m, p05={seg_stats['p05']:.0f} m)."
            )
        if clearance_stats["n_pairs_closer_than_target"] > 0:
            warnings.append(
                f"{clearance_stats['n_pairs_closer_than_target']} non-adjacent channel "
                f"vertex pair(s) are closer than {target_resolution_km:.2f} km "
                f"(min={clearance_stats['min']:.0f} m, p05={clearance_stats['p05']:.0f} m)."
            )

    recommendation = {
        "dResolution_river_network_km": rec_res_km,
        "min_edge_length_river_network_m": rec_min_edge_m,
        "hfun_hmin_km": rec_hfun_hmin_km,
        "target_resolution_km": target_resolution_km,
        "n_segments_shorter_than_target": (
            int((seg_lens_m < target_m).sum())
            if target_resolution_km is not None
            else 0
        ),
    }

    return {
        "files": candidates,
        "counts": {
            "polylines": len(polylines),
            "vertices": len(nodes),
            "segments": len(segments),
            "zero_length_segments": n_zero_len,
            "duplicate_segments": n_dup_seg,
        },
        "segment_length_m": seg_stats,
        "angles_deg": angle_stats,
        "clearance_m": clearance_stats,
        "hotspots": {
            "sharpest_angles": angle_hotspots,
            "tightest_clearances": clearance_hotspots,
        },
        "recommendation": recommendation,
        "warnings": warnings,
    }


def preprocess_river_network(
    river_network_vector: Sequence[str] | str,
    output_workspace: str,
    min_edge_length_meter: float | None = None,
    mode: str = "all",
    rasterize: bool = False,
    resolution_km: float = 3.0,
    resolution_deg: float | None = None,
    screen: bool = True,
) -> dict[str, Any]:
    """Preprocess river network vector(s) for mesh geometry constraints and/or spacing.

    Parameters
    ----------
    river_network_vector : Sequence[str] | str
        Input river flowline vector file path(s) (read-only; never mutated in place).
    output_workspace : str
        Base output directory; river artifacts are written under
        ``<output_workspace>/river_network/``.
    min_edge_length_meter : float | None, default=None
        Optional minimum straight-line edge length in meters enforced via
        ``pyearthriver.pyrivergraph.enforce_min_edge_length``. Must be ``> 0``
        when provided.
    mode : str, default="auto"
        Edge enforcement mode passed to ``pyrivergraph.enforce_min_edge_length``
        (``"auto"``, ``"ends"``, ``"first"``, ``"last"``, or ``"all"``).
    rasterize : bool, default=False
        Whether to rasterize the active (conditioned or input) river network
        vector to a global GeoTIFF spacing mask.
    resolution_km : float, default=3.0
        Target river spacing resolution in kilometers used to derive raster grid
        spacing (``30 / 3600 * resolution_km`` degrees) when ``resolution_deg``
        is not explicitly provided.
    resolution_deg : float | None, default=None
        Explicit target global raster pixel size in degrees (e.g., from the
        unified JIGSAW ``spac`` grid ``360.0 / ncolumn_space``). Overrides
        ``resolution_km`` for rasterization when provided.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``vectors`` (list of active river vector paths)
        and ``raster`` (path to GeoTIFF spacing raster, or ``""``).
    """
    if isinstance(river_network_vector, str):
        raw_candidates = [river_network_vector]
    else:
        raw_candidates = list(river_network_vector)

    candidates: list[str] = []
    for path in raw_candidates:
        if path and os.path.isfile(path) and path not in candidates:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No existing river network vector files found in: {river_network_vector!r}"
        )

    min_edge_m: float | None = (
        float(min_edge_length_meter) if min_edge_length_meter is not None else None
    )
    if min_edge_m is not None and min_edge_m <= 0:
        raise ValueError(
            f"min_edge_length_meter must be > 0, got {min_edge_length_meter}"
        )

    ws_river = os.path.join(str(output_workspace), "river_network")
    os.makedirs(ws_river, exist_ok=True)

    if min_edge_m is not None:
        from osgeo import ogr
        from pyearthriver.classes.rivergraph import pyrivergraph
        from pyearthriver.formats.export_flowline import export_flowline_to_vector
        from pyearthriver.formats.load_flowline import read_flowline_from_vector

        def _read_preserved_attributes(
            sFilename_src: str,
        ) -> tuple[list[str], list[list[Any]], list[str]]:
            """Read stream_segment / stream_order attributes from input vector if present."""
            ds = ogr.Open(sFilename_src, 0)
            if ds is None:
                return [], [], []
            try:
                layer = ds.GetLayer(0)
                if layer is None:
                    return [], [], []
                layer_defn = layer.GetLayerDefn()
                field_names = [
                    layer_defn.GetFieldDefn(i).GetName()
                    for i in range(layer_defn.GetFieldCount())
                ]
                wanted = [
                    name
                    for name in ("stream_segment", "stream_order")
                    if name in field_names
                ]
                if not wanted:
                    return [], [], []
                data: list[list[Any]] = [[] for _ in wanted]
                for feat in layer:
                    geom = feat.GetGeometryRef()
                    if geom is None:
                        continue
                    gtype = geom.GetGeometryName()
                    if gtype == "LINESTRING":
                        for idx, name in enumerate(wanted):
                            data[idx].append(int(feat.GetField(name)))
                    elif gtype == "MULTILINESTRING":
                        for _ in range(geom.GetGeometryCount()):
                            for idx, name in enumerate(wanted):
                                data[idx].append(int(feat.GetField(name)))
                dtypes = ["int"] * len(wanted)
                return wanted, data, dtypes
            finally:
                ds = None

        active_vectors: list[str] = []
        for src in candidates:
            stem = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(ws_river, f"{stem}_conditioned.geojson")
            logger.info(
                "Conditioning river network (min edge %.1f m, mode=%s): %s -> %s",
                min_edge_m,
                mode,
                src,
                dst,
            )
            attr_fields, attr_data, attr_dtypes = _read_preserved_attributes(src)
            flowlines = read_flowline_from_vector(src)
            graph = pyrivergraph(flowlines)
            graph.enforce_min_edge_length(min_edge_m, mode=mode)
            if (
                attr_fields
                and graph.aFlowline
                and len(attr_data[0]) == len(graph.aFlowline)
            ):
                export_flowline_to_vector(
                    graph.aFlowline,
                    dst,
                    aAttribute_field=attr_fields,
                    aAttribute_data=attr_data,
                    aAttribute_dtype=attr_dtypes,
                )
            else:
                graph.export_graph(sFilename_flowline_in=dst)
            active_vectors.append(dst)
    else:
        active_vectors = candidates

    screening: dict[str, Any] | None = None
    if screen:
        try:
            screening = screen_river_network(
                active_vectors,
                target_resolution_km=float(resolution_km),
            )
            seg = screening["segment_length_m"]
            ang = screening["angles_deg"]
            clr = screening["clearance_m"]
            rec = screening["recommendation"]
            sep = "#" + "-" * 60
            lines = [
                sep,
                "# River network pre-screening summary",
                sep,
                (
                    f"  Segments   : {screening['counts']['segments']} "
                    f"(min={seg['min']:.0f} m, p05={seg['p05']:.0f} m, "
                    f"median={seg['median']:.0f} m)"
                ),
                (
                    f"  Angles     : min={ang['min']:.1f} deg "
                    f"(<30 deg: {ang['n_acute']}, <45 deg: {ang['n_warning']})"
                ),
                (
                    f"  Clearance  : min={clr['min']:.0f} m, "
                    f"p05={clr['p05']:.0f} m "
                    f"(pairs < target: {clr['n_pairs_closer_than_target']})"
                ),
                (
                    f"  Recommended: dResolution_river_network="
                    f"{rec['dResolution_river_network_km']:.1f} km, "
                    f"min_edge_length_river_network="
                    f"{rec['min_edge_length_river_network_m']:.0f} m, "
                    f"hfun_hmin={rec['hfun_hmin_km']:.2f} km"
                ),
            ]
            if screening["warnings"]:
                lines.append("  Warnings   :")
                for warn in screening["warnings"]:
                    lines.append(f"    - {warn}")
            lines.append(sep)
            report_block = "\n".join(lines)
            if screening["warnings"]:
                logger.warning("\n%s", report_block)
            else:
                logger.info("\n%s", report_block)
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning("River network pre-screening skipped: %s", exc)

    raster_out = ""
    if rasterize:
        from pyearth.toolbox.conversion.convert_vector_to_global_raster import (
            convert_vector_to_global_raster,
        )

        res_deg = (
            float(resolution_deg)
            if resolution_deg is not None
            else 30.0 / 3600.0 * float(resolution_km)
        )
        stem = os.path.splitext(os.path.basename(active_vectors[0]))[0]
        raster_out = os.path.join(ws_river, f"{stem}.tif")
        logger.info("Rasterizing river network mask to: %s", raster_out)
        convert_vector_to_global_raster(
            active_vectors[0],
            raster_out,
            res_deg,
            res_deg,
        )

    return {
        "vectors": active_vectors,
        "raster": raster_out,
        "screening": screening,
    }
