"""
04_get_roads.py
Downloads the drivable road network (network_type="drive") within data/raw/study_area_wgs84.geojson
using OSMnx, reprojects the road edges to EPSG:32643, rasterizes them onto the exact 30 m grid
of data/raw/srtm_dem.tif, and computes a Euclidean distance-to-roads raster (in meters) using
scipy.ndimage.distance_transform_edt.

Saves the output as data/processed/dist_to_roads.tif and validates with rasterio.
"""

from pathlib import Path
import time
import geopandas as gpd
import numpy as np
import osmnx as ox
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt


def get_and_process_roads():
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    study_area_path = raw_dir / "study_area_wgs84.geojson"
    dem_path = raw_dir / "srtm_dem.tif"
    roads_cache_path = raw_dir / "roads_utm43n.gpkg"
    output_dist_path = processed_dir / "dist_to_roads.tif"

    if not study_area_path.exists():
        raise FileNotFoundError(f"Study area boundary not found: {study_area_path}")
    if not dem_path.exists():
        raise FileNotFoundError(f"Reference DEM not found: {dem_path}")

    # 1. Download or load cached drivable road network
    if roads_cache_path.exists() and roads_cache_path.stat().st_size > 1024:
        print(f"[INFO] Loading cached road edges from {roads_cache_path.name}...")
        gdf_roads_utm = gpd.read_file(roads_cache_path)
        print(f"[INFO] Loaded {len(gdf_roads_utm)} road edges in CRS: {gdf_roads_utm.crs}")
    else:
        print(f"[INFO] Loading study area boundary from {study_area_path.name}...")
        study_area = gpd.read_file(study_area_path)
        geom = study_area.geometry.iloc[0]

        print("[INFO] Fetching drivable road network (network_type='drive') via OSMnx...")
        ox.settings.timeout = 300
        ox.settings.overpass_rate_limit = False

        t0 = time.time()
        G = ox.graph_from_polygon(geom, network_type="drive", simplify=True)
        print(f"[SUCCESS] Downloaded graph in {time.time() - t0:.1f}s. Nodes: {len(G.nodes)}, Edges: {len(G.edges)}")

        print("[INFO] Converting graph to GeoDataFrame of edges...")
        gdf_edges = ox.graph_to_gdfs(G, nodes=False)

        # 2. Reproject road edges to EPSG:32643
        target_crs = "EPSG:32643"
        print(f"[INFO] Reprojecting road edges to {target_crs}...")
        gdf_roads_utm = gdf_edges.to_crs(target_crs)

        # Clean invalid or empty geometries
        gdf_roads_utm = gdf_roads_utm[~gdf_roads_utm.geometry.is_empty & gdf_roads_utm.geometry.is_valid]

        # Convert complex columns (lists/dicts) to string to enable GPKG export
        for col in gdf_roads_utm.columns:
            if col != "geometry" and gdf_roads_utm[col].dtype == object:
                gdf_roads_utm[col] = gdf_roads_utm[col].astype(str)

        print(f"[INFO] Caching {len(gdf_roads_utm)} road edges to {roads_cache_path.name}...")
        gdf_roads_utm.to_file(roads_cache_path, driver="GPKG")
        print(f"[SUCCESS] Saved cached road edges: {roads_cache_path}")

    # 3. Read reference DEM grid specifications
    print(f"[INFO] Reading reference grid from {dem_path.name}...")
    with rasterio.open(dem_path) as dem_src:
        dem_meta = dem_src.meta.copy()
        dem_shape = (dem_src.height, dem_src.width)
        dem_transform = dem_src.transform
        dem_crs = dem_src.crs
        res_x = abs(dem_src.res[0])
        res_y = abs(dem_src.res[1])
        dem_data = dem_src.read(1)
        dem_nodata = dem_src.nodata

    print(f"  - Target Grid Dimensions: {dem_shape[1]} x {dem_shape[0]} (width x height)")
    print(f"  - Target Resolution:      {res_x:.1f} m x {res_y:.1f} m")
    print(f"  - Target CRS:             {dem_crs}")

    # 4. Rasterize road network onto the exact DEM grid
    print(f"[INFO] Rasterizing {len(gdf_roads_utm)} road geometries onto 30 m grid...")
    # Generate (geometry, value=1) pairs
    shapes = ((geom, 1) for geom in gdf_roads_utm.geometry if geom is not None and not geom.is_empty)

    road_raster = rasterize(
        shapes=shapes,
        out_shape=dem_shape,
        transform=dem_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,  # Captures any 30m pixel touched by a road centerline
    )

    road_pixels = int((road_raster == 1).sum())
    total_pixels = int(road_raster.size)
    print(f"[INFO] Rasterized road pixels: {road_pixels} / {total_pixels} ({road_pixels / total_pixels * 100:.2f}%)")

    # 5. Compute Euclidean distance transform (in meters)
    print("[INFO] Computing Euclidean distance-to-roads raster using distance_transform_edt...")
    t0 = time.time()
    # distance_transform_edt calculates distance to nearest zero pixel.
    # Where road_raster == 1, obstacle is road, so (road_raster == 0) has zeros at roads.
    dist_meters = distance_transform_edt(
        road_raster == 0,
        sampling=(res_y, res_x),
    ).astype(np.float32)

    print(f"[SUCCESS] Distance transform computed in {time.time() - t0:.1f}s.")
    print(f"  - Min distance: {dist_meters.min():.2f} m")
    print(f"  - Max distance: {dist_meters.max():.2f} m (~{dist_meters.max() / 1000:.2f} km)")
    print(f"  - Mean distance: {dist_meters.mean():.2f} m")

    # 6. Save output raster
    out_meta = dem_meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "nodata": -9999.0,
        "compress": "lzw",
    })

    # Mask nodata outside DEM extent if applicable
    if dem_nodata is not None:
        dist_meters[dem_data == dem_nodata] = -9999.0

    print(f"[INFO] Writing distance raster to {output_dist_path}...")
    with rasterio.open(output_dist_path, "w", **out_meta) as dst:
        dst.write(dist_meters, 1)

    print(f"[SUCCESS] Saved output: {output_dist_path} ({output_dist_path.stat().st_size / 1e6:.2f} MB)")

    # 7. Verification with rasterio
    verify_dist_raster(output_dist_path, dem_path)


def verify_dist_raster(dist_path: Path, ref_dem_path: Path):
    """Verify that dist_to_roads.tif matches DEM grid and opens cleanly."""
    print("\n" + "=" * 60)
    print(f"VERIFYING {dist_path.name} WITH RASTERIO")
    print("=" * 60)

    with rasterio.open(dist_path) as src, rasterio.open(ref_dem_path) as ref:
        print(f"  - Driver:      {src.driver}")
        print(f"  - Dimensions:  {src.width} x {src.height} (DEM: {ref.width} x {ref.height})")
        assert (src.width, src.height) == (ref.width, ref.height), "Dimensions do not match DEM!"
        print(f"  - CRS:         {src.crs} (DEM: {ref.crs})")
        assert src.crs == ref.crs, "CRS does not match DEM!"
        print(f"  - Resolution:  {src.res} (DEM: {ref.res})")
        assert src.res == ref.res, "Resolution does not match DEM!"
        print(f"  - Bounds:      {src.bounds}")
        assert src.bounds == ref.bounds, "Bounds do not match DEM!"
        print(f"  - Transform:   {src.transform == ref.transform}")
        assert src.transform == ref.transform, "Affine transform does not match DEM!"
        print(f"  - NoData:      {src.nodata}")

        data = src.read(1)
        valid = data[data != src.nodata]
        print(f"  - Valid pixel count: {len(valid)} / {data.size} ({len(valid) / data.size * 100:.1f}%)")
        print(f"  - Min distance:  {valid.min():.2f} m")
        print(f"  - Max distance:  {valid.max():.2f} m (~{valid.max() / 1000:.2f} km)")
        print(f"  - Mean distance: {valid.mean():.2f} m")
        assert valid.min() == 0.0, f"Expected min distance to be 0.0 m on roads, got {valid.min()}"

    print(f"[SUCCESS] All grid checks passed cleanly for {dist_path.name}.\n")


if __name__ == "__main__":
    get_and_process_roads()
