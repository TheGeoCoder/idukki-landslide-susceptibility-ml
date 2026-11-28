"""
02_gee_download.py
Downloads three 30 m GeoTIFFs reprojected to EPSG:32643 directly into data/raw/
using Google Earth Engine (earthengine-api) and geemap:
  1. srtm_dem.tif: Elevation from USGS/SRTMGL1_003
  2. sentinel2_ndvi.tif: Median cloud-masked NDVI from COPERNICUS/S2_SR_HARMONIZED
     (Jan–May pre-monsoon dry season of latest complete year)
  3. chirps_monsoon_rain.tif: Cumulative June–September SW monsoon rainfall from
     UCSB-CHG/CHIRPS/DAILY (averaged over the last 5 years)

Validates that all three GeoTIFFs open cleanly with rasterio.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import ee
import geemap
import rasterio
import requests
from rasterio.merge import merge

DEFAULT_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "wired-rhino-478106-p7")


def initialize_earth_engine(project_id: str):
    """Initialize Earth Engine with specified project ID."""
    print(f"[INFO] Initializing Google Earth Engine with project: '{project_id}'...")
    try:
        ee.Initialize(project=project_id)
        print("[SUCCESS] Earth Engine initialized successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to initialize Earth Engine with project '{project_id}': {e}")
        print("\nTroubleshooting tips:")
        print("  1. Verify you are authenticated: run 'earthengine authenticate'")
        print("  2. Ensure your Google Cloud Project is registered for Earth Engine access:")
        print("     https://developers.google.com/earth-engine/guides/access")
        print("  3. Pass your project ID via: python src/02_gee_download.py --project <your-project-id>")
        print("     or set the environment variable GEE_PROJECT_ID=<your-project-id>\n")
        raise


def mask_s2_sr_clouds(image):
    """
    Mask clouds, shadow, and cirrus in Sentinel-2 Surface Reflectance.
    Uses Scene Classification Layer (SCL) and QA60 band.
    """
    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    qa_mask = (
        qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    )

    scl = image.select("SCL")
    scl_mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    return image.updateMask(qa_mask).updateMask(scl_mask)


def compute_s2_ndvi(image):
    """Compute Normalized Difference Vegetation Index (B8 - B4) / (B8 + B4)."""
    return image.normalizedDifference(["B8", "B4"]).rename("ndvi")


def download_geotiff(
    image: ee.Image,
    output_path: Path,
    roi: ee.Geometry,
    scale: int = 30,
    crs: str = "EPSG:32643",
    overwrite: bool = False,
):
    """
    Download ee.Image as a 30m GeoTIFF reprojected to target CRS.
    If direct download exceeds Earth Engine's request payload limit (50 MB),
    automatically splits the bounding box into sub-tiles, downloads them,
    and merges them seamlessly using rasterio.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not overwrite and output_path.exists() and output_path.stat().st_size > 1024 * 1024:
        try:
            with rasterio.open(output_path) as src:
                if src.count >= 1 and src.crs and str(src.crs).upper() == crs.upper():
                    print(f"[INFO] Existing valid raster found at {output_path.name} ({output_path.stat().st_size / 1e6:.2f} MB). Skipping download.")
                    return
        except Exception:
            pass

    # Cast to float32 to minimize payload
    image = image.toFloat()

    # Attempt direct download
    try:
        print(f"[INFO] Attempting direct download for {output_path.name}...")
        url = image.getDownloadURL({
            "scale": scale,
            "crs": crs,
            "region": roi,
            "format": "GEO_TIFF",
        })
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(output_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 64):
                    f.write(chunk)
        print(f"[SUCCESS] Downloaded {output_path.name} directly ({output_path.stat().st_size / 1e6:.2f} MB).")
        return
    except Exception as e:
        print(f"[WARN] Direct download exceeded limit ({e}). Splitting into tiles...")

    # Tiled download fallback
    temp_dir = output_path.parent / f"_tmp_{output_path.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    bounds = roi.bounds().getInfo()["coordinates"][0]
    minx = min(c[0] for c in bounds)
    maxx = max(c[0] for c in bounds)
    miny = min(c[1] for c in bounds)
    maxy = max(c[1] for c in bounds)
    midy = (miny + maxy) / 2.0

    tiles = [
        ("south", ee.Geometry.BBox(minx, miny, maxx, midy)),
        ("north", ee.Geometry.BBox(minx, midy, maxx, maxy)),
    ]

    tile_files = []
    try:
        for tile_name, tile_geom in tiles:
            tile_path = temp_dir / f"tile_{tile_name}.tif"
            print(f"[INFO] Downloading tile '{tile_name}' for {output_path.name}...")
            url = image.getDownloadURL({
                "scale": scale,
                "crs": crs,
                "region": tile_geom,
                "format": "GEO_TIFF",
            })
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tile_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 64):
                        f.write(chunk)
            tile_files.append(tile_path)

        print(f"[INFO] Merging {len(tile_files)} tiles into {output_path.name}...")
        opened_tiles = [rasterio.open(f) for f in tile_files]
        mosaic, out_trans = merge(opened_tiles)
        out_meta = opened_tiles[0].meta.copy()
        for src in opened_tiles:
            src.close()

        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "compress": "lzw",
        })

        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)

        print(f"[SUCCESS] Successfully created and saved: {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)")

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def verify_raster(filepath: Path):
    """Verify that a raster file opens cleanly with rasterio and print basic metadata."""
    print(f"\n[VERIFY] Checking {filepath.name} with rasterio...")
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    with rasterio.open(filepath) as src:
        print(f"  - Driver:      {src.driver}")
        print(f"  - Dimensions:  {src.width} x {src.height} pixels")
        print(f"  - Count/Bands: {src.count}")
        print(f"  - CRS:         {src.crs}")
        print(f"  - Bounds:      {src.bounds}")
        print(f"  - Resolution:  {src.res}")
        print(f"  - Dtypes:      {src.dtypes}")
        print(f"  - NoData:      {src.nodata}")

        data = src.read(1)
        if src.nodata is not None:
            valid_mask = data != src.nodata
        else:
            valid_mask = ~((data == 0) | (data != data))

        valid_pixels = int(valid_mask.sum())
        total_pixels = int(data.size)
        print(f"  - Valid pixel count: {valid_pixels} / {total_pixels} ({valid_pixels / total_pixels * 100:.1f}%)")
        if valid_pixels > 0:
            print(f"  - Min / Max:   {data[valid_mask].min():.4f} / {data[valid_mask].max():.4f}")
    print(f"[SUCCESS] Verified {filepath.name} opened cleanly.\n")


def run_pipeline(project_id: str):
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    boundary_path = raw_dir / "study_area_wgs84.geojson"

    if not boundary_path.exists():
        raise FileNotFoundError(
            f"Study area boundary GeoJSON not found at {boundary_path}. "
            "Please run src/00_get_boundary.py first."
        )

    # 1. Initialize GEE
    initialize_earth_engine(project_id)

    # 2. Load ROI
    print(f"[INFO] Loading study area boundary from {boundary_path}...")
    with open(boundary_path, "r") as f:
        geojson_data = json.load(f)

    if geojson_data.get("type") == "FeatureCollection":
        features = geojson_data.get("features", [])
        if not features:
            raise ValueError("GeoJSON FeatureCollection contains no features.")
        roi = ee.Geometry(features[0]["geometry"])
    elif geojson_data.get("type") == "Feature":
        roi = ee.Geometry(geojson_data["geometry"])
    else:
        roi = ee.Geometry(geojson_data)

    target_crs = "EPSG:32643"
    target_scale = 30

    dem_path = raw_dir / "srtm_dem.tif"
    ndvi_path = raw_dir / "sentinel2_ndvi.tif"
    rain_path = raw_dir / "chirps_monsoon_rain.tif"

    # ---------------------------------------------------------
    # 1. SRTM DEM (USGS/SRTMGL1_003)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("1. PROCESSING SRTM DEM (USGS/SRTMGL1_003)")
    print("=" * 60)
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(roi)
    download_geotiff(srtm, dem_path, roi=roi, scale=target_scale, crs=target_crs)

    # ---------------------------------------------------------
    # 2. Sentinel-2 Pre-Monsoon Dry Season NDVI (COPERNICUS/S2_SR_HARMONIZED)
    # Jan 1 - May 31 dry season of latest complete year (2024)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("2. PROCESSING SENTINEL-2 PRE-MONSOON DRY SEASON NDVI")
    print("=" * 60)
    s2_start = "2024-01-01"
    s2_end = "2024-05-31"
    print(f"[INFO] Querying COPERNICUS/S2_SR_HARMONIZED from {s2_start} to {s2_end}...")

    s2_collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(s2_start, s2_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
        .map(mask_s2_sr_clouds)
        .map(compute_s2_ndvi)
    )

    median_ndvi = s2_collection.median().clip(roi)
    download_geotiff(median_ndvi, ndvi_path, roi=roi, scale=target_scale, crs=target_crs)

    # ---------------------------------------------------------
    # 3. CHIRPS Monsoon Rainfall (UCSB-CHG/CHIRPS/DAILY)
    # Cumulative June–September SW monsoon rainfall averaged over last 5 complete years
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("3. PROCESSING CHIRPS SW MONSOON CUMULATIVE RAINFALL")
    print("=" * 60)
    monsoon_years = [2020, 2021, 2022, 2023, 2024]
    print(f"[INFO] Computing cumulative June-Sept rainfall averaged across: {monsoon_years}...")

    yearly_monsoon_totals = []
    for yr in monsoon_years:
        season_total = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .filterBounds(roi)
            .filterDate(f"{yr}-06-01", f"{yr}-10-01")
            .select("precipitation")
            .sum()
            .rename(f"monsoon_{yr}")
        )
        yearly_monsoon_totals.append(season_total)

    avg_monsoon_rain = ee.ImageCollection(yearly_monsoon_totals).mean().clip(roi)
    download_geotiff(avg_monsoon_rain, rain_path, roi=roi, scale=target_scale, crs=target_crs)

    # ---------------------------------------------------------
    # 4. Verify all three GeoTIFFs open cleanly with rasterio
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("4. VERIFYING ALL GEOTIFFS WITH RASTERIO")
    print("=" * 60)
    for tif_path in [dem_path, ndvi_path, rain_path]:
        verify_raster(tif_path)

    print("[ALL DONE] All three 30 m GeoTIFFs successfully verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download GEE 30m GeoTIFFs for landslide susceptibility study.")
    parser.add_argument(
        "--project",
        type=str,
        default=DEFAULT_PROJECT_ID,
        help=f"Google Cloud Project ID (default: {DEFAULT_PROJECT_ID})",
    )
    args = parser.parse_args()
    run_pipeline(args.project)
