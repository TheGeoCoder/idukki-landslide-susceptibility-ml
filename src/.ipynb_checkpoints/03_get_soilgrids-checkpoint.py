"""
03_get_soilgrids.py
Fetches ISRIC SoilGrids 250m v2.0 layers (clay, sand, bdod bulk density at 0–30 cm depth)
for the bounding box of data/raw/study_area_wgs84.geojson using the SoilGrids WCS endpoint.

Saves raw GeoTIFFs to data/raw/soil/, computes the depth-weighted 0–30 cm average,
then clips and reprojects them to EPSG:32643 matching the exact grid (extent, resolution,
dimensions, transform) of data/raw/srtm_dem.tif.
"""

import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import requests


SOILGRIDS_WCS_BASE = "https://maps.isric.org/mapserv?map=/map/{prop}.map"

# Depth intervals and weights covering 0-30 cm:
# 0-5 cm: 5 cm (weight 5/30)
# 5-15 cm: 10 cm (weight 10/30)
# 15-30 cm: 15 cm (weight 15/30)
DEPTH_INTERVALS = [
    ("0-5cm", 5),
    ("5-15cm", 10),
    ("15-30cm", 15),
]
TOTAL_DEPTH_CM = sum(w for _, w in DEPTH_INTERVALS)  # 30 cm

PROPERTIES = {
    "clay": "clay",   # g/kg (divide by 10 for %)
    "sand": "sand",   # g/kg (divide by 10 for %)
    "bdod": "bdod",   # cg/cm3 (divide by 100 for g/cm3)
}


def download_soilgrids_coverage(
    prop: str,
    depth: str,
    bbox_wgs84: tuple,
    output_path: Path,
    timeout: int = 60,
    overwrite: bool = False,
) -> Path:
    """Download single coverage layer from ISRIC SoilGrids WCS 2.0.1 endpoint."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and output_path.exists() and output_path.stat().st_size > 1024:
        print(f"[INFO] Raw layer {output_path.name} already exists. Skipping download.")
        return output_path

    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    coverage_id = f"{prop}_{depth}_mean"
    wcs_url = SOILGRIDS_WCS_BASE.format(prop=prop)

    params = {
        "SERVICE": "WCS",
        "VERSION": "2.0.1",
        "REQUEST": "GetCoverage",
        "COVERAGEID": coverage_id,
        "FORMAT": "image/tiff",
        "SUBSET": [
            f"Long({min_lon:.6f},{max_lon:.6f})",
            f"Lat({min_lat:.6f},{max_lat:.6f})",
        ],
        "SUBSETTINGCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
    }

    # Construct request with multiple SUBSET query arguments
    query_parts = [
        f"SERVICE=WCS",
        f"VERSION=2.0.1",
        f"REQUEST=GetCoverage",
        f"COVERAGEID={coverage_id}",
        f"FORMAT=image/tiff",
        f"SUBSET=Long({min_lon:.6f},{max_lon:.6f})",
        f"SUBSET=Lat({min_lat:.6f},{max_lat:.6f})",
        f"SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326",
    ]
    full_url = f"{wcs_url}&" + "&".join(query_parts)

    print(f"[INFO] Fetching {coverage_id} from SoilGrids WCS...")
    headers = {"User-Agent": "Kerala-Landslide-Susceptibility-Model/1.0"}
    with requests.get(full_url, headers=headers, stream=True, timeout=timeout) as r:
        if r.status_code != 200:
            raise RuntimeError(
                f"Failed to fetch {coverage_id}: HTTP {r.status_code} - {r.text[:300]}"
            )
        with open(output_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                f.write(chunk)

    print(f"[SUCCESS] Downloaded raw GeoTIFF: {output_path.name} ({output_path.stat().st_size / 1024:.1f} KB)")
    return output_path


def compute_weighted_0_30cm(
    prop: str,
    raw_depth_files: list,
    output_path: Path,
) -> Path:
    """Compute depth-weighted 0-30 cm composite in WGS84 and save to GeoTIFF."""
    print(f"[INFO] Computing depth-weighted 0–30 cm average for '{prop}'...")
    arrays = []
    meta = None
    nodata_val = None

    for depth_name, weight in DEPTH_INTERVALS:
        filepath = [p for p in raw_depth_files if f"{depth_name}" in p.name][0]
        with rasterio.open(filepath) as src:
            if meta is None:
                meta = src.meta.copy()
                nodata_val = src.nodata
            data = src.read(1).astype(np.float32)
            if nodata_val is not None:
                data[data == nodata_val] = np.nan
            arrays.append((data, weight))

    # Calculate weighted mean: sum(val_i * weight_i) / sum(weight_i)
    weighted_sum = np.zeros_like(arrays[0][0])
    valid_weight = np.zeros_like(arrays[0][0])

    for arr, weight in arrays:
        mask = ~np.isnan(arr)
        weighted_sum[mask] += arr[mask] * weight
        valid_weight[mask] += weight

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(valid_weight > 0, weighted_sum / valid_weight, np.nan)

    out_meta = meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "nodata": -9999.0,
        "compress": "lzw",
    })

    res = np.where(np.isnan(res), -9999.0, res).astype(np.float32)

    with rasterio.open(output_path, "w", **out_meta) as dst:
        dst.write(res, 1)

    print(f"[SUCCESS] Saved 0–30 cm WGS84 composite: {output_path.name}")
    return output_path


def reproject_to_reference_grid(
    src_raster_path: Path,
    ref_dem_path: Path,
    dst_raster_path: Path,
    prop_name: str,
) -> Path:
    """
    Reproject src_raster to match the EXACT grid, transform, bounds, dimensions,
    and CRS of ref_dem_path using bilinear interpolation.
    """
    print(f"[INFO] Reprojecting '{prop_name}' to exact grid of {ref_dem_path.name}...")

    with rasterio.open(ref_dem_path) as ref:
        dst_meta = ref.meta.copy()
        dst_shape = (ref.height, ref.width)
        dst_transform = ref.transform
        dst_crs = ref.crs
        dem_data = ref.read(1)
        dem_nodata = ref.nodata

    with rasterio.open(src_raster_path) as src:
        src_data = src.read(1).astype(np.float32)
        src_crs = src.crs
        src_transform = src.transform
        src_nodata = src.nodata

    dst_array = np.full(dst_shape, -9999.0, dtype=np.float32)

    reproject(
        source=src_data,
        destination=dst_array,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
        src_nodata=src_nodata,
        dst_nodata=-9999.0,
    )

    # Align nodata mask with DEM nodata if applicable
    if dem_nodata is not None:
        dst_array[dem_data == dem_nodata] = -9999.0

    dst_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "nodata": -9999.0,
        "compress": "lzw",
    })

    with rasterio.open(dst_raster_path, "w", **dst_meta) as dst:
        dst.write(dst_array, 1)

    print(f"[SUCCESS] Saved reprojected raster to: {dst_raster_path.name}")
    return dst_raster_path


def verify_raster(filepath: Path, ref_dem_path: Path):
    """Verify that the generated soil raster matches ref_dem grid and opens cleanly."""
    print(f"\n[VERIFY] Checking {filepath.name} with rasterio...")
    with rasterio.open(filepath) as src, rasterio.open(ref_dem_path) as ref:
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

        data = src.read(1)
        valid = data[data != src.nodata]
        print(f"  - Valid pixel count: {len(valid)} / {data.size} ({len(valid) / data.size * 100:.1f}%)")
        if len(valid) > 0:
            print(f"  - Min / Max / Mean:  {valid.min():.2f} / {valid.max():.2f} / {valid.mean():.2f}")
    print(f"[SUCCESS] Grid match and validity verified for {filepath.name}.\n")


def run_soilgrids_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    soil_dir = raw_dir / "soil"
    soil_dir.mkdir(parents=True, exist_ok=True)

    boundary_path = raw_dir / "study_area_wgs84.geojson"
    dem_path = raw_dir / "srtm_dem.tif"

    if not boundary_path.exists():
        raise FileNotFoundError(f"Study area boundary not found: {boundary_path}")
    if not dem_path.exists():
        raise FileNotFoundError(f"Reference DEM not found: {dem_path}")

    # 1. Read boundary bounding box in WGS84
    with open(boundary_path, "r") as f:
        geojson_data = json.load(f)

    # Buffer the bounding box slightly (0.02 degrees ~ 2 km) to ensure clean interpolation at edges
    features = geojson_data.get("features", [])
    geom = features[0]["geometry"] if features else geojson_data
    coords = np.array(geom["coordinates"][0])
    min_lon = coords[:, 0].min() - 0.02
    max_lon = coords[:, 0].max() + 0.02
    min_lat = coords[:, 1].min() - 0.02
    max_lat = coords[:, 1].max() + 0.02
    bbox = (min_lon, min_lat, max_lon, max_lat)

    print("=" * 60)
    print("ISRIC SOILGRIDS 250M V2.0 EXTRACTION PIPELINE")
    print(f"Study Area WGS84 BBox: Lon [{min_lon:.4f}, {max_lon:.4f}], Lat [{min_lat:.4f}, {max_lat:.4f}]")
    print("=" * 60)

    final_utm_rasters = {}

    for prop_key, prop_name in PROPERTIES.items():
        print(f"\n--- Processing Soil Property: {prop_name.upper()} ---")
        raw_depth_paths = []

        # Download raw depth intervals
        for depth_name, _ in DEPTH_INTERVALS:
            out_raw_file = soil_dir / f"{prop_name}_{depth_name}_raw.tif"
            download_soilgrids_coverage(
                prop=prop_name,
                depth=depth_name,
                bbox_wgs84=bbox,
                output_path=out_raw_file,
            )
            raw_depth_paths.append(out_raw_file)

        # Compute depth-weighted 0-30 cm composite in WGS84
        composite_wgs84_path = soil_dir / f"{prop_name}_0-30cm_wgs84.tif"
        compute_weighted_0_30cm(
            prop=prop_name,
            raw_depth_files=raw_depth_paths,
            output_path=composite_wgs84_path,
        )

        # Reproject to EPSG:32643 matching srtm_dem.tif exact grid
        utm43n_path = soil_dir / f"{prop_name}_0-30cm_utm43n.tif"
        reproject_to_reference_grid(
            src_raster_path=composite_wgs84_path,
            ref_dem_path=dem_path,
            dst_raster_path=utm43n_path,
            prop_name=prop_name,
        )
        final_utm_rasters[prop_name] = utm43n_path

    # Verify all reprojected rasters against srtm_dem.tif
    print("\n" + "=" * 60)
    print("VERIFYING REPROJECTED SOIL LAYERS AGAINST DEM GRID")
    print("=" * 60)
    for prop_name, raster_path in final_utm_rasters.items():
        verify_raster(raster_path, dem_path)

    print("[ALL DONE] SoilGrids extraction, compositing, and reprojection complete.")


if __name__ == "__main__":
    run_soilgrids_pipeline()
