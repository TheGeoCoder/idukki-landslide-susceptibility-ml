"""
05_get_imd_rain.py
Downloads IMD 0.25° daily gridded rainfall data for the last 5 years (2020-2024) using imdlib,
computes the mean June-September (JJAS) cumulative monsoon rainfall over the study area bounding box,
interpolates it to 30 m (EPSG:32643) matching data/raw/srtm_dem.tif using bilinear resampling,
and saves the output to data/processed/imd_monsoon_rain.tif.

Validates the final GeoTIFF with rasterio.
"""

import json
from pathlib import Path
import imdlib
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject


def process_imd_rainfall(start_year: int = 2020, end_year: int = 2024):
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    imd_dir = raw_dir / "imd"
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    imd_dir.mkdir(parents=True, exist_ok=True)

    boundary_path = raw_dir / "study_area_wgs84.geojson"
    dem_path = raw_dir / "srtm_dem.tif"
    output_tif_path = processed_dir / "imd_monsoon_rain.tif"

    if not boundary_path.exists():
        raise FileNotFoundError(f"Study area boundary not found: {boundary_path}")
    if not dem_path.exists():
        raise FileNotFoundError(f"Reference DEM not found: {dem_path}")

    # 1. Download or load IMD daily rainfall data for the 5-year period
    print("=" * 60)
    print(f"1. ACQUIRING IMD 0.25° DAILY GRIDDED RAINFALL ({start_year} - {end_year})")
    print("=" * 60)
    
    print(f"[INFO] Fetching IMD rainfall data via imdlib into {imd_dir}...")
    try:
        data = imdlib.get_data(
            var_type="rain",
            start_yr=start_year,
            end_yr=end_year,
            fn_format="yearwise",
            file_dir=str(imd_dir),
        )
    except Exception as e:
        print(f"[WARN] get_data encountered '{e}', loading existing files via open_data...")
        data = imdlib.open_data(
            var_type="rain",
            start_yr=start_year,
            end_yr=end_year,
            fn_format="yearwise",
            file_dir=str(imd_dir),
        )

    print("[SUCCESS] IMD rainfall data loaded.")
    ds = data.get_xarray()
    print(f"[INFO] Dataset dimensions: {dict(ds.dims)}")

    # 2. Filter June–September (JJAS) and compute 5-year mean cumulative monsoon rainfall
    print("\n" + "=" * 60)
    print("2. COMPUTING MEAN JUNE–SEPTEMBER CUMULATIVE MONSOON RAINFALL")
    print("=" * 60)
    
    # Filter months 6 (June), 7 (July), 8 (August), 9 (September)
    monsoon_ds = ds.sel(time=ds.time.dt.month.isin([6, 7, 8, 9]))
    print(f"[INFO] Filtered {len(monsoon_ds.time)} monsoon days across {start_year}-{end_year}.")

    # Sum rainfall per year to obtain yearly cumulative monsoon rainfall
    yearly_monsoon = monsoon_ds["rain"].groupby("time.year").sum(dim="time")
    
    # Average across the 5 years
    mean_monsoon_rain = yearly_monsoon.mean(dim="year")
    print(f"[INFO] Computed 5-year mean cumulative monsoon rainfall field.")

    # 3. Spatial subsetting to study area bounding box with margin
    with open(boundary_path, "r") as f:
        geojson_data = json.load(f)
    features = geojson_data.get("features", [])
    geom = features[0]["geometry"] if features else geojson_data
    coords = np.array(geom["coordinates"][0])
    
    # Add 0.5 degree buffer around Idukki bounding box for clean boundary interpolation
    pad = 0.5
    min_lon = coords[:, 0].min() - pad
    max_lon = coords[:, 0].max() + pad
    min_lat = coords[:, 1].min() - pad
    max_lat = coords[:, 1].max() + pad

    print(f"[INFO] Subsetting to region: Lon [{min_lon:.2f}, {max_lon:.2f}], Lat [{min_lat:.2f}, {max_lat:.2f}]...")
    # Slicing ascending lat and lon, then sort lat descending (North-up raster order)
    sub = mean_monsoon_rain.sel(
        lat=slice(min_lat, max_lat),
        lon=slice(min_lon, max_lon)
    ).sortby("lat", ascending=False)

    lats = sub.lat.values
    lons = sub.lon.values
    d_lat = 0.25
    d_lon = 0.25

    # Compute bounding coordinates of cell outer edges
    west = lons.min() - (d_lon / 2.0)
    east = lons.max() + (d_lon / 2.0)
    south = lats.min() - (d_lat / 2.0)
    north = lats.max() + (d_lat / 2.0)

    src_transform = from_bounds(west, south, east, north, width=len(lons), height=len(lats))
    src_data = sub.values.astype(np.float32)

    print(f"[INFO] Source IMD Grid: {len(lons)} x {len(lats)} pixels (0.25° resolution, EPSG:4326)")
    print(f"  - Regional Min:  {np.nanmin(src_data):.2f} mm")
    print(f"  - Regional Max:  {np.nanmax(src_data):.2f} mm")
    print(f"  - Regional Mean: {np.nanmean(src_data):.2f} mm")

    # 4. Bilinear reprojection onto 30 m grid matching srtm_dem.tif
    print("\n" + "=" * 60)
    print("3. INTERPOLATING TO 30 M (EPSG:32643) MATCHING SRTM DEM GRID")
    print("=" * 60)
    print(f"[INFO] Reading target raster specifications from {dem_path.name}...")

    with rasterio.open(dem_path) as dem_src:
        dem_meta = dem_src.meta.copy()
        dem_shape = (dem_src.height, dem_src.width)
        dem_transform = dem_src.transform
        dem_crs = dem_src.crs
        dem_data = dem_src.read(1)
        dem_nodata = dem_src.nodata

    dst_array = np.full(dem_shape, -9999.0, dtype=np.float32)

    print("[INFO] Executing bilinear resampling from 0.25° EPSG:4326 to 30 m EPSG:32643...")
    reproject(
        source=src_data,
        destination=dst_array,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dem_transform,
        dst_crs=dem_crs,
        resampling=Resampling.bilinear,
        dst_nodata=-9999.0,
    )

    # Mask nodata if DEM has nodata values
    if dem_nodata is not None:
        dst_array[dem_data == dem_nodata] = -9999.0

    # 5. Write to output GeoTIFF
    out_meta = dem_meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "nodata": -9999.0,
        "compress": "lzw",
    })

    print(f"[INFO] Saving interpolated monsoon rainfall raster to {output_tif_path}...")
    with rasterio.open(output_tif_path, "w", **out_meta) as dst:
        dst.write(dst_array, 1)

    print(f"[SUCCESS] Saved GeoTIFF: {output_tif_path} ({output_tif_path.stat().st_size / 1e6:.2f} MB)")

    # 6. Verification with rasterio
    verify_imd_raster(output_tif_path, dem_path)


def verify_imd_raster(tif_path: Path, ref_dem_path: Path):
    """Verify that the generated IMD rainfall raster matches DEM grid and opens cleanly."""
    print("\n" + "=" * 60)
    print(f"VERIFYING {tif_path.name} WITH RASTERIO")
    print("=" * 60)

    with rasterio.open(tif_path) as src, rasterio.open(ref_dem_path) as ref:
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
        print(f"  - Min monsoon rainfall:  {valid.min():.2f} mm")
        print(f"  - Max monsoon rainfall:  {valid.max():.2f} mm")
        print(f"  - Mean monsoon rainfall: {valid.mean():.2f} mm")

    print(f"[SUCCESS] All grid checks passed cleanly for {tif_path.name}.\n")


if __name__ == "__main__":
    process_imd_rainfall(start_year=2020, end_year=2024)
