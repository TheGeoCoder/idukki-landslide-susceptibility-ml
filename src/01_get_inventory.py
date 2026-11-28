"""
01_get_inventory.py
Downloads the open-access GSI pan-India landslide inventory from Bharatlas,
saves the raw dataset to data/raw/, clips it strictly to the Idukki study area
boundary (study_area_wgs84.geojson), drops duplicate geometries and null coordinates,
reprojects to UTM Zone 43N (EPSG:32643), adds a 'label=1' column, and exports to
data/inventory/landslides_utm43n.gpkg.
"""

from pathlib import Path
import re
import requests
import geopandas as gpd

# Bharatlas metadata page and direct storage endpoints
BHARATLAS_VIEW_URL = "https://bharatlas.com/view/gsi_landslide_inventory"
FALLBACK_PARQUET_URL = (
    "https://pub-0429b8e3b5a946e69ea007df844a6f1c.r2.dev/environment/"
    "gsi-landslide-inventory/GSI_Landslide_Inventory.parquet"
)


def get_download_url():
    """Attempt to extract the direct parquet/geojson URL dynamically from Bharatlas view page; fallback if needed."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = requests.get(BHARATLAS_VIEW_URL, headers=headers, timeout=15)
        if resp.status_code == 200:
            match = re.search(
                r'https?://[^\s"\'<>]+\.parquet',
                resp.text,
                re.IGNORECASE,
            )
            if match:
                url = match.group(0)
                print(f"[INFO] Discovered Parquet URL from Bharatlas: {url}")
                return url
    except Exception as e:
        print(f"[WARN] Dynamic URL lookup encountered an error ({e}). Using direct endpoint.")

    print(f"[INFO] Using direct storage URL: {FALLBACK_PARQUET_URL}")
    return FALLBACK_PARQUET_URL


def download_file(url: str, dest_path: Path):
    """Download file with streaming to avoid excessive memory usage."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[INFO] Raw file already exists at {dest_path} ({dest_path.stat().st_size / (1024*1024):.2f} MB). Skipping download.")
        return

    print(f"[INFO] Downloading raw landslide inventory from: {url}")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total_size = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
    print(f"[SUCCESS] Download completed: {dest_path} ({downloaded / (1024*1024):.2f} MB)")


def process_landslide_inventory():
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    inventory_dir = project_root / "data" / "inventory"
    raw_dir.mkdir(parents=True, exist_ok=True)
    inventory_dir.mkdir(parents=True, exist_ok=True)

    raw_parquet_path = raw_dir / "GSI_Landslide_Inventory.parquet"
    study_area_path = raw_dir / "study_area_wgs84.geojson"
    output_gpkg_path = inventory_dir / "landslides_utm43n.gpkg"

    if not study_area_path.exists():
        raise FileNotFoundError(
            f"Study area boundary not found at {study_area_path}. "
            "Please run src/00_get_boundary.py first."
        )

    # 1. Download raw inventory
    download_url = get_download_url()
    download_file(download_url, raw_parquet_path)

    # 2. Read raw inventory & study area
    print(f"[INFO] Loading raw landslide inventory from {raw_parquet_path}...")
    gdf_raw = gpd.read_parquet(raw_parquet_path)
    total_raw = len(gdf_raw)
    print(f"[INFO] Total pan-India landslide points loaded: {total_raw}")
    print(f"[INFO] Raw CRS: {gdf_raw.crs}")

    print(f"[INFO] Loading study area boundary from {study_area_path}...")
    study_area = gpd.read_file(study_area_path)

    # Ensure CRS alignment for spatial clipping
    if gdf_raw.crs != study_area.crs:
        print(f"[INFO] Harmonizing CRS: {gdf_raw.crs} -> {study_area.crs}")
        gdf_raw = gdf_raw.to_crs(study_area.crs)

    # 3. Clip strictly to study area boundary
    print("[INFO] Clipping landslide points strictly to study area boundary...")
    gdf_clipped = gpd.clip(gdf_raw, study_area)
    clipped_count = len(gdf_clipped)
    print(f"[INFO] Points within study area before deduplication: {clipped_count}")

    # 4. Drop null coordinates and empty geometries
    valid_mask = (
        gdf_clipped.geometry.notnull()
        & (~gdf_clipped.geometry.is_empty)
        & gdf_clipped.geometry.is_valid
    )
    gdf_cleaned = gdf_clipped.loc[valid_mask].copy()

    # Drop duplicate geometries
    initial_valid = len(gdf_cleaned)
    gdf_cleaned = gdf_cleaned.loc[~gdf_cleaned.geometry.duplicated()].copy()
    duplicates_removed = initial_valid - len(gdf_cleaned)
    if duplicates_removed > 0:
        print(f"[INFO] Removed {duplicates_removed} duplicate geometries.")

    # 5. Reproject to EPSG:32643 (UTM Zone 43N)
    target_crs = "EPSG:32643"
    print(f"[INFO] Reprojecting clipped points to {target_crs}...")
    gdf_utm = gdf_cleaned.to_crs(target_crs)

    # 6. Add label=1 column
    gdf_utm["label"] = 1

    # 7. Save to GPKG
    print(f"[INFO] Saving clipped UTM43N points to {output_gpkg_path}...")
    gdf_utm.to_file(output_gpkg_path, driver="GPKG", layer="landslides")
    print(f"[SUCCESS] Saved output dataset to {output_gpkg_path}")

    # 8. Report final metrics
    final_count = len(gdf_utm)
    minx, miny, maxx, maxy = gdf_utm.total_bounds
    print("\n" + "=" * 60)
    print(f"LANDSLIDE INVENTORY SUMMARY FOR IDUKKI STUDY AREA:")
    print(f"  - Pan-India Total Points:         {total_raw}")
    print(f"  - Points within Idukki boundary:  {clipped_count}")
    print(f"  - Duplicate geometries removed:   {duplicates_removed}")
    print(f"  - Final clean landslide points:   {final_count}")
    print(f"  - CRS:                            {gdf_utm.crs}")
    print(f"  - UTM Bounding Box (m):           [{minx:.2f}, {miny:.2f}, {maxx:.2f}, {maxy:.2f}]")
    print(f"  - Label value(s):                 {gdf_utm['label'].unique().tolist()}")
    print("=" * 60 + "\n")

    return final_count


if __name__ == "__main__":
    process_landslide_inventory()
