"""
07_sample_and_extract.py
========================
Sample landslide (label=1) and background (label=0) points, extract feature-raster
values, apply transformations, assign spatial block IDs, and save a clean Parquet
training table.

Steps
-----
1. Load landslide inventory → keep only points strictly inside Idukki boundary.
2. Generate equal-count background points inside Idukki, excluding:
   - 200 m buffer around known landslides
   - Water / flat pixels (NDVI < 0 OR slope == 0 at that location)
3. Assign a 5 km × 5 km spatial block_id for spatial cross-validation.
4. Extract values from every raster in data/processed/features/ except chirps_rain.tif.
5. Apply transformations:
   - plan_curv → clip to 1st–99th percentile (thresholds → preprocess_params.json)
   - flow_acc  → np.log1p
   - aspect    → split into aspect_north = cos(rad), aspect_east = sin(rad);
                  set both to 0 where aspect == -1 (flat pixels)
6. Save to data/processed/training_table.parquet.
7. Print class counts, block counts, and feature distribution summary.
"""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from shapely.geometry import Point, box
from shapely.ops import unary_union

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).resolve().parent.parent
INV    = ROOT / "data" / "inventory" / "landslides_utm43n.gpkg"
STUDY  = ROOT / "data" / "raw"      / "study_area_utm43n.gpkg"
FEAT   = ROOT / "data" / "processed" / "features"
OUT_P  = ROOT / "data" / "processed" / "training_table.parquet"
PARAMS = ROOT / "outputs" / "models" / "preprocess_params.json"
PARAMS.parent.mkdir(parents=True, exist_ok=True)

NODATA       = -9999.0
BUFFER_M     = 200          # exclusion buffer around landslides (m)
BLOCK_SIZE_M = 5_000        # spatial CV block size (m)
SEED         = 42

# Rasters to skip
SKIP_RASTERS = {"chirps_rain.tif", "dem_wbt_input.tif"}

# ══════════════════════════════════════════════════════════════════════════════
# 1  — Load boundary and landslide points
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    print("[1/7] Loading boundary and landslide inventory …")
    boundary = gpd.read_file(STUDY)
    if boundary.crs.to_epsg() != 32643:
        boundary = boundary.to_crs(epsg=32643)
    aoi_poly = boundary.geometry.unary_union

    ls = gpd.read_file(INV)
    if ls.crs.to_epsg() != 32643:
        ls = ls.to_crs(epsg=32643)

    # Strictly inside (not just touching) the boundary
    ls_inside = ls[ls.geometry.within(aoi_poly)].copy()
    ls_inside = ls_inside.reset_index(drop=True)
    print(f"   Landslide points inside Idukki: {len(ls_inside):,} "
          f"(dropped {len(ls) - len(ls_inside):,} outside)")
    return aoi_poly, ls_inside


# ══════════════════════════════════════════════════════════════════════════════
# 2  — Helper: sample random valid background points
# ══════════════════════════════════════════════════════════════════════════════

def sample_background(n_target: int, aoi_poly, ls_gdf: gpd.GeoDataFrame,
                      ndvi_path: Path, slope_path: Path) -> gpd.GeoDataFrame:
    """
    Draw random points inside aoi_poly, reject those inside the landslide
    buffer and those on water/flat pixels (NDVI<0 or slope==0).
    """
    print(f"[2/7] Generating {n_target:,} background points …")

    # Build exclusion buffer around landslides
    excl_union = ls_gdf.geometry.buffer(BUFFER_M).unary_union

    # Read NDVI and slope arrays for masking
    with rasterio.open(ndvi_path) as src_n:
        ndvi_arr = src_n.read(1).astype("float32")
        ndvi_nd  = src_n.nodata
        ndvi_tf  = src_n.transform
        ndvi_crs = src_n.crs
    with rasterio.open(slope_path) as src_s:
        slope_arr = src_s.read(1).astype("float32")
        slope_nd  = src_s.nodata

    if ndvi_nd is not None:
        ndvi_arr[ndvi_arr == ndvi_nd] = np.nan
    if slope_nd is not None:
        slope_arr[slope_arr == slope_nd] = np.nan

    # Bounding box for quick sampling
    minx, miny, maxx, maxy = aoi_poly.bounds
    rng = np.random.default_rng(SEED)

    collected = []
    max_iters = 60
    batch = max(n_target * 5, 20_000)

    t0 = time.time()
    itr = 0
    while len(collected) < n_target and itr < max_iters:
        itr += 1
        xs = rng.uniform(minx, maxx, batch)
        ys = rng.uniform(miny, maxy, batch)
        pts = gpd.GeoDataFrame(
            geometry=[Point(x, y) for x, y in zip(xs, ys)],
            crs=ndvi_crs,
        )

        # 1. Inside AOI
        inside_mask = pts.geometry.within(aoi_poly)
        pts = pts[inside_mask].copy()

        # 2. Outside exclusion buffer
        in_excl = pts.geometry.within(excl_union)
        pts = pts[~in_excl].copy()

        if len(pts) == 0:
            continue

        # 3. Raster pixel mask (NDVI and slope)
        pxs, pys = pts.geometry.x.values, pts.geometry.y.values
        rows, cols = rowcol(ndvi_tf, pxs, pys)
        rows = np.array(rows); cols = np.array(cols)
        H, W = ndvi_arr.shape
        in_bounds = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        pts = pts[in_bounds].copy()
        rows = rows[in_bounds]; cols = cols[in_bounds]

        ndvi_vals  = ndvi_arr [rows, cols]
        slope_vals = slope_arr[rows, cols]

        water_flat = (ndvi_vals < 0) | (slope_vals == 0) | \
                     np.isnan(ndvi_vals) | np.isnan(slope_vals)
        pts = pts[~water_flat].copy()

        collected.append(pts)
        n_so_far = sum(len(c) for c in collected)
        print(f"   iter {itr:2d}: +{len(pts):,} pts  total {n_so_far:,}/{n_target:,}  "
              f"({time.time()-t0:.1f}s)")
        if n_so_far >= n_target:
            break

    if not collected:
        raise RuntimeError("Could not collect any background points!")

    all_bg = pd.concat([c.reset_index(drop=True) for c in collected],
                       ignore_index=True)
    all_bg = all_bg.iloc[:n_target].copy()
    all_bg["label"] = 0
    print(f"   ✓ Background points collected: {len(all_bg):,}")
    return all_bg


# ══════════════════════════════════════════════════════════════════════════════
# 3  — Assign 5 km spatial block IDs
# ══════════════════════════════════════════════════════════════════════════════

def assign_block_ids(gdf: gpd.GeoDataFrame, block_size: float = BLOCK_SIZE_M) -> gpd.GeoDataFrame:
    """
    Overlay a regular grid and assign integer block_id to each point.
    """
    print("[4/7] Assigning spatial block IDs (5 km grid) …")
    minx, miny, maxx, maxy = gdf.total_bounds
    # snap to grid origin
    ox = np.floor(minx / block_size) * block_size
    oy = np.floor(miny / block_size) * block_size

    col_idx = ((gdf.geometry.x.values - ox) // block_size).astype(int)
    row_idx = ((gdf.geometry.y.values - oy) // block_size).astype(int)

    n_cols = int(np.ceil((maxx - ox) / block_size))
    gdf = gdf.copy()
    gdf["block_id"] = row_idx * n_cols + col_idx
    # Re-index to 0-based consecutive integers
    uniq = {v: i for i, v in enumerate(sorted(gdf["block_id"].unique()))}
    gdf["block_id"] = gdf["block_id"].map(uniq)
    print(f"   ✓ {gdf['block_id'].nunique()} spatial blocks assigned")
    return gdf


# ══════════════════════════════════════════════════════════════════════════════
# 4  — Extract raster values for all points
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Sample pixel values from every eligible raster in FEAT/ for each point.
    Returns a DataFrame indexed like gdf, with one column per raster.
    """
    tifs = sorted(f for f in FEAT.glob("*.tif") if f.name not in SKIP_RASTERS)
    print(f"[5/7] Extracting values from {len(tifs)} rasters …")

    xs = gdf.geometry.x.values
    ys = gdf.geometry.y.values
    result = {}

    for tif in tifs:
        col_name = tif.stem          # filename without extension
        with rasterio.open(tif) as src:
            tf = src.transform
            arr = src.read(1).astype("float32")
            nd  = src.nodata
            if nd is not None:
                arr[arr == nd] = np.nan
            H, W = arr.shape
            rows, cols = rowcol(tf, xs, ys)
            rows = np.array(rows); cols = np.array(cols)
            vals = np.full(len(xs), np.nan, dtype="float32")
            in_b = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            vals[in_b] = arr[rows[in_b], cols[in_b]]
        result[col_name] = vals
        print(f"   {col_name:<25}  valid={np.isfinite(vals).sum():,}")

    return pd.DataFrame(result, index=gdf.index)


# ══════════════════════════════════════════════════════════════════════════════
# 5  — Transformations
# ══════════════════════════════════════════════════════════════════════════════

def apply_transforms(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("[6/7] Applying feature transformations …")
    params = {}

    # --- plan_curv: clip to 1st–99th percentile ---
    pc = df["plan_curv"].dropna()
    p01 = float(np.nanpercentile(pc, 1))
    p99 = float(np.nanpercentile(pc, 99))
    params["plan_curv_clip_min"] = p01
    params["plan_curv_clip_max"] = p99
    df["plan_curv"] = df["plan_curv"].clip(lower=p01, upper=p99)
    print(f"   plan_curv clipped to [{p01:.4f}, {p99:.4f}]")

    # --- flow_acc: log1p ---
    df["flow_acc"] = np.log1p(df["flow_acc"].clip(lower=0))
    print(f"   flow_acc → log1p  range [{df['flow_acc'].min():.3f}, {df['flow_acc'].max():.3f}]")

    # --- aspect → aspect_north (cos) + aspect_east (sin) ---
    if "aspect" in df.columns:
        asp = df["aspect"].copy()
        flat = (asp == -1) | asp.isna()
        asp_rad = np.deg2rad(asp.where(~flat, 0.0))
        df["aspect_north"] = np.where(flat, 0.0, np.cos(asp_rad))
        df["aspect_east"]  = np.where(flat, 0.0, np.sin(asp_rad))
        df.drop(columns=["aspect"], inplace=True)
        print(f"   aspect split into aspect_north / aspect_east "
              f"({flat.sum():,} flat pixels zeroed)")
    else:
        print("   [WARN] aspect column not found — skipping aspect split")

    return df, params


# ══════════════════════════════════════════════════════════════════════════════
# 6  — Print summary
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("CLASS COUNTS")
    print(df["label"].value_counts().rename({0: "background (0)", 1: "landslide (1)"}).to_string())

    print("\nSPATIAL BLOCK COUNTS")
    print(f"  Total blocks : {df['block_id'].nunique()}")
    bk = df.groupby("block_id")["label"].agg(total="count",
                                              landslides=lambda x: (x == 1).sum())
    print(bk.describe().to_string())

    feat_cols = [c for c in df.columns if c not in ("label", "block_id", "x", "y")]
    print("\nFEATURE DISTRIBUTION SUMMARY")
    print("-" * 80)
    fmt = f"{'Feature':<25} {'Mean':>10} {'Std':>10} {'Min':>10} {'P50':>10} {'Max':>10} {'NaN%':>7}"
    print(fmt)
    print("-" * 80)
    for col in feat_cols:
        s = df[col]
        nan_pct = 100.0 * s.isna().sum() / len(s)
        print(f"{col:<25} {s.mean():>10.3f} {s.std():>10.3f} "
              f"{s.min():>10.3f} {s.median():>10.3f} {s.max():>10.3f} {nan_pct:>6.2f}%")
    print("=" * 80)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  07_sample_and_extract.py")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    aoi_poly, ls_gdf = load_data()
    ls_gdf["label"] = 1
    n_ls = len(ls_gdf)

    # ── 2. Background points ──────────────────────────────────────────────────
    ndvi_path  = FEAT / "ndvi.tif"
    slope_path = FEAT / "slope.tif"
    bg_gdf = sample_background(n_ls, aoi_poly, ls_gdf, ndvi_path, slope_path)

    # ── 3. Merge landslide + background ──────────────────────────────────────
    print("[3/7] Merging positive and background samples …")
    ls_gdf = ls_gdf[["geometry", "label"]].copy()
    all_pts = pd.concat([
        ls_gdf.reset_index(drop=True),
        bg_gdf[["geometry", "label"]].reset_index(drop=True),
    ], ignore_index=True)
    all_gdf = gpd.GeoDataFrame(all_pts, crs="EPSG:32643")
    all_gdf["x"] = all_gdf.geometry.x
    all_gdf["y"] = all_gdf.geometry.y
    print(f"   Total samples: {len(all_gdf):,}  (ls={n_ls:,}  bg={len(bg_gdf):,})")

    # ── 4. Spatial block IDs ──────────────────────────────────────────────────
    all_gdf = assign_block_ids(all_gdf)

    # ── 5. Extract raster values ──────────────────────────────────────────────
    feat_df = extract_features(all_gdf)

    # ── 6. Build full DataFrame ───────────────────────────────────────────────
    meta = all_gdf[["x", "y", "label", "block_id"]].reset_index(drop=True)
    full_df = pd.concat([meta, feat_df.reset_index(drop=True)], axis=1)

    # ── 7. Transformations ────────────────────────────────────────────────────
    full_df, params = apply_transforms(full_df)

    # Save preprocessing params
    with open(PARAMS, "w") as fh:
        json.dump(params, fh, indent=2)
    print(f"   Preprocessing params → {PARAMS}")

    # ── 8. Drop rows with any NaN in feature columns ──────────────────────────
    feat_cols = [c for c in full_df.columns if c not in ("label", "block_id", "x", "y")]
    before = len(full_df)
    full_df = full_df.dropna(subset=feat_cols).reset_index(drop=True)
    print(f"   Dropped {before - len(full_df):,} rows with NaN features "
          f"({len(full_df):,} clean rows remain)")

    # ── 9. Save ───────────────────────────────────────────────────────────────
    full_df.to_parquet(OUT_P, index=False)
    size_mb = OUT_P.stat().st_size / 1e6
    print(f"\n✓ Saved training table → {OUT_P}  ({size_mb:.1f} MB)")
    print(f"  Shape: {full_df.shape[0]:,} rows × {full_df.shape[1]} columns")
    print(f"  Columns: {list(full_df.columns)}")

    # ── 10. Summary ───────────────────────────────────────────────────────────
    print_summary(full_df)


if __name__ == "__main__":
    main()
