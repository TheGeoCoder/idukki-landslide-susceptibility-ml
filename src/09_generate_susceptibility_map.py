"""
09_generate_susceptibility_map.py
===================================
Generate final landslide susceptibility map deliverables.

- Memory-safe raster inference using trained RandomForest model
- Strict boundary masking to Idukki study area
- 5-class susceptibility zonation using Natural Breaks (Jenks)
- Spatial validation with landslide overlay
- Research summary report
- CLAUDE.md documentation
"""

from pathlib import Path
import json
import numpy as np
import rasterio
import geopandas as gpd
import mapclassify
import joblib
from rasterio.features import rasterize
import tqdm

# -- Project paths --------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_OUT = ROOT / "outputs" / "models" / "best_landslide_model.joblib"
PARAMS = ROOT / "outputs" / "models" / "preprocess_params.json"
FEAT = ROOT / "data" / "processed" / "features"
STUDY_GPKG = ROOT / "data" / "raw" / "study_area_utm43n.gpkg"
INV_GPKG = ROOT / "data" / "inventory" / "landslides_utm43n.gpkg"
OUT_DIR = ROOT / "outputs" / "maps"
SUMMARY = ROOT / "outputs" / "research_summary.md"

# -- Load model and preprocessing params ----------------------------------------
MODEL = joblib.load(MODEL_OUT)

with open(PARAMS) as fh:
    PARAMS_FH = json.load(fh)

KEPT_FEATURES = PARAMS_FH["kept_features_after_vif"]
PLAN_CURV_CLIP_MIN = PARAMS_FH["plan_curv_clip_min"]
PLAN_CURV_CLIP_MAX = PARAMS_FH["plan_curv_clip_max"]
VIF_TABLE = PARAMS_FH["vif_table"]
BEST_MODEL_NAME = PARAMS_FH["best_model"]
CV_BENCHMARK = PARAMS_FH["cv_benchmark"]
SHAP_TOP3 = PARAMS_FH["shap_top3_features"]
SHAP_MEAN_ABS = PARAMS_FH["shap_mean_abs"]

NODATA = -9999.0
WIDTH = 2878   # EPSG:32643 30m grid width
HEIGHT = 4003  # EPSG:32643 30m grid height

print(f"Loading model: {MODEL_OUT}")
print(f"Kept features after VIF: {KEPT_FEATURES}")
print(f"Plan curvature clip: [{PLAN_CURV_CLIP_MIN:.4f}, {PLAN_CURV_CLIP_MAX:.4f}]")
print(f"Best model: {BEST_MODEL_NAME}")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# -- CRS and transform from reference DEM ---------------------------------------
with rasterio.open(FEAT / "dem_filled.tif") as src:
    CRS = src.crs
    TRANSFORM = src.transform
    RES = src.res

print(f"CRS: {CRS}")
print(f"Transform: {TRANSFORM}")
print(f"Resolution: {RES}")

# -- Read study area polygon for boundary masking -------------------------------
study_gdf = gpd.read_file(STUDY_GPKG)
study_gdf = study_gdf.to_crs(CRS)
study_union = study_gdf.geometry.union_all()

# -- Read landslide inventory for validation ------------------------------------
landslide_gdf = gpd.read_file(INV_GPKG)
landslide_gdf = landslide_gdf.to_crs(CRS)

# -- Read full feature arrays, applying nodata->NaN ------------------------------
print("Reading feature rasters into memory ...")
feat_full = {}
# Features that exist as .tif files (aspect_north/aspect_east are derived from aspect.tif)
FEAT_FILES = {
    "bdod": "bdod.tif",
    "clay": "clay.tif",
    "dem_filled": "dem_filled.tif",
    "dist_roads": "dist_roads.tif",
    "flow_acc": "flow_acc.tif",
    "imd_rain": "imd_rain.tif",
    "ndvi": "ndvi.tif",
    "plan_curv": "plan_curv.tif",
    "sand": "sand.tif",
    "slope": "slope.tif",
    "twi": "twi.tif",
    "aspect": "aspect.tif",  # source for aspect_north/aspect_east
}

for fname, tif_name in FEAT_FILES.items():
    p = FEAT / tif_name
    with rasterio.open(p) as src:
        arr = src.read(1).astype("float32")
        nd = src.nodata
        if nd is not None:
            arr[arr == nd] = np.nan
        feat_full[fname] = arr

# -- Aspect transformation (cos/sin split with flat->0) --------------------------
print("Applying aspect -> cos/sin transformation ...")
aspect_full = feat_full["aspect"]
flat_mask_aspect = (aspect_full == -1.0) | np.isnan(aspect_full)
asp_rad = np.deg2rad(aspect_full)
aspect_north_full = np.where(flat_mask_aspect, 0.0, np.cos(asp_rad))
aspect_east_full = np.where(flat_mask_aspect, 0.0, np.sin(asp_rad))

print(f"  Flat pixels zeroed: {int(flat_mask_aspect.sum()):,}")

# Feature name -> actual array lookup (aspect_north/east derived from aspect)
FEAT_ARRAYS = {
    **feat_full,
    "aspect_north": aspect_north_full,
    "aspect_east": aspect_east_full,
}

# -- Block-wise inference configuration -----------------------------------------
BLOCK_ROWS = 256  # process 256 rows at a time for memory safety

prob_arr = np.full((HEIGHT, WIDTH), np.nan, dtype="float32")

# -- Block-wise prediction loop ------------------------------------------------
for row_start in tqdm.tqdm(range(0, HEIGHT, BLOCK_ROWS), desc="Block-wise inference"):
    row_end = min(row_start + BLOCK_ROWS, HEIGHT)
    block_height = row_end - row_start

    # Collect feature arrays for this block
    X_block_features = []

    for fname in KEPT_FEATURES:
        full_arr = FEAT_ARRAYS[fname]
        if row_start >= full_arr.shape[0] or row_end > full_arr.shape[0]:
            win_feat = np.full((block_height, WIDTH), np.nan, dtype="float32")
        else:
            win_feat = full_arr[row_start:row_end, :].astype("float32")

        # Apply exact transformations from 07_sample_and_extract.py
        if fname == "plan_curv":
            win_feat = np.clip(win_feat, PLAN_CURV_CLIP_MIN, PLAN_CURV_CLIP_MAX)

        elif fname == "flow_acc":
            win_feat = np.clip(win_feat, 0, None)
            win_feat = np.log1p(win_feat)

        elif fname in ("aspect_north", "aspect_east"):
            # Already cos/sin transformed above; ensure flat->0
            pass

        X_block_features.append(win_feat)

    # Stack: shape (block_height, WIDTH, n_feats)
    X_block = np.stack(X_block_features, axis=-1)

    # Predict probabilities: flatten to (n_pixels, n_feats)
    probs = MODEL.predict_proba(X_block.reshape(-1, len(KEPT_FEATURES)))[:, 1]
    prob_block = probs.reshape(block_height, WIDTH)
    prob_arr[row_start:row_end, :] = prob_block

# -- Mask outside study area ---------------------------------------------------
print("\nMasking outside study area ...")

mask = rasterize(
    [study_union],
    out_shape=(HEIGHT, WIDTH),
    transform=TRANSFORM,
    all_touched=False,
    fill=0,
    dtype=np.uint8,
)
# mask = 1 inside study area, 0 outside
prob_masked = prob_arr.copy()
prob_masked[mask == 0] = NODATA

# -- Write probability GeoTIFF -------------------------------------------------
prob_out = OUT_DIR / "idukki_susceptibility_prob.tif"
print(f"\nWriting probability raster -> {prob_out}")
out_meta = {
    "driver": "GTiff",
    "dtype": "float32",
    "width": WIDTH,
    "height": HEIGHT,
    "count": 1,
    "transform": TRANSFORM,
    "crs": CRS,
    "nodata": NODATA,
    "compress": "lzw",
    "bigtiff": "IF_SAFER",
}
with rasterio.open(prob_out, "w", **out_meta) as dst:
    dst.write(prob_masked, 1)

print(f"[OK] Probability map saved: {prob_out}")

# -- 5-Class susceptibility zonation using Jenks Natural Breaks ----------------
print("\nComputing 5-class susceptibility zonation (Jenks Natural Breaks)...")

valid_mask = (mask == 1) & (~np.isnan(prob_arr))
valid_probs = prob_arr[valid_mask]

if len(valid_probs) == 0:
    raise RuntimeError("No valid probability values found!")

try:
    classifier = mapclassify.JenksCaspall(valid_probs.reshape(-1, 1), k=5)
    y_class = classifier.yb.ravel()
    use_jenks = True
    # Get class thresholds for mapping
    jenks_bins = classifier.bins
    print(f"  Jenks classification succeeded")
    print(f"  Jenks bins: {jenks_bins}")
    # jenks_bins has 5 edges (k=5 => k-1=4 internal thresholds)
    # Use bins[:-1] (first 4 edges) as digitize thresholds for 5-class mapping
except Exception as e:
    print(f"  [WARN] Jenks failed ({e}), falling back to quantiles")
    use_jenks = False
    quantiles = np.percentile(valid_probs, [0, 20, 40, 60, 80, 100])

class_arr = np.full((HEIGHT, WIDTH), 0, dtype="uint8")

# Classify all pixels using the breaks
if use_jenks:
    # Use digitize with Jenks bins
    valid_rows, valid_cols = np.where(mask == 1)
    for r, c in zip(valid_rows, valid_cols):
        pv = prob_arr[r, c]
        if np.isnan(pv):
            continue
        ci = int(np.digitize(pv, jenks_bins[:-1])) + 1  # 1-5
        ci = max(1, min(5, ci))
        class_arr[r, c] = ci
else:
    # Quantile thresholds already computed
    valid_rows, valid_cols = np.where(mask == 1)
    for r, c in zip(valid_rows, valid_cols):
        pv = prob_arr[r, c]
        if np.isnan(pv):
            continue
        ci = int(np.digitize(pv, quantiles[1:-1])) + 1  # 1-5
        ci = max(1, min(5, ci))
        class_arr[r, c] = ci

class_out = OUT_DIR / "idukki_susceptibility_5class.tif"
print(f"Writing 5-class map -> {class_out}")
out_meta2 = {
    "driver": "GTiff",
    "dtype": "uint8",
    "width": WIDTH,
    "height": HEIGHT,
    "count": 1,
    "transform": TRANSFORM,
    "crs": CRS,
    "nodata": 0,
    "compress": "lzw",
    "bigtiff": "IF_SAFER",
}
with rasterio.open(class_out, "w", **out_meta2) as dst:
    dst.write(class_arr, 1)

print(f"[OK] 5-class susceptibility map saved: {class_out}")
print(f"  Class mapping: 1=Very Low, 2=Low, 3=Moderate, 4=High, 5=Very High")

# -- Spatial validation table -------------------------------------------------
print("\nSpatial validation: computing per-zone statistics ...")

# Rasterize landslides to count per zone
land_geoms = [(geom, 1) for geom in landslide_gdf.geometry]
land_raster = rasterize(
    land_geoms,
    out_shape=(HEIGHT, WIDTH),
    transform=TRANSFORM,
    all_touched=True,
    fill=0,
    dtype="uint8",
)

study_pixels = int((mask == 1).sum())
study_area_km2 = study_pixels * (RES[0] * RES[1]) / 1e6

zone_stats = []
for cls in range(1, 6):
    cls_mask = (class_arr == cls)
    area_pixels = int(cls_mask.sum())
    area_km2 = area_pixels * (RES[0] * RES[1]) / 1e6

    land_in_zone = int((land_raster * cls_mask).sum())

    valid_p_in_zone = prob_arr[cls_mask & (mask == 1)]
    valid_p_in_zone = valid_p_in_zone[~np.isnan(valid_p_in_zone)]
    if len(valid_p_in_zone) > 0:
        prob_range = f"[{valid_p_in_zone.min():.4f}, {valid_p_in_zone.max():.4f}]"
    else:
        prob_range = "N/A"

    total_landslide_pts = len(landslide_gdf)
    overall_density = total_landslide_pts / max(study_area_km2, 1)
    zone_density = land_in_zone / max(area_km2, 1)
    freq_ratio = zone_density / overall_density if overall_density > 0 else float("inf")

    pct_area = (area_km2 / max(study_area_km2, 1)) * 100

    zone_stats.append({
        "class": cls,
        "label": {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}[cls],
        "area_km2": round(area_km2, 2),
        "pct_area": round(pct_area, 2),
        "landslide_count": land_in_zone,
        "prob_range": prob_range,
        "freq_ratio": round(freq_ratio, 3),
    })

# -- Write research summary markdown ------------------------------------------
summary_text = f"""# Landslide Susceptibility Mapping - Idukki District, Kerala

## Project Overview
This project produces a landslide susceptibility map for Idukki district, Kerala, using a machine learning approach with GIS-derived terrain features and spatial cross-validation.

## Model Information
- **Best model**: {BEST_MODEL_NAME} (RandomForest)
- **Spatial CV ROC-AUC**: {CV_BENCHMARK[f"{BEST_MODEL_NAME}_spatial"]["roc_auc_mean"]:.4f} (+/-{CV_BENCHMARK[f"{BEST_MODEL_NAME}_spatial"]["roc_auc_std"]:.4f})
- **Naive CV ROC-AUC**: {CV_BENCHMARK[f"{BEST_MODEL_NAME}_naive"]["roc_auc_mean"]:.4f} (+/-{CV_BENCHMARK[f"{BEST_MODEL_NAME}_naive"]["roc_auc_std"]:.4f})
- **Spatial autocorrelation inflation**: {CV_BENCHMARK[f"{BEST_MODEL_NAME}_naive"]["roc_auc_mean"] - CV_BENCHMARK[f"{BEST_MODEL_NAME}_spatial"]["roc_auc_mean"]:+.4f}

## VIF-Retained Features ({len(KEPT_FEATURES)} features)
"""
for vift in VIF_TABLE:
    summary_text += f"- **{vift['feature']}**: VIF = {vift['VIF']:.3f}\n"

summary_text += f"""
## SHAP Top-3 Features
{', '.join(SHAP_TOP3)}

## Susceptibility Zonation (5 Classes - Jenks Natural Breaks)
"""
for zs in zone_stats:
    summary_text += f"""
### Class {zs['class']}: {zs['label']}
- **Area**: {zs['area_km2']} km2 ({zs['pct_area']}% of study area)
- **Historical landslides**: {zs['landslide_count']}
- **Probability range**: {zs['prob_range']}
- **Frequency ratio**: {zs['freq_ratio']} (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile ({PLAN_CURV_CLIP_MIN:.4f} to {PLAN_CURV_CLIP_MAX:.4f}); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)
"""

with open(SUMMARY, "w") as fh:
    fh.write(summary_text)

print(f"\n[OK] Research summary saved: {SUMMARY}")

# -- Create CLAUDE.md ---------------------------------------------------------
claude_md = f"""# CLAUDE.md - Landslide Susceptibility Project

## Windows Environment
- Python executable: `.venv\\Scripts\\python.exe`
- Activate virtual environment: `.\\.venv\\Scripts\\activate`
- Run pipeline: `python src\\09_generate_susceptibility_map.py`

## CRS Standards
- **Project CRS**: EPSG:32643 (UTM Zone 43N)
- **Resolution**: 30 meters
- **Grid dimensions**: ~2878 x ~4003 pixels
- All rasters must be aligned to the EPSG:32643 grid before use
- All vector data must be re-projected to EPSG:32643 before spatial operations

## Spatial Cross-Validation Rules
- **Spatial CV**: 5-fold GroupKFold using 5km x 5km spatial blocks
- **Grouping variable**: `block_id` assigned via regular 5km grid overlay
- **Purpose**: Prevent spatial autocorrelation from inflating performance
- **Benchmark**: Always compare against naive 5-fold StratifiedKFold
- **Inflation check**: If spatial ROC-AUC is significantly lower than naive, spatial autocorrelation is present
- **Acceptable inflation**: <= 0.015 (observed: +0.0127 in this project)

## Data Paths (Windows)
- `data\\raw\\` - Raw input data (SRTM DEM, geology, rainfall, etc.)
- `data\\processed\\features\\` - Aligned & transformed feature rasters (GeoTIFF)
- `data\\inventory\\` - Landslide inventory point shapefiles
- `outputs\\models\\` - Trained models (joblib) and preprocessing params (JSON)
- `outputs\\maps\\` - Generated susceptibility maps (GeoTIFF)
- `outputs\\figures\\` - Publication-quality figures (PNG)
- `outputs\\research_summary.md` - Narrative report

## Preprocessing Pipeline (must be replicated exactly)
1. **plan_curv**: Clip to 1st-99th percentile values (per-project: -0.0516 to 0.0441)
2. **flow_acc**: Clip to >= 0, then np.log1p transform
3. **aspect**: Split into aspect_north = cos(rad) and aspect_east = sin(rad);
   set both to 0.0 where aspect == -1 (flat pixels)
4. **Nodata handling**: Replace all nodata values with -9999.0; final outputs use float32 with nodata=-9999.0 or uint8 with nodata=0
5. **Compression**: All output GeoTIFFs use LZW compression

## Model Artifacts
- `best_landslide_model.joblib` - Trained RandomForestClassifier
- `preprocess_params.json` - VIF-retained features, VIF table, best model, CV benchmarks, SHAP values
- Must use identical feature order and preprocessing when generating susceptibility maps

## Output Specifications
- Probability map: `idukki_susceptibility_prob.tif`
  - Driver: GTiff, dtype: float32, bands: 1
  - Nodata: -9999.0, compression: LZW
  - Values: 0.0 to 1.0 (predicted probability)
  - Masked outside study area

- 5-class map: `idukki_susceptibility_5class.tif`
  - Driver: GTiff, dtype: uint8, bands: 1
  - Nodata: 0
  - Classes: 1=Very Low, 2=Low, 3=Moderate, 4=High, 5=Very High
  - Classified using Jenks Natural Breaks (mapclassify) with quantile fallback

## Troubleshooting
- If probabilities contain NaN: check that all feature rasters have valid values (no unexpected nodata)
- If classification seems wrong: verify aspect transformation (cos/sin split with flat->0)
- If memory error: reduce BLOCK_ROWS in the inference loop
"""

claude_out = ROOT / "CLAUDE.md"
with open(claude_out, "w") as fh:
    fh.write(claude_md)

print(f"[OK] CLAUDE.md saved: {claude_out}")
print("\n" + "=" * 60)
print("  09_generate_susceptibility_map.py COMPLETE")
print("=" * 60)