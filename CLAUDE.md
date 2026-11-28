# CLAUDE.md - Landslide Susceptibility Project

## Windows Environment
- Python executable: `.venv\Scripts\python.exe`
- Activate virtual environment: `.\.venv\Scripts\activate`
- Run pipeline: `python src\09_generate_susceptibility_map.py`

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
- `data\raw\` - Raw input data (SRTM DEM, geology, rainfall, etc.)
- `data\processed\features\` - Aligned & transformed feature rasters (GeoTIFF)
- `data\inventory\` - Landslide inventory point shapefiles
- `outputs\models\` - Trained models (joblib) and preprocessing params (JSON)
- `outputs\maps\` - Generated susceptibility maps (GeoTIFF)
- `outputs\figures\` - Publication-quality figures (PNG)
- `outputs\research_summary.md` - Narrative report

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
