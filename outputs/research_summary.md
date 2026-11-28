# Landslide Susceptibility Mapping - Idukki District, Kerala

## Project Overview
This project produces a landslide susceptibility map for Idukki district, Kerala, using a machine learning approach with GIS-derived terrain features and spatial cross-validation.

## Model Information
- **Best model**: RandomForest (RandomForest)
- **Spatial CV ROC-AUC**: 0.8945 (+/-0.0196)
- **Naive CV ROC-AUC**: 0.9071 (+/-0.0052)
- **Spatial autocorrelation inflation**: +0.0127

## VIF-Retained Features (13 features)
- **bdod**: VIF = 7.896
- **clay**: VIF = 3.583
- **dem_filled**: VIF = 2.807
- **dist_roads**: VIF = 1.491
- **flow_acc**: VIF = 5.920
- **imd_rain**: VIF = 1.816
- **ndvi**: VIF = 1.119
- **plan_curv**: VIF = 1.395
- **sand**: VIF = 3.937
- **slope**: VIF = 1.870
- **twi**: VIF = 7.027
- **aspect_north**: VIF = 1.059
- **aspect_east**: VIF = 1.040

## SHAP Top-3 Features
dist_roads, slope, imd_rain

## Susceptibility Zonation (5 Classes - Jenks Natural Breaks)

### Class 1: Very Low
- **Area**: 1094.61 km2 (24.3% of study area)
- **Historical landslides**: 0
- **Probability range**: [0.0004, 0.1133]
- **Frequency ratio**: 0.0 (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile (-0.0516 to 0.0441); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)

### Class 2: Low
- **Area**: 1250.53 km2 (27.77% of study area)
- **Historical landslides**: 1
- **Probability range**: [0.1133, 0.2375]
- **Frequency ratio**: 0.003 (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile (-0.0516 to 0.0441); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)

### Class 3: Moderate
- **Area**: 864.77 km2 (19.2% of study area)
- **Historical landslides**: 21
- **Probability range**: [0.2375, 0.4004]
- **Frequency ratio**: 0.087 (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile (-0.0516 to 0.0441); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)

### Class 4: High
- **Area**: 761.19 km2 (16.9% of study area)
- **Historical landslides**: 148
- **Probability range**: [0.4004, 0.5979]
- **Frequency ratio**: 0.699 (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile (-0.0516 to 0.0441); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)

### Class 5: Very High
- **Area**: 532.74 km2 (11.83% of study area)
- **Historical landslides**: 1072
- **Probability range**: [0.5979, 1.0000]
- **Frequency ratio**: 7.233 (ratio of landslide density in zone to overall density)

## Output Deliverables
1. `outputs/maps/idukki_susceptibility_prob.tif` - Continuous susceptibility probability (float32, nodata=-9999)
2. `outputs/maps/idukki_susceptibility_5class.tif` - 5-class susceptibility map (uint8, nodata=0)
   - 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High
   - Classified using Jenks Natural Breaks on predicted probabilities
3. `outputs/research_summary.md` - This summary report

## Methodology Notes
- **Preprocessing**: plan_curv clipped to 1st-99th percentile (-0.0516 to 0.0441); flow_acc log1p transformed; aspect split into cos/sin components with flat pixels set to 0
- **Spatial CV**: 5-fold GroupKFold using 5km spatial blocks; benchmarked against naive 5-fold StratifiedKFold
- **Boundary masking**: All pixels outside the Idukki study area (EPSG:32643) masked to nodata
- **5-class classification**: Jenks Natural Breaks (mapclassify.JenksCaspall), with quantile fallback if Jenks fails

## References
- Landslide inventory: GSI pan-India landslide inventory, clipped to Idukki boundary
- Feature rasters: SRTM DEM derivatives (slope, aspect, plan_curv, flow_acc, TWI), SoilGrids (clay, sand, bdod), Sentinel-2 NDVI, CHIRPS monsoon rain, OSM-derived distance to roads, IMD monsoon rainfall
- CRS: EPSG:32643 (UTM Zone 43N, 30m resolution: ~2878x4003 grid)
