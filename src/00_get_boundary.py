"""
00_get_boundary.py
Downloads the administrative boundary of Idukki district, Kerala, India using OSMnx,
reprojects it to UTM Zone 43N (EPSG:32643), verifies geometry validity,
and saves both WGS84 and UTM GeoPackage/GeoJSON files.
"""

from pathlib import Path
import geopandas as gpd
import osmnx as ox
from shapely.validation import explain_validity

def get_study_area_boundary():
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    wgs84_path = raw_dir / "study_area_wgs84.geojson"
    utm_path = raw_dir / "study_area_utm43n.gpkg"

    query = "Idukki, Kerala, India"
    print(f"[INFO] Fetching administrative boundary for '{query}' via OSMnx...")
    
    try:
        gdf = ox.geocode_to_gdf(query)
    except Exception as e:
        print(f"[WARN] Direct query failed ({e}), trying 'Idukki District, Kerala, India'...")
        gdf = ox.geocode_to_gdf("Idukki District, Kerala, India")

    print(f"[INFO] Successfully retrieved {len(gdf)} record(s).")
    print(f"[INFO] Initial CRS: {gdf.crs}")

    # Validate and clean geometry if necessary
    if not gdf.is_valid.all():
        print("[WARN] Invalid geometries detected. Attempting to make valid...")
        gdf["geometry"] = gdf["geometry"].make_valid()
    
    assert gdf.is_valid.all(), f"Geometry is invalid: {[explain_validity(g) for g in gdf.geometry if not g.is_valid]}"
    print("[INFO] Geometry validity verified (WGS84): VALID")

    # WGS84 Bounding Box
    minx, miny, maxx, maxy = gdf.total_bounds
    print(f"[INFO] WGS84 Bounding Box (min_lon, min_lat, max_lon, max_lat): [{minx:.6f}, {miny:.6f}, {maxx:.6f}, {maxy:.6f}]")

    # Save WGS84 GeoJSON
    gdf.to_file(wgs84_path, driver="GeoJSON")
    print(f"[SUCCESS] Saved WGS84 boundary to {wgs84_path}")

    # Reproject to EPSG:32643 (UTM Zone 43N)
    target_crs = "EPSG:32643"
    print(f"[INFO] Reprojecting to {target_crs}...")
    gdf_utm = gdf.to_crs(target_crs)

    if not gdf_utm.is_valid.all():
        print("[WARN] Invalid geometries detected after reprojection. Fixing...")
        gdf_utm["geometry"] = gdf_utm["geometry"].make_valid()

    assert gdf_utm.is_valid.all(), f"UTM Geometry is invalid: {[explain_validity(g) for g in gdf_utm.geometry if not g.is_valid]}"
    print(f"[INFO] Geometry validity verified ({target_crs}): VALID")

    # UTM Bounding Box
    u_minx, u_miny, u_maxx, u_maxy = gdf_utm.total_bounds
    print(f"[INFO] UTM 43N Bounding Box (meters: min_x, min_y, max_x, max_y): [{u_minx:.2f}, {u_miny:.2f}, {u_maxx:.2f}, {u_maxy:.2f}]")

    # Save UTM43N GPKG
    gdf_utm.to_file(utm_path, driver="GPKG")
    print(f"[SUCCESS] Saved UTM Zone 43N boundary to {utm_path}")

    # Print summary
    area_sq_km = gdf_utm.geometry.area.sum() / 1e6
    print(f"[INFO] Total study area: {area_sq_km:.2f} sq km")

if __name__ == "__main__":
    get_study_area_boundary()
