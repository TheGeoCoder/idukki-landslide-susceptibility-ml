"""
06_align_and_derive.py
======================
Terrain derivative computation and raster alignment pipeline.

Steps:
  1. Re-save SRTM DEM without problematic compression so WhiteboxTools can read it.
  2. Run WBT pipeline: fill depressions → slope, aspect, plan curvature,
     D8 flow accumulation (SCA), TWI.
  3. Resample / clip every other feature raster to exactly match the DEM grid
     (EPSG:32643, 30 m, 2878×4003).
  4. Print a verification table (filename, CRS, shape, resolution, min, max, nodata%).

Outputs land in data/processed/features/.
"""

from pathlib import Path
import shutil
import sys
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.enums import Resampling as ResamplingEnum

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FEAT = PROC / "features"
FEAT.mkdir(parents=True, exist_ok=True)

SOIL = RAW / "soil"
GEO  = RAW / "geology"   # may not exist

# ── Reference DEM ─────────────────────────────────────────────────────────────
DEM_SRC = RAW / "srtm_dem.tif"

# WBT needs an uncompressed (or LZW) copy
DEM_WBT  = FEAT / "dem_wbt_input.tif"
DEM_FILL = FEAT / "dem_filled.tif"

# ── Feature output paths ───────────────────────────────────────────────────────
SLOPE    = FEAT / "slope.tif"
ASPECT   = FEAT / "aspect.tif"
PLAN_CRV = FEAT / "plan_curv.tif"
FLOW_ACC = FEAT / "flow_acc.tif"
TWI      = FEAT / "twi.tif"

NODATA = -9999.0

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Re-save DEM without exotic compression
# ══════════════════════════════════════════════════════════════════════════════

def resave_dem_for_wbt():
    if DEM_WBT.exists():
        print(f"[SKIP] DEM WBT input already exists: {DEM_WBT.name}")
        return
    print("[1/6] Re-saving DEM with LZW compression for WhiteboxTools …")
    with rasterio.open(DEM_SRC) as src:
        meta = src.meta.copy()
        meta.update({"compress": "lzw", "driver": "GTiff", "bigtiff": "IF_SAFER"})
        with rasterio.open(DEM_WBT, "w", **meta) as dst:
            for i in range(1, src.count + 1):
                dst.write(src.read(i), i)
    print(f"   → Saved {DEM_WBT.name}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — WhiteboxTools terrain derivatives
# ══════════════════════════════════════════════════════════════════════════════

def run_wbt_pipeline():
    import whitebox
    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(True)

    def _abs(p: Path) -> str:
        return str(p.resolve())

    # --- fill depressions ---
    if DEM_FILL.exists():
        print(f"[SKIP] {DEM_FILL.name} already exists")
    else:
        print("[2/6] Filling depressions …")
        ret = wbt.fill_depressions_wang_and_liu(
            dem=_abs(DEM_WBT),
            output=_abs(DEM_FILL),
            fix_flats=True,
        )
        if ret != 0 or not DEM_FILL.exists():
            raise RuntimeError("WBT fill_depressions failed — check verbose output above")
        print(f"   → {DEM_FILL.name}")

    # --- slope ---
    if SLOPE.exists():
        print(f"[SKIP] {SLOPE.name}")
    else:
        print("[2b] Computing slope …")
        ret = wbt.slope(dem=_abs(DEM_FILL), output=_abs(SLOPE), units="degrees")
        if ret != 0 or not SLOPE.exists():
            raise RuntimeError("WBT slope failed")
        print(f"   → {SLOPE.name}")

    # --- aspect ---
    if ASPECT.exists():
        print(f"[SKIP] {ASPECT.name}")
    else:
        print("[2c] Computing aspect …")
        ret = wbt.aspect(dem=_abs(DEM_FILL), output=_abs(ASPECT))
        if ret != 0 or not ASPECT.exists():
            raise RuntimeError("WBT aspect failed")
        print(f"   → {ASPECT.name}")

    # --- plan curvature ---
    if PLAN_CRV.exists():
        print(f"[SKIP] {PLAN_CRV.name}")
    else:
        print("[2d] Computing plan curvature …")
        ret = wbt.plan_curvature(dem=_abs(DEM_FILL), output=_abs(PLAN_CRV))
        if ret != 0 or not PLAN_CRV.exists():
            raise RuntimeError("WBT plan_curvature failed")
        print(f"   → {PLAN_CRV.name}")

    # --- D8 flow accumulation (SCA) ---
    if FLOW_ACC.exists():
        print(f"[SKIP] {FLOW_ACC.name}")
    else:
        print("[2e] Computing D8 flow accumulation (SCA) …")
        ret = wbt.d8_flow_accumulation(
            i=_abs(DEM_FILL),
            output=_abs(FLOW_ACC),
            out_type="specific contributing area",
        )
        if ret != 0 or not FLOW_ACC.exists():
            raise RuntimeError("WBT d8_flow_accumulation failed")
        print(f"   → {FLOW_ACC.name}")

    # --- TWI ---
    if TWI.exists():
        print(f"[SKIP] {TWI.name}")
    else:
        print("[2f] Computing TWI …")
        ret = wbt.wetness_index(
            sca=_abs(FLOW_ACC),
            slope=_abs(SLOPE),
            output=_abs(TWI),
        )
        if ret != 0 or not TWI.exists():
            raise RuntimeError("WBT wetness_index failed")
        print(f"   → {TWI.name}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Read reference grid from dem_filled.tif
# ══════════════════════════════════════════════════════════════════════════════

def get_ref_profile():
    with rasterio.open(DEM_FILL) as src:
        return {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "nodata": NODATA,
        }

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Align a single raster to the reference grid
# ══════════════════════════════════════════════════════════════════════════════

def align_raster(src_path: Path, dst_path: Path, ref: dict,
                 resampling=Resampling.bilinear):
    if dst_path.exists():
        print(f"   [SKIP] {dst_path.name} already exists")
        return

    with rasterio.open(src_path) as src:
        dst_meta = src.meta.copy()
        dst_meta.update({
            "crs": ref["crs"],
            "transform": ref["transform"],
            "width": ref["width"],
            "height": ref["height"],
            "nodata": ref["nodata"],
            "dtype": "float32",
            "driver": "GTiff",
            "compress": "lzw",
            "bigtiff": "IF_SAFER",
        })
        dst_meta.pop("compress", None)
        dst_meta["compress"] = "lzw"

        with rasterio.open(dst_path, "w", **dst_meta) as dst:
            for band_idx in range(1, src.count + 1):
                src_data = src.read(band_idx).astype("float32")
                # mask source nodata
                if src.nodata is not None:
                    src_data[src_data == src.nodata] = np.nan

                dst_data = np.full(
                    (ref["height"], ref["width"]), NODATA, dtype="float32"
                )
                reproject(
                    source=src_data,
                    destination=dst_data,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=np.nan,
                    dst_transform=ref["transform"],
                    dst_crs=ref["crs"],
                    dst_nodata=NODATA,
                    resampling=resampling,
                )
                dst.write(dst_data, band_idx)

    print(f"   → Aligned {dst_path.name}")


def copy_wbt_derivative(src_path: Path, dst_path: Path, ref: dict):
    """WBT outputs are already on the DEM grid — just convert nodata & dtype."""
    if dst_path.exists():
        print(f"   [SKIP] {dst_path.name} already exists")
        return
    with rasterio.open(src_path) as src:
        data = src.read(1).astype("float32")
        old_nd = src.nodata
        if old_nd is not None:
            data[data == old_nd] = NODATA
        meta = src.meta.copy()
        meta.update({
            "dtype": "float32",
            "nodata": NODATA,
            "compress": "lzw",
            "bigtiff": "IF_SAFER",
        })
        with rasterio.open(dst_path, "w", **meta) as dst:
            dst.write(data, 1)
    print(f"   → Copied {dst_path.name}")


def align_all_rasters(ref: dict):
    print("\n[3/6] Aligning rasters to DEM grid …")

    tasks = [
        # (src, dst, resample_method)
        (RAW / "sentinel2_ndvi.tif",          FEAT / "ndvi.tif",         Resampling.bilinear),
        (RAW / "chirps_monsoon_rain.tif",      FEAT / "chirps_rain.tif",  Resampling.bilinear),
        (SOIL / "clay_0-30cm_utm43n.tif",      FEAT / "clay.tif",         Resampling.bilinear),
        (SOIL / "sand_0-30cm_utm43n.tif",      FEAT / "sand.tif",         Resampling.bilinear),
        (SOIL / "bdod_0-30cm_utm43n.tif",      FEAT / "bdod.tif",         Resampling.bilinear),
        (PROC / "dist_to_roads.tif",           FEAT / "dist_roads.tif",   Resampling.bilinear),
        (PROC / "imd_monsoon_rain.tif",        FEAT / "imd_rain.tif",     Resampling.bilinear),
    ]

    for src_p, dst_p, resamp in tasks:
        if not src_p.exists():
            print(f"   [MISSING] {src_p} — skipping")
            continue
        align_raster(src_p, dst_p, ref, resampling=resamp)

    # Geology rasters (optional)
    if GEO.exists():
        geo_tifs = list(GEO.glob("*.tif"))
        if geo_tifs:
            print(f"   Found {len(geo_tifs)} geology raster(s) in {GEO}")
            for gt in geo_tifs:
                align_raster(gt, FEAT / gt.name, ref, resampling=Resampling.nearest)
        else:
            print("   [INFO] data/raw/geology/ exists but contains no .tif files — skipping")
    else:
        print("   [INFO] data/raw/geology/ not found — skipping geology layers")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Verification table
# ══════════════════════════════════════════════════════════════════════════════

def print_verification_table():
    print("\n" + "=" * 100)
    print(f"{'FILENAME':<30} {'CRS':<15} {'SHAPE (HxW)':<18} {'RES (m)':<10} "
          f"{'MIN':>10} {'MAX':>10} {'NODATA%':>8}")
    print("=" * 100)

    tifs = sorted(FEAT.glob("*.tif"))
    for tif in tifs:
        try:
            with rasterio.open(tif) as src:
                data = src.read(1).astype("float32")
                nd   = src.nodata
                crs  = src.crs.to_epsg() if src.crs else "unknown"
                res  = src.res
                h, w = src.height, src.width
                shape_str = f"{h}×{w}"
                res_str   = f"{res[0]:.1f}×{res[1]:.1f}"

                # mask nodata
                if nd is not None:
                    valid = data[data != nd]
                else:
                    valid = data[~np.isnan(data)]

                total_px = data.size
                valid_px = valid.size
                nodata_pct = 100.0 * (total_px - valid_px) / total_px

                if valid_px > 0:
                    mn, mx = float(np.nanmin(valid)), float(np.nanmax(valid))
                else:
                    mn = mx = float("nan")

                print(f"{tif.name:<30} {str(crs):<15} {shape_str:<18} {res_str:<10} "
                      f"{mn:>10.3f} {mx:>10.3f} {nodata_pct:>7.2f}%")
        except Exception as exc:
            print(f"{tif.name:<30} ERROR: {exc}")

    print("=" * 100)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  06_align_and_derive.py")
    print("=" * 60)

    # 1. Fix DEM compression
    resave_dem_for_wbt()

    # 2. WBT terrain derivatives
    run_wbt_pipeline()

    # 3. Reference grid
    print("\n[3/6] Reading reference grid from dem_filled.tif …")
    ref = get_ref_profile()
    print(f"   CRS: EPSG:{ref['crs'].to_epsg()}  "
          f"Size: {ref['width']}×{ref['height']}  "
          f"Transform: {ref['transform']}")

    # 4. Align
    align_all_rasters(ref)

    # 5. Verification
    print("\n[4/6] Verification table:")
    print_verification_table()

    print("\n✓ Script complete. All feature rasters written to data/processed/features/")


if __name__ == "__main__":
    main()
