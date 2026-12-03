"""
SAM-Heat Streamlit app - step 1: prepare the data (run once)
Reads the thesis rasters and writes small, aligned GeoTIFFs (EPSG:4326, ~30 m)
into app_data/, which app.py displays.

Run from the thesis folder:
    & "C:\\Users\\Shanm\\AppData\\Local\\Programs\\Python\\Python312\\python.exe" prepare_data.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import reproject, Resampling, calculate_default_transform, transform_bounds

ROOT = Path(__file__).resolve().parent
TH = ROOT / "Thermal_images"
HS = ROOT / "Hotspots"
OUT = ROOT / "app_data"
OUT.mkdir(exist_ok=True)
DST_CRS = "EPSG:4326"

# Common output grid: the 2025 Landsat grid, reprojected to lat/lon
with rasterio.open(TH / "landsat_day_2023_2025.tif") as src:
    TR, W, H = calculate_default_transform(src.crs, DST_CRS, src.width, src.height, *src.bounds)
PROFILE = dict(driver="GTiff", crs=DST_CRS, transform=TR, width=W, height=H, count=1, compress="deflate")


def warp(path, band=1, method=Resampling.bilinear, src_nodata=None):
    with rasterio.open(path) as src:
        dst = np.full((H, W), np.nan, dtype="float32")
        reproject(
            source=rasterio.band(src, band), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            src_nodata=src.nodata if src_nodata is None else src_nodata,
            dst_transform=TR, dst_crs=DST_CRS, dst_nodata=np.nan,
            resampling=method,
        )
    return dst


def temperature(path):
    t = warp(path)
    if np.nanmean(t) > 200:          # Kelvin -> Celsius if needed
        t -= 273.15
    return t


def classify(s2_path):
    """Same Sentinel-2 rules as physics_test.py: 0 water, 1 vegetation, 2 sand, 3 bright built, 4 dark built."""
    b = {n: warp(s2_path, i, Resampling.average, src_nodata=0) / 10000.0
         for i, n in enumerate(["B2", "B3", "B4", "B8", "B11"], start=1)}
    nd = lambda a, c: (a - c) / (a + c + 1e-9)
    ndvi, ndwi, mndwi = nd(b["B8"], b["B4"]), nd(b["B3"], b["B8"]), nd(b["B3"], b["B11"])
    bsi = nd(b["B11"] + b["B4"], b["B8"] + b["B2"])
    vis = (b["B2"] + b["B3"] + b["B4"]) / 3
    cls = np.full((H, W), 4, dtype="int8")
    cls[vis >= 0.14] = 3
    cls[(bsi > 0.10) & (vis >= 0.14)] = 2
    cls[ndvi > 0.3] = 1
    cls[(mndwi > 0.2) | (ndwi > 0.05)] = 0
    cls[~np.isfinite(ndvi)] = -1
    return cls


def write(name, arr, dtype="float32", nodata=np.nan):
    with rasterio.open(OUT / name, "w", **dict(PROFILE, dtype=dtype, nodata=nodata)) as dst:
        dst.write(arr.astype(dtype), 1)
    print("  wrote", name)


print("Temperatures...")
write("day_2019.tif", temperature(TH / "landsat_day_2018_2020.tif"))
DAY25 = temperature(TH / "landsat_day_2023_2025.tif")
write("day_2025.tif", DAY25)
write("night_2019.tif", temperature(TH / "ecostress_night_2018_2020.tif"))
write("night_2025.tif", temperature(TH / "ecostress_night_2024_2025.tif"))

print("Surface types...")
CLS = {"2019": classify(TH / "sentinel2_summer_2019.tif"),
       "2025": classify(TH / "sentinel2_summer_2025.tif")}
write("class_2019.tif", CLS["2019"], "int8", -1)
write("class_2025.tif", CLS["2025"], "int8", -1)

print("Hotspot change...")
for t in ["day", "night"]:
    f = HS / f"{t}_change.tif"
    if f.exists():
        c = warp(f, method=Resampling.nearest)
        write(f"change_{t}.tif", np.where(np.isfinite(c), c, 255), "uint8", 255)
    else:
        print("  skipped", f.name, "(not found)")

print("Daily cycle...")
CLASSES = ["Water", "Vegetation", "Sand", "Bright built-up", "Dark built-up"]
SLOTS = [("Morning", "morning_07_11"), ("Midday", "midday_11_15"), ("Afternoon", "afternoon_15_19"),
         ("Evening", "evening_19_23"), ("Night", "night_23_07")]
rows = []
for period, label in [("2018_2020", "2019"), ("2023_2025", "2025")]:
    for order, (slot, suffix) in enumerate(SLOTS):
        f = TH / f"eco_{period}_{suffix}.tif"
        if not f.exists():
            continue
        with np.errstate(all="ignore"):
            t = temperature(f)
        if not np.isfinite(t).any():          # e.g. the empty midday file
            print("  skipped", f.name, "(no data)")
            continue
        for i, c in enumerate(CLASSES):
            m = (CLS[label] == i) & np.isfinite(t)
            if m.sum() >= 50:
                rows.append([label, order, slot, c, round(float(t[m].mean()), 2), int(m.sum())])
with open(OUT / "daily_cycle.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["period", "order", "slot", "surface", "temp_c", "pixels"])
    w.writerows(rows)
print(f"  wrote daily_cycle.csv ({len(rows)} rows)")

print("Wayback photos...")
WB = ROOT / "Wayback_images"
bounds = None
for y in ["2019", "2025"]:
    f = WB / f"test_dubai_hills_1km_{y}.tif"
    if not f.exists():
        print("  skipped", f.name, "(not found)")
        continue
    with rasterio.open(f) as src:
        rgb = src.read([1, 2, 3])
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    img = Image.fromarray(np.moveaxis(rgb, 0, -1).astype("uint8"))
    img.thumbnail((1200, 1200))
    img.save(OUT / f"wayback_{y}.jpg", quality=85)
    print(f"  wrote wayback_{y}.jpg")
if bounds:
    json.dump(dict(zip(["west", "south", "east", "north"], bounds)), open(OUT / "wayback_bounds.json", "w"))

print("Thermal mixture, aggregation and sharpening (day 2025)...")
EPS = np.array([0.99, 0.98, 0.95, 0.93, 0.95], "float32")   # emissivity per surface type
LAM, C1, C2 = 10.9e-6, 1.191042e-16, 1.4387752e-2         # Landsat band 10 wavelength, Planck constants


def planck(t_c):
    return C1 / (LAM ** 5 * (np.exp(C2 / (LAM * (t_c + 273.15))) - 1))


def planck_inv(rad):
    return C2 / (LAM * np.log(1 + C1 / (LAM ** 5 * rad))) - 273.15


def block_mean(a, k):
    """Mean over k x k blocks; a block needs 80% valid pixels."""
    h2, w2 = a.shape[0] // k * k, a.shape[1] // k * k
    b = a[:h2, :w2].reshape(h2 // k, k, w2 // k, k)
    cnt = np.isfinite(b).sum(axis=(1, 3))
    with np.errstate(all="ignore"):
        m = np.nansum(b, axis=(1, 3)) / np.maximum(cnt, 1)
    m[cnt < 0.8 * k * k] = np.nan
    return m.astype("float32")


def up(a, k, shape):
    """Repeat a coarse grid back onto a finer grid (for display)."""
    out = np.full(shape, np.nan, "float32")
    r = np.repeat(np.repeat(a, k, 0), k, 1)
    out[:r.shape[0], :r.shape[1]] = r
    return out


cls25 = CLS["2025"]
ok = (cls25 >= 0) & np.isfinite(DAY25)
T = np.where(ok, DAY25, np.nan).astype("float32")
eps = np.where(ok, EPS[np.clip(cls25, 0, 4)], np.nan).astype("float32")


def aggregate(k):
    """Coarse temperature two ways: averaging temperatures, and averaging heat radiation (correct)."""
    t_simple = block_mean(T, k)
    with np.errstate(all="ignore"):
        t_rad = planck_inv(block_mean(eps * planck(T), k) / block_mean(eps, k))
    return t_simple, t_rad


def fractions(k):
    return np.stack([block_mean(np.where(cls25 >= 0, (cls25 == i).astype("float32"), np.nan), k)
                     for i in range(5)], axis=-1)


KF, KC = 3, 27                       # fine ~90 m (about one Landsat thermal pixel), coarse ~800 m
simple3, truth3 = aggregate(KF)      # the "real" fine map
simple9, coarse9 = aggregate(9)      # 270 m, used for the averaging comparison
_, coarseC = aggregate(KC)           # the coarse input for sharpening
coarse_m, fine_m = round(KC * 30, -1), KF * 30

# Fit surface-type temperatures at the coarse scale: T_coarse ~ sum(fraction_i * a_i)
FC = fractions(KC)
v = np.isfinite(coarseC) & np.isfinite(FC).all(-1)
present = FC[v].sum(0) > 5                   # leave out surface types that barely occur
a_cls = np.full(5, np.nan)
a_cls[present] = np.linalg.lstsq(FC[v][:, present], coarseC[v], rcond=None)[0]

# Sharpen coarse -> 90 m, then add back each coarse pixel's leftover so the coarse average is kept
F3 = fractions(KF)
pred3 = (F3[..., present] * a_cls[present]).sum(-1)          # surface types alone
ratio = KC // KF
residC = coarseC - block_mean(pred3, ratio)
sharp3 = pred3 + up(residC, ratio, pred3.shape)              # sharpened
base3 = up(coarseC, ratio, pred3.shape)                      # just enlarged
land3 = F3[..., 0] < 0.5                                     # score on land only (sea would inflate R2)


def score(pred, truth):
    m = np.isfinite(pred) & np.isfinite(truth) & land3
    err = pred[m] - truth[m]
    return 1 - np.sum(err ** 2) / np.sum((truth[m] - truth[m].mean()) ** 2), float(np.sqrt(np.mean(err ** 2)))


r2_base, rmse_base = score(base3, truth3)
r2_types, rmse_types = score(pred3, truth3)
r2_sharp, rmse_sharp = score(sharp3, truth3)
d3, d9 = truth3 - simple3, coarse9 - simple9

full = (H, W)
write("scale_coarse.tif", up(coarseC, KC, full))
write("scale_sharp_90.tif", up(sharp3, KF, full))
write("scale_truth_90.tif", up(truth3, KF, full))
write("scale_aggdiff_270.tif", up(d9, 9, full))
json.dump({
    "coarse_m": int(coarse_m), "fine_m": int(fine_m),
    "class_temps_c": [None if np.isnan(x) else round(float(x), 2) for x in a_cls],
    "emissivity": EPS.tolist(),
    "r2_upsampled": round(float(r2_base), 3), "rmse_upsampled": round(rmse_base, 2),
    "r2_types": round(float(r2_types), 3), "rmse_types": round(rmse_types, 2),
    "r2_sharpened": round(float(r2_sharp), 3), "rmse_sharpened": round(rmse_sharp, 2),
    "aggdiff_mean_abs_90": round(float(np.nanmean(np.abs(d3))), 3),
    "aggdiff_mean_abs_270": round(float(np.nanmean(np.abs(d9))), 3),
    "aggdiff_max_abs_270": round(float(np.nanmax(np.abs(d9))), 2),
}, open(OUT / "scale_results.json", "w"), indent=1)
print(f"  {coarse_m:.0f} m -> {fine_m} m on land: just enlarged R2 {r2_base:.2f} ({rmse_base:.2f} C), "
      f"surface types alone R2 {r2_types:.2f} ({rmse_types:.2f} C), sharpened R2 {r2_sharp:.2f} ({rmse_sharp:.2f} C)")
print(f"  temperature vs radiance averaging at 270 m: mean difference {np.nanmean(np.abs(d9)):.3f} C, "
      f"max {np.nanmax(np.abs(d9)):.2f} C")

print(f"\nDone. Files are in {OUT}")
