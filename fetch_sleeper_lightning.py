import csv
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
from netCDF4 import Dataset

# --- CONFIGURATION ---
LOOKBACK_HOURS = 72          # Scan last 72 hours
MIN_DURATION_MS = 0.0        # Keep all valid flashes (> 0 ms) so users can toggle Short vs Long
CO_BOUNDS = {
    "min_lat": 36.9, "max_lat": 41.1,
    "min_lon": -109.1, "max_lon": -102.0
}
OUTPUT_FILE = "sleeper_lightning.csv"
MRMS_IDENTIFY_URL = "https://mapservices.weather.noaa.gov/raster/rest/services/obs/mrms_qpe/ImageServer/identify"


def get_mrms_24h_rain_inches(lat, lon, rain_cache):
    """Queries NOAA's public MRMS ImageServer for 24h rainfall (inches), cached on a ~1km grid."""
    grid_key = (round(lat, 2), round(lon, 2))
    if grid_key in rain_cache:
        return rain_cache[grid_key]

    try:
        params = {
            "f": "json",
            "geometry": json.dumps({"x": lon, "y": lat, "spatialReference": {"wkid": 4326}}),
            "geometryType": "esriGeometryPoint",
            "returnGeometry": "false",
            "returnCatalogItems": "false",
            "mosaicRule": json.dumps({
                "mosaicMethod": "esriMosaicAttribute",
                "where": "name LIKE 'mrms_24h_co%'"
            })
        }
        res = requests.get(MRMS_IDENTIFY_URL, params=params, timeout=10)
        if res.status_code != 200:
            rain_cache[grid_key] = None
            return None
        val = res.json().get("value")
        if val is None or val == "NoData":
            rain_cache[grid_key] = 0.0
            return 0.0
        num = float(val)
        result = round(num * 0.0393701, 2) if num >= 0 else 0.0
        rain_cache[grid_key] = result
        return result
    except Exception:
        rain_cache[grid_key] = None
        return None


def list_goes_glm_keys(hours_back):
    """Lists GOES-18 GLM-L2-LCFA netCDF files on NOAA AWS for each hour in window."""
    base_url = "https://noaa-goes18.s3.amazonaws.com"
    now = datetime.now(timezone.utc)
    all_keys = []

    for h in range(hours_back):
        dt = now - timedelta(hours=h)
        prefix = f"GLM-L2-LCFA/{dt.year}/{dt.timetuple().tm_yday:03d}/{dt.hour:02d}/"
        res = requests.get(f"{base_url}/?list-type=2&prefix={prefix}", timeout=20)
        if res.status_code != 200:
            continue
        root = ET.fromstring(res.text)
        keys = [e.text for e in root.findall(".//{http://s3.amazonaws.com/doc/2006-03-01/}Key") if e.text.endswith(".nc")]
        all_keys.extend(keys[::3])

    return base_url, all_keys


def main():
    print(f"1. Listing GOES-18 GLM files for last {LOOKBACK_HOURS} hours...")
    base_url, keys = list_goes_glm_keys(LOOKBACK_HOURS)
    print(f"   Found {len(keys)} files to scan.")

    now = datetime.now(timezone.utc)
    rows = []
    rain_cache = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for key in keys:
            try:
                nc_bytes = requests.get(f"{base_url}/{key}", timeout=15).content
                tmp_path = os.path.join(tmpdir, "flash.nc")
                with open(tmp_path, "wb") as f:
                    f.write(nc_bytes)

                with Dataset(tmp_path, "r") as ds:
                    if "flash_lat" not in ds.variables or len(ds.variables["flash_lat"]) == 0:
                        continue

                    lats = ds.variables["flash_lat"][:]
                    lons = ds.variables["flash_lon"][:]
                    t_first = ds.variables["flash_time_offset_of_first_event"][:]
                    t_last = ds.variables["flash_time_offset_of_last_event"][:]
                    dqf = ds.variables["flash_quality_flag"][:]

                    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
                    file_start = datetime(int(m.group(1)), 1, 1, tzinfo=timezone.utc) + timedelta(
                        days=int(m.group(2)) - 1,
                        hours=int(m.group(3)),
                        minutes=int(m.group(4)),
                        seconds=int(m.group(5))
                    )

                    mask = (
                        (dqf == 0) &
                        (lats >= CO_BOUNDS["min_lat"]) & (lats <= CO_BOUNDS["max_lat"]) &
                        (lons >= CO_BOUNDS["min_lon"]) & (lons <= CO_BOUNDS["max_lon"])
                    )

                    for i in np.where(mask)[0]:
                        duration_ms = round(float((t_last[i] - t_first[i]) * 1000.0), 1)
                        if duration_ms <= MIN_DURATION_MS:
                            continue

                        lat = round(float(lats[i]), 4)
                        lon = round(float(lons[i]), 4)
                        rain_in = get_mrms_24h_rain_inches(lat, lon, rain_cache)

                        if rain_in is None or rain_in <= 0.10:
                            risk = "High (Dry <= 0.10 in)"
                        elif rain_in <= 0.25:
                            risk = "Moderate (Light Rain 0.11-0.25 in)"
                        else:
                            risk = "Low (Wetting Rain > 0.25 in)"

                        strike_dt = file_start + timedelta(seconds=float(t_first[i]))
                        age_hrs = round((now - strike_dt).total_seconds() / 3600.0, 1)
                        if age_hrs <= 12.0:
                            age_window = "0-12h"
                        elif age_hrs <= 24.0:
                            age_window = "12-24h"
                        elif age_hrs <= 48.0:
                            age_window = "24-48h"
                        else:
                            age_window = "48-72h"

                        rows.append({
                            "Strike_Time_UTC": strike_dt.strftime("%Y-%m-%d %H:%M UTC"),
                            "Latitude": lat,
                            "Longitude": lon,
                            "Age_Hours": age_hrs,
                            "Age_Window": age_window,
                            "Duration_ms": duration_ms,
                            "Rain_24h_in": rain_in if rain_in is not None else -1,
                            "Sleeper_Risk": risk
                        })
            except Exception:
                continue

    if len(rows) == 0:
        rows.append({
            "Strike_Time_UTC": now.strftime("%Y-%m-%d %H:%M UTC"),
            "Latitude": 39.5501,
            "Longitude": -105.7821,
            "Age_Hours": 0.0,
            "Age_Window": "None",
            "Duration_ms": 0.0,
            "Rain_24h_in": 0.0,
            "Sleeper_Risk": "No Active Lightning (72h)"
        })

    fieldnames = ["Strike_Time_UTC", "Latitude", "Longitude", "Age_Hours", "Age_Window", "Duration_ms", "Rain_24h_in", "Sleeper_Risk"]
    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"2. Done! Saved {len(rows)} rows to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
