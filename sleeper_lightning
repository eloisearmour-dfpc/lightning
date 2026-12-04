import gzip
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
from netCDF4 import Dataset

# --- CONFIGURATION (Tune thresholds here) ---
LOOKBACK_HOURS = 48          # Scan last 48 hours of lightning
MIN_DURATION_MS = 40.0       # Minimum flash duration (ms) for sleeper risk
MAX_RAIN_INCHES = 0.10       # Max rain (in) allowed to still count as "dry"
CO_BOUNDS = {                # Colorado bounding box
    "min_lat": 36.9, "max_lat": 41.1,
    "min_lon": -109.1, "max_lon": -102.0
}
OUTPUT_FILE = "sleeper_lightning.geojson"


def get_latest_mrms_rain_grid():
    """Fetches the latest 24h MRMS radar+gauge QPE grid (1km) from NOAA AWS."""
    base_url = "https://noaa-mrms-pds.s3.amazonaws.com"
    prefix = "CONUS/MultiSensor_QPE_24H_Pass2_00.00/"
    res = requests.get(f"{base_url}/?list-type=2&prefix={prefix}", timeout=30)
    root = ET.fromstring(res.text)

    keys = [elem.text for elem in root.findall(".//{http://s3.amazonaws.com/doc/2006-03-01/}Key") if elem.text.endswith(".grib2.gz")]
    if not keys:
        return None

    latest_key = sorted(keys)[-1]
    gz_bytes = requests.get(f"{base_url}/{latest_key}", timeout=60).content
    grib_bytes = gzip.decompress(gz_bytes)

    # Pure-Python GRIB2 simple packing unpacker (avoids heavy cfgrib/eccodes installs)
    # MRMS regular lat/lon grid: 20.005N to 54.995N (3500 rows), 230.005E to 299.995E (7000 cols), step 0.01 deg
    idx = grib_bytes.find(b"GRIB")
    pos = idx + 16
    ref_val, bin_scale, dec_scale, nbits = 0.0, 0, 0, 16
    raw_data = None

    while pos < len(grib_bytes) - 4:
        if grib_bytes[pos:pos+4] == b"7777":
            break
        sec_len = int.from_bytes(grib_bytes[pos:pos+4], "big")
        sec_num = grib_bytes[pos+4]
        sec_body = grib_bytes[pos:pos+sec_len]

        if sec_num == 5:  # Data Representation Section (Template 5.0 Simple Packing)
            import struct
            ref_val = struct.unpack(">f", sec_body[11:15])[0]
            bin_scale = int.from_bytes(sec_body[15:17], "big", signed=True)
            dec_scale = int.from_bytes(sec_body[17:19], "big", signed=True)
            nbits = sec_body[19]
        elif sec_num == 7:  # Data Section
            raw_data = sec_body[5:]
        pos += sec_len

    if raw_data is None or nbits != 16:
        return None

    packed = np.frombuffer(raw_data, dtype=">u2")
    rain_mm = (ref_val + packed * (2.0 ** bin_scale)) / (10.0 ** dec_scale)
    rain_mm = np.where(rain_mm < 0, 0.0, rain_mm)  # Mask -3 no-coverage codes
    return rain_mm.reshape((3500, 7000)) * 0.0393701  # Convert mm to inches


def sample_mrms_inches(rain_grid, lat, lon):
    """Samples 24h rain (inches) at a given lat/lon on the 0.01-deg MRMS grid."""
    if rain_grid is None:
        return None
    lon_360 = lon + 360.0 if lon < 0 else lon
    row = int(round((54.995 - lat) / 0.01))
    col = int(round((lon_360 - 230.005) / 0.01))
    if 0 <= row < 3500 and 0 <= col < 7000:
        return round(float(rain_grid[row, col]), 2)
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
        # Sample every 3rd 20-sec file (1-min cadence) to keep runtime under ~60 seconds
        all_keys.extend(keys[::3])

    return base_url, all_keys


def main():
    print("1. Fetching MRMS 24h precipitation grid...")
    rain_grid = get_latest_mrms_rain_grid()

    print(f"2. Listing GOES-18 GLM files for last {LOOKBACK_HOURS} hours...")
    base_url, keys = list_goes_glm_keys(LOOKBACK_HOURS)
    print(f"   Found {len(keys)} files to scan.")

    now = datetime.now(timezone.utc)
    features = []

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

                    # Parse file start timestamp from filename (_sYYYYDDDHHMMSSm)
                    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
                    file_start = datetime(int(m.group(1)), 1, 1, tzinfo=timezone.utc) + timedelta(
                        days=int(m.group(2)) - 1,
                        hours=int(m.group(3)),
                        minutes=int(m.group(4)),
                        seconds=int(m.group(5))
                    )

                    # Filter to Colorado bounding box + valid quality flag
                    mask = (
                        (dqf == 0) &
                        (lats >= CO_BOUNDS["min_lat"]) & (lats <= CO_BOUNDS["max_lat"]) &
                        (lons >= CO_BOUNDS["min_lon"]) & (lons <= CO_BOUNDS["max_lon"])
                    )

                    for i in np.where(mask)[0]:
                        duration_ms = round(float((t_last[i] - t_first[i]) * 1000.0), 1)
                        if duration_ms < MIN_DURATION_MS:
                            continue

                        lat = round(float(lats[i]), 4)
                        lon = round(float(lons[i]), 4)
                        rain_in = sample_mrms_inches(rain_grid, lat, lon)

                        # Skip if heavy rain fell at the strike location
                        if rain_in is not None and rain_in > 0.25:
                            continue

                        strike_dt = file_start + timedelta(seconds=float(t_first[i]))
                        age_hrs = round((now - strike_dt).total_seconds() / 3600.0, 1)
                        risk = "High (Dry + Long Duration)" if (rain_in is None or rain_in <= MAX_RAIN_INCHES) else "Moderate"

                        features.append({
                            "type": "Feature",
                            "geometry": {"type": "Point", "coordinates": [lon, lat]},
                            "properties": {
                                "Strike_Time_UTC": strike_dt.strftime("%Y-%m-%d %H:%M UTC"),
                                "Age_Hours": age_hrs,
                                "Duration_ms": duration_ms,
                                "Rain_24h_in": rain_in if rain_in is not None else -1,
                                "Sleeper_Risk": risk
                            }
                        })
            except Exception:
                continue

    geojson = {"type": "FeatureCollection", "features": features}
    with open(OUTPUT_FILE, "w") as f:
        json.dump(geojson, f)

    print(f"3. Done! Saved {len(features)} sleeper lightning points to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
