from skyfield.api import load, EarthSatellite
import numpy as np
from datetime import datetime, timedelta

# --- Setup ---
satellite_name = "GOES 13"
start_time = datetime(2024, 4, 23, 0, 0)
end_time = start_time + timedelta(hours=24)
minutes_interval = 10  # resolution

# --- Load TLEs from Celestrak ---
stations_url = stations_url = 'https://celestrak.com/NORAD/elements/gp.php?GROUP=goes&FORMAT=tle'
satellites = load.tle_file(stations_url)
sat = next(s for s in satellites if satellite_name in s.name)
# --- Check if satellite was found ---
if sat is None:
    raise ValueError(f"Satellite '{satellite_name}' not found in TLE data.")

# --- Time range setup ---
ts = load.timescale()
times = ts.utc(start_time.year, start_time.month, start_time.day,
               range(0, 24 * 60, minutes_interval))

# --- Calculate positions ---
geocentric = sat.at(times)
subpoint = geocentric.subpoint()
positions = np.vstack((subpoint.longitude.degrees,
                       subpoint.latitude.degrees,
                       subpoint.elevation.km)).T

# --- Timestamps ---
timestamps = np.array([t.utc_datetime().timestamp() for t in times])

# --- Save ---
np.savez(f"{satellite_name.replace(' ', '_')}_2024-04-23.npz",
         positions=positions, times=timestamps)

print("✅ Saved satellite positions using Skyfield.")