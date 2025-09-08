import numpy as np
from scipy.io import savemat
import datetime as dt

def datetime2matlabdn(dtobj):
    """Convert timezone-aware datetime to MATLAB datenum."""
    midnight = dt.datetime(dtobj.year, dtobj.month, dtobj.day, tzinfo=dt.timezone.utc)
    frac = (dtobj - midnight).total_seconds() / 86400.0
    mdn = dtobj + dt.timedelta(days=366)
    return mdn.toordinal() + frac

# Load saved .npz from Skyfield
data = np.load("GOES_13_2024-04-23.npz")
positions = data["positions"]  # (lon, lat, alt_km)
timestamps = data["times"]     # Unix timestamps

# Convert timestamps to datetime and MATLAB datenum
datetimes = [dt.datetime.fromtimestamp(ts, dt.timezone.utc) for ts in timestamps]
matlab_times = np.array([datetime2matlabdn(d) for d in datetimes])

# Convert lon/lat/alt to X/Y/Z in GEO RE units (approximate!)
# Earth radius (mean) ~6371 km
RE = 6371.0
lons, lats, alts = positions.T
r = (alts + RE) / RE
lats_rad = np.radians(lats)
lons_rad = np.radians(lons)
x = r * np.cos(lats_rad) * np.cos(lons_rad)
y = r * np.cos(lats_rad) * np.sin(lons_rad)
z = r * np.sin(lats_rad)

# Save to .mat
out_data = {
    "Datetime": matlab_times,
    "GEO_x_RE": x,
    "GEO_y_RE": y,
    "GEO_z_RE": z,
    "GEO_lat_deg": lats,
    "GEO_lon_deg": lons,
}
savemat("GOES_13_2024-04-23.mat", out_data)
print("✅ Converted to IRBEM-compatible .mat file")