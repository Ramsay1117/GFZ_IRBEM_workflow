#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import scipy.io as sio


def mat_datenum_to_datetime(arr):
    """Convert MATLAB datenum array → list[datetime(UTC)].
    Uses the standard formula: datetime.fromordinal(int(dn))
    + timedelta(days=dn%1) - timedelta(days=366).
    Skips NaN/inf and guards invalid ordinals.
    """
    if arr is None:
        return []
    a = np.asarray(arr, dtype=float).ravel()
    out = []
    for dn in a:
        if not np.isfinite(dn):
            continue
        try:
            days = int(dn)
            frac = float(dn) - days
            # fromordinal(1) == 0001-01-01; MATLAB's day 1 is 0000-01-01, hence -366 days
            dt = datetime.fromordinal(days) + timedelta(days=frac) - timedelta(days=366)
            out.append(dt.replace(tzinfo=timezone.utc))
        except Exception:
            # ignore out-of-range ordinals
            pass
    return out


def try_parse_times(d):
    """Return (name, list[datetime]) for the first time-like key found.
    Checks 'times', then 'timesd', then 'utc'.
    - 'times' / 'timesd' are usually MATLAB datenums.
    - 'utc' may be char array, cellstr, or datenum; we try all.
    """
    # 1) times
    if "times" in d:
        return "times", mat_datenum_to_datetime(d["times"]) 
    # 2) timesd
    if "timesd" in d:
        return "timesd", mat_datenum_to_datetime(d["timesd"]) 
    # 3) utc
    if "utc" in d:
        utc = d["utc"]
        # Try strings
        try:
            # MATLAB may store as char matrix; join columns for each row
            arr = np.array(utc)
            if arr.dtype.kind in {"U", "S"}:  # numpy string types
                s_list = ["".join(row).strip() for row in arr]
                out = []
                for s in s_list:
                    s = s.replace("T", " ").replace("Z", "")
                    try:
                        out.append(datetime.fromisoformat(s).replace(tzinfo=timezone.utc))
                    except Exception:
                        pass
                if out:
                    return "utc", out
        except Exception:
            pass
        # Fallback: treat as datenum
        try:
            return "utc", mat_datenum_to_datetime(utc)
        except Exception:
            pass
    return None, []


def main(argv=None):
    p = argparse.ArgumentParser(description="Inspect VERB-4D forecast .mat timestamps and metadata")
    p.add_argument("mat_path", nargs="?", default="/Users/ramsay/Downloads/Forecast_mean_ensemble_E_1_MeV_PA_50_UTC_latest.mat",
                   help="Path to .mat file (default: %(default)s)")
    args = p.parse_args(argv)

    mat_path = Path(args.mat_path).expanduser()
    if not mat_path.exists():
        print(f"❌ File not found: {mat_path}")
        return 2

    data = sio.loadmat(mat_path.as_posix())
    # Compact keys print (exclude private ones starting with __)
    keys = [k for k in data.keys() if not k.startswith("__")]
    print("Keys:", keys)

    # Time axis
    k, times = try_parse_times(data)
    if times:
        times = sorted(times)
        print(f"⏱ Found {len(times)} timestamps in '{k}'")
        print("First:", times[0])
        print("Last :", times[-1])
        # If it looks like hourly cadence, show duration
        if len(times) >= 2:
            dt = (times[1] - times[0]).total_seconds()
            print(f"Cadence ≈ {dt/3600.0:.2f} h (from first 2 samples)")
    else:
        print("⚠️ No recognizable time axis ('times'/'timesd'/'utc') found or it is empty.")

    # Optional: quick metadata peek
    for meta_key in ("energy", "pa", "L_T89", "L_T89d", "rb_index"):
        if meta_key in data:
            arr = np.asarray(data[meta_key]).squeeze()
            try:
                shape = tuple(arr.shape)
                vmin = float(np.nanmin(arr)) if arr.size else np.nan
                vmax = float(np.nanmax(arr)) if arr.size else np.nan
                print(f"info[{meta_key}]: shape={shape} min={vmin} max={vmax}")
            except Exception:
                print(f"info[{meta_key}]: type={type(arr)} shape={getattr(arr, 'shape', '?')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())