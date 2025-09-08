from zeep import Client
import numpy as np
from datetime import datetime, timedelta

# ✅ Corrected SSCWeb WSDL endpoint
wsdl_url = "https://sscweb.gsfc.nasa.gov/WS/sscr/2/SSCRService?wsdl"
client = Client(wsdl=wsdl_url)

# Time and satellite
satellite = "goes13"
start_time = datetime(2024, 4, 23, 0, 0)
end_time = start_time + timedelta(hours=24)

# Convert to string format
start_str = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
end_str = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

# Build request
request = {
    "Request": {
        "ObservatoryInputs": [{"Id": satellite}],
        "TimeInterval": {"Start": start_str, "End": end_str},
        "OutputOptions": {
            "CoordinateSystem": "GEO",
            "ResolutionFilter": {"min": 600}
        }
    }
}

# Fetch data
response = client.service.getLocations(**request)

# Extract position data
obs_data = response['Data'][0]['Coordinates']
positions = np.array([[p['X'], p['Y'], p['Z']] for p in obs_data])
timestamps = np.linspace(start_time.timestamp(), end_time.timestamp(), len(positions))

# Save
np.savez("goes13_2024-04-23.npz", positions=positions, times=timestamps)
print("✅ Saved goes13_2024-04-23.npz")