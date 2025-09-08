import sys
sys.path.insert(0, '/Users/ramsay/IRBEM/python')

from IRBEM.IRBEM import MagFields
from datetime import datetime
import numpy as np

model = MagFields()
import numpy as np

maginput = {
    "Kp": np.array([2]),
    "Dst": np.array([-10]),
    "Pdyn": np.array([2.5]),
    "ByIMF": np.array([0.0]),
    "BzIMF": np.array([-5.0]),
    "E": np.array([1.0]),       # 1 MeV
    "alpha": np.array([90.0])   # equatorial pitch angle
}


X = {
    "coord_system": "GSM",
    "datetime": datetime(2020, 5, 14, 12, 0, 0),
    "x1": 6.6,
    "x2": 3.3,
    "x3": 2.2
}

maginput = {
    "Kp": np.array([2])  # Correct format: numpy array
}

lstar_result = model.make_lstar(X, maginput)
print("L* =", lstar_result)
