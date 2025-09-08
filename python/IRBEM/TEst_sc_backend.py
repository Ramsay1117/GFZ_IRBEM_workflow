from IRBEM import MagFields
import numpy as np

model = MagFields(kext="T04", options=[0,0,0,0,0], verbose=True)
fl = model.trace_field_line([2, 0, 0], [2024, 5, 1, 12, 0, 0], sysaxes="SM", maginput={"Kp": 0})
print(fl)