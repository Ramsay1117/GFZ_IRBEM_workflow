# get satellites position from TIPSOD
# written by I. Michaelis, Jan 2020
import datetime as dt
import os
from get_realtime_tipsod import get_realtime_tipsod

in_data = {
    'start_time': dt.datetime(2025, 5, 28, 0, 0, 0),
    'stop_time': dt.datetime(2025, 5, 28, 1, 0, 0),
    'sat': 'swarma',
    'coords': 'GEO',
    'output': {
        'DIST_UNIT': 'RE',
        'GEO': ['X', 'Y', 'Z', 'LAT', 'LON']
    }
}

df = get_realtime_tipsod(in_data)

print(df.head())
import datetime as dt
import numpy as np
import shutil
import re
try:
	from get_realtime_tipsod import get_realtime_tipsod as tipsod
except ImportError:
	from get_realtime_tipsod import get_realtime_tipsod as tipsod
	import datetime as dt


in_data = {
    'start_time': dt.datetime(2025, 5, 28, 0, 0, 0),
    'stop_time': dt.datetime(2025, 5, 28, 1, 0, 0),
    'sat': 'swarma',
    'coords': 'GEO',
    'output': {
        'DIST_UNIT': 'RE',
        'GEO': ['X', 'Y', 'Z', 'LAT', 'LON']
    }
}

df = get_realtime_tipsod(in_data)

print(df.head())

import pandas as PD
from scipy.io import savemat
import sys
sys.path.append(os.path.dirname(__file__))  # ensures same directory is on import path

import get_realtime_tipsod as tipsod

def datetime2matlabdn(dtime):
   mdn = dtime + dt.timedelta(days = 366)
   frac_seconds = (dtime-dt.datetime(dtime.year,dtime.month,dtime.day,0,0,0)).seconds / (24.0 * 60.0 * 60.0)
   frac_microseconds = dtime.microsecond / (24.0 * 60.0 * 60.0 * 1000000.0)
   return mdn.toordinal() + frac_seconds + frac_microseconds

today=dt.datetime(2021,6,13)
#sats=['goes16','arase']
sats=['goes16','arase','metop1b','metop2a','metopc','noaa15','noaa18','noaa19','goes17']
for sat in sats:
	# define input path
	path_realtime=os.environ['RT_SATELLITE_DATA_DIR_POS']+sat+'/'
	print('Process {0:s} on {1:s}'.format(sat,today.isoformat()))
	out_path='{0:s}{1:04d}/{2:02d}/'.format(path_realtime,today.year,today.month)
	out_filename_txt='{0:s}{1:s}-position-{2:8}.txt'.format(out_path,sat,today.strftime('%Y%m%d'))
	out_filename_mat='{0:s}{1:s}-position-{2:8}.mat'.format(out_path,sat,today.strftime('%Y%m%d'))
	try:
		os.makedirs(out_path)
	except OSError:
		print ("Creation of the directory %s failed" % out_path)

	# if not os.path.exists(out_filename_txt):
	in_data={}
	in_data['start_time']=dt.datetime(today.year,today.month,today.day,0,0,0)
	in_data['stop_time']=dt.datetime(today.year,today.month,today.day+1,0,0,0)
	in_data['sat']=sat
	in_data['coords']='GEO'
	in_data['output']={}
	in_data['output']['DIST_UNIT']='RE'
	in_data['output']['GEO']={}
	in_data['output']['GEO']=['X','Y','Z','LAT','LON']
	in_data['output']['GSE']={}
	in_data['output']['GSE']=['X','Y','Z','LAT','LON']
	in_data['output']['GSM']={}
	in_data['output']['GSM']=['X','Y','Z','LAT','LON']
	d=tipsod.get_realtime_tipsod(in_data)
	if d.shape[0]>0:
		d.columns=[ \
				'GEO_x_RE','GEO_y_RE','GEO_z_RE','GEO_lat_deg','GEO_lon_deg', \
				'GSE_x_RE','GSE_y_RE','GSE_z_RE','GSE_lat_deg','GSE_lon_deg', \
				'GSM_x_RE','GSM_y_RE','GSM_z_RE','GSM_lat_deg','GSM_lon_deg' \
		]
		header=[ \
				'GEO_x_RE','GEO_y_RE','GEO_z_RE','GEO_lat_deg','GEO_lon_deg', \
				'GSE_x_RE','GSE_y_RE','GSE_z_RE','GSE_lat_deg','GSE_lon_deg', \
				'GSM_x_RE','GSM_y_RE','GSM_z_RE','GSM_lat_deg','GSM_lon_deg' \
		]
		d_mat=d.copy()
		d_mat['Datetime']=np.array([datetime2matlabdn(x) for x in PD.to_datetime(d.index)])
		d.to_csv(out_filename_txt,sep='\t',index_label='Datetime')
		savemat(out_filename_mat, d_mat.to_dict('list'))
	else:
		print('No position data available')





