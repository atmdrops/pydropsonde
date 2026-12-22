platforms = "HALO"
path_to_instance_ids = "{platform}/Level_0"
path_to_l0_files = "{platform}/Level_0/{instance_id}"
path_to_l1_files = "{platform}/Level_1/{instance_id}"
l2_filename_template = "{platform}_{instance_id}_{id}_Level_2.nc"

l3_filename = "Level_3.nc"
l4_filename = "Level_4.nc"

dropsonde_vars = {
    "u_wind": {
        "rename_to": "u",
        "attributes": {
            "standard_name": "eastward_wind",
            "long_name": "u component of winds",
            "units": "m s-1",
        },
    },
    "v_wind": {
        "rename_to": "v",
        "attributes": {
            "standard_name": "northward_wind",
            "long_name": "v component of winds",
            "units": "m s-1",
        },
    },
    "w_wind": {
        "rename_to": "w",
        "attributes": {
            "standard_name": "upward_air_velocity",
            "long_name": "atmospheric vertical velocity",
            "units": "m s-1",
        },
    },
    "tdry": {
        "rename_to": "ta",
        "SIcalc": lambda x: x + 273.15,
        "attributes": {
            "standard_name": "air_temperature",
            "long_name": "air temperature",
            "units": "K",
        },
    },
    "pres": {
        "rename_to": "p",
        "SIcalc": lambda x: x * 100,
        "attributes": {
            "standard_name": "air_pressure",
            "long_name": "atmospheric pressure",
            "units": "Pa",
        },
    },
    "rh": {
        "SIcalc": lambda x: x / 100,
        "attributes": {
            "standard_name": "relative_humidity",
            "long_name": "relative humidity",
            "units": "1",
        },
    },
    "lat": {
        "attributes": {
            "standard_name": "latitude",
            "long_name": "latitude",
            "units": "degrees_north",
            "axis": "Y",
        },
    },
    "lon": {
        "attributes": {
            "standard_name": "longitude",
            "long_name": "longitude",
            "units": "degrees_east",
            "axis": "X",
        },
    },
    "time": {
        "attributes": {
            "standard_name": "time",
            "long_name": "time of recorded measurement",
            "axis": "T",
            "time_zone": "UTC",
        },
    },
    "gpsalt": {
        "attributes": {
            "standard_name": "altitude",
            "long_name": "gps reported altitude above MSL",
            "units": "m",
            "axis": "Z",
            "positive": "up",
        },
    },
    "alt": {
        "attributes": {
            "standard_name": "altitude",
            "long_name": "altitude above MSL",
            "units": "m",
            "axis": "Z",
            "positive": "up",
        },
    },
}


radiosonde_vars = {
    "RadioRxTimePk": {},
    "SoundingIdPk": {},
    "DataSrvTime": {},
    "PtuStatus": {},
    "WindInterpolated": {},
    "Pressure": {
        "rename_to": "p",
        "SIcalc": lambda x: x * 100,
        "attributes": {
            "standard_name": "air_pressure",
            "long_name": "atmospheric pressure",
            "units": "Pa",
        },
    },
    "Temperature": {
        "rename_to": "ta",
        "attributes": {
            "standard_name": "air_temperature",
            "long_name": "air temperature",
            "units": "K",
        },
    },
    "Humidity": {
        "rename_to": "rh",
        "SIcalc": lambda x: x / 100,
        "attributes": {
            "standard_name": "relative_humidity",
            "long_name": "relative humidity",
            "units": "1",
        },
    },
    "WindDir": {"rename_to": "wdir"},
    "WindSpeed": {"rename_to": "wspd"},
    "WindNorth": {
        "rename_to": "v",
        "attributes": {
            "standard_name": "northward_wind",
            "long_name": "v component of winds",
            "units": "m s-1",
        },
    },
    "WindEast": {
        "rename_to": "u",
        "attributes": {
            "standard_name": "eastward_wind",
            "long_name": "u component of winds",
            "units": "m s-1",
        },
    },
    "Height": {
        "rename_to": "alt",
        "attributes": {
            "standard_name": "altitude",
            "long_name": "altitude above MSL",
            "units": "m",
            "axis": "Z",
            "positive": "up",
        },
    },
    "GeometricHeight": {},
    "Latitude": {
        "rename_to": "lat",
        "attributes": {
            "standard_name": "latitude",
            "long_name": "latitude",
            "units": "degrees_north",
            "axis": "Y",
        },
    },
    "Longitude": {
        "rename_to": "lon",
        "attributes": {
            "standard_name": "longitude",
            "long_name": "longitude",
            "units": "degrees_east",
            "axis": "X",
        },
    },
    "Altitude": {"rename_to": "distance_alt"},
    "North": {"rename_to": "distance_north"},
    "East": {"rename_to": "distance_east"},
    "Up": {"rename_to": "distance_up"},
    "corr_alt": {
        "rename_to": "gpsalt",
        "attributes": {
            "standard_name": "altitude",
            "long_name": "gps reported altitude above MSL",
            "units": "m",
            "axis": "Z",
            "positive": "up",
        },
    },
    "Dropping": {},
}


radiosonde_meta = ["Frequency", "SerialNbr", "SondeTypeName"]

radiosonde_types = {
    "SoundingIdPk": str,
    "DataSrvTime": str,
    "PtuStatus": int,
    "WindInterpolated": bool,
    "Dropping": int,
}
overwrite = True
qc_variables = ["u", "v", "ta", "p", "rh"]

floater = dict(
    gpsalt_threshold=25,  # m, only look below this GPS altitude
    consecutive_time_steps=3,
    gpsalt_diff_threshold=1,  # m between time steps
    p_diff_threshold=100,  # Pa between time steps
)

sparsity = dict(
    variable_dict={"u": 4, "v": 4, "rh": 2, "ta": 2, "p": 2},
    timestep_frequency=4,
    sparsity_threshold=0.2,
)
extent = dict(
    extent_min=8000,
)

near_surface = dict(count_threshold=50, alt_bounds=[0, 1000])

sfc_physics = dict(
    min_vals={"rh": 0.3, "p": 100500, "ta": 293.15},
    max_vals={"rh": 1.2, "p": 103000, "ta": 310},
)

gps_valid = dict(std_factor=3)
alt_near_gpsalt = dict(diff_threshold=150)

altitude_source = {"gps_checks": ["gps_valid"], "preferred_alt": "gpsalt"}

interpolation = dict(
    interpolation_type="linear",
    altdim="altitude",
    time_dimension="time",
    interp_start=-5,
    interp_stop=25600,
    interp_step=10,
    max_gap_fill=50,
    p_log=True,
)
