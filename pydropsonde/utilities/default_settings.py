
platforms = "HALO"
path_to_instance_ids = "{platform}/Level_0"
path_to_l0_files = "{platform}/Level_0/{instance_id}"

l2_filename_template = "{platform}_{instance_id}_{id}_Level_2.nc"

l3_filename = "Level_3.nc"
l4_filename = "Level_4.nc"

radiosonde_vars = {
    "RadioRxTimePk": "RadioRxTimePk",
    "SoundingIdPk":"SoundingIdPk",
    "DataSrvTime" : "DataSrvTime" ,
    'PtuStatus': "PtuStatus",
    "WindInterpolated": "WindInterpolated",
    "Pressure": "p",
    'Temperature': "ta",
    "Humidity": "rh",
    "WindDir": "wdir",
    "WindSpeed": "wspd",
    "WindNorth": "v",
    "WindEast": "u",
    "Height": "altitude",
    'Latitude': "lat",
    "Longitude": "lon",
    "North":"north",
     "East":"east",
     "Up": "up",
     "Altitude":"station_altitude",
     "Dropping":"drop",
}

radiosonde_meta = ["Frequency",
    "SerialNbr",'SondeTypeName']

radiosonde_types = {
    "SoundingIdPk": str,
    "DataSrvTime":str,
    "PtuStatus":int,
    "WindInterpolated":bool,
    "Dropping":int,
}

radiosonde_units = {
    "Temperature" : "K",
    'Pressure': "hPa",
    "Humidity": "%",
    "WindSpeed": "m/s",
    "WindDir": "degrees",
}