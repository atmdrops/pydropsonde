# %%
import pandas as pd
import numpy as np
import xarray as xr
import datetime
import warnings
import os
import glob
import tempfile
import pyproj
from pathlib import Path
import pydropsonde.utilities.default_settings as default
from pydropsonde.utilities.rawreader import read_xml, decompress


def get_sounding_metadata(file, config):
    itemlist = read_xml(file, False)
    sounding_meta_dict = {}
    keys = config.get("radiosonde_meta", default.radiosonde_meta)

    for i, item in enumerate(itemlist):
        assert i == 0, (
            "further entries were found, meaning soundings meta data could be mixed up"
        )
        for var in keys:
            try:
                sounding_meta_dict[var] = item.attributes[var].value
            except KeyError:
                warnings.warn(
                    f"Attribute {var} could not found and is assumed to be RS41-SGP",
                )
                sounding_meta_dict[var] = "RS41-SGP"
    return sounding_meta_dict


def get_sounding_profile(file, config):
    """
    Get sounding profile from provided xml file

    Input
    -----
    file : str
        XML file containing sounding data e.g.
        SynchronizedSoundingData.xml
    keys : list
        list of variables to look for

    Returns
    -------
    pd_snd : pandas.DataFrame
        sounding profile
    """
    itemlist = read_xml(file)
    keys = config.get("radiosonde_vars", default.radiosonde_vars.keys())
    sounding_dict = {}
    for i, item in enumerate(itemlist):
        level_dict = {}
        for var in keys:
            try:
                level_dict[var] = item.attributes[var].value
            except KeyError:
                if var != "corr_alt":
                    warnings.warn(f"Key {var} not found.")
            sounding_dict[i] = level_dict
    pd_snd = pd.DataFrame.from_dict(sounding_dict, orient="index")
    if "WindInterpolated" in pd_snd:
        pd_snd = pd_snd.assign(WindInterpolated=pd_snd["WindInterpolated"] == "True")
    types = {c: float for c in pd_snd.columns}
    types.update(config.get("radiosonde_types", default.radiosonde_types))
    pd_snd = pd_snd.astype(types)

    # Set missing values to NaN
    pd_snd = pd_snd.replace(-32768, np.nan)
    return xr.Dataset.from_dataframe(pd_snd)


def check_availability(decomp_files, file, return_name=False):
    """
    Check whether xml file exist in decompressed
    file list

    Returns
    -------
    avail : bool
        Availability of file
    filename : str (optional)
        Full filename of requested file
    """
    basenames = [os.path.basename(decomp_file) for decomp_file in decomp_files]

    # Availability
    availability_mask = np.isin(basenames, file)

    if np.sum(availability_mask) > 0:
        avail = True
    else:
        avail = False

    if return_name:
        if avail:
            idx = np.where(availability_mask)[0][0]
            fullname = decomp_files[idx]
        else:
            fullname = None
        return avail, fullname
    else:
        return avail


def get_time(radiotime, begin_time_dt, launch_time):
    return begin_time_dt + datetime.timedelta(
        seconds=float(radiotime) - float(launch_time)
    )


def l1_mw_cleanup(ds, dropval, vaisala_serial_id, launch_lat, launch_lon, launch_time):
    assert len(np.unique(ds.SoundingIdPk)) == 1
    sonde_id = ds.SoundingIdPk[0].values
    return (
        ds.swap_dims({"index": "time"})
        .dropna(dim="time", subset=["Dropping"])
        .assign(
            sonde_id=(
                [],
                sonde_id + "_" + str(dropval),
                {
                    "descripion": "unique sonde ID",
                    "long_name": "sonde identifier",
                    "cf_role": "profile_id",
                },
            ),
            vaisala_serial_id=(
                [],
                vaisala_serial_id,
                {"long_name": "Vaisala serial number of the sonde"},
            ),
            launch_lat=(
                [],
                launch_lat,
                {
                    "units": "degrees_north",
                    "long_name": "station latitude at launch",
                    "standard_name": "deployment_latitude",
                },
            ),
            launch_lon=(
                [],
                launch_lon,
                {
                    "units": "degrees_east",
                    "long_name": "station longitude at launch",
                    "standard_name": "deployment_longitude",
                },
            ),
            launch_time=(
                [],
                launch_time,
                {"long_name": "radiosonde launch time", "time_zone": "UTC"},
            ),
            descent_flag=(
                [],
                dropval,
                {
                    "long_name": "drop indicator",
                    "description": "0 : up, 1 : down, 2: dropsonde",
                },
            ),
        )
        .drop_vars(["index", "RadioRxTimePk", "SoundingIdPk"])
    )


def get_launch_position(gps_filename, launch_time):
    rows = [
        (
            float(it.attributes["RadioRxTimePk"].value),
            float(it.attributes["Wgs84Latitude"].value),
            float(it.attributes["Wgs84Longitude"].value),
        )
        for it in read_xml(gps_filename)
    ]
    t, lat, lon = np.array(rows).T
    i = np.argmin(np.abs(t - float(launch_time)))
    return lat[i], lon[i]


def get_down_position(ds):
    if ds.sizes["index"] == 0:
        return None
    return ds.Latitude[0].values, ds.Longitude[0].values, ds.time[0].values


def open_mw41(path, config):
    tmpdir_obj = tempfile.TemporaryDirectory()
    decompressed_files = np.array(decompress(path, Path(tmpdir_obj.name)))
    a1, sync_filename = check_availability(
        decompressed_files, "SynchronizedSoundingData.xml", True
    )
    a2, snd_filename = check_availability(decompressed_files, "Soundings.xml", True)
    a3, radio_filename = check_availability(decompressed_files, "Radiosondes.xml", True)
    a4, gps_filename = check_availability(decompressed_files, "GpsResults.xml", True)
    if np.any([not a1, not a2, not a3]):
        warnings.warn(f"No sounding data found in {path}. Skipped")
        return None
    itemlist = read_xml(snd_filename)
    for item in itemlist:
        begin_time = item.attributes["BeginTime"].value
        launch_time = item.attributes["LaunchTime"].value
    begin_time_dt = datetime.datetime.strptime(begin_time, "%Y-%m-%dT%H:%M:%S.%f")
    launch_lat, launch_lon = (
        get_launch_position(gps_filename, launch_time) if a4 else (np.nan, np.nan)
    )

    dssound = get_sounding_profile(sync_filename, config)
    sounding_meta_dict = get_sounding_metadata(radio_filename, config)
    sounding_meta_dict["source"] = str(path)
    pyproj.network.set_network_enabled(True)
    t = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+5773", always_xy=True)
    _, _, h_msl = t.transform(dssound.Longitude, dssound.Latitude, dssound.Altitude)
    has_gps = dssound.Altitude.notnull().values
    if has_gps.any() and not np.isfinite(h_msl[has_gps]).any():
        raise RuntimeError(
            f"Could not calculate gpsalt for {path}: PROJ cannot load the geoid grid. "
            "Check the internet connection to cdn.proj.org"
        )
    h_msl = np.where(np.isfinite(h_msl), h_msl, np.nan)

    dssound = dssound.assign(
        time=xr.apply_ufunc(
            get_time, dssound.RadioRxTimePk, begin_time_dt, launch_time, vectorize=True
        ),
        corr_alt=(dssound.Altitude.dims, h_msl),
    ).drop_vars("Altitude")

    up = dssound.where(dssound["Dropping"] == 0, drop=True).pipe(
        l1_mw_cleanup,
        0,
        sounding_meta_dict["SerialNbr"],
        launch_lat,
        launch_lon,
        begin_time_dt,
    )
    down = dssound.where(dssound["Dropping"] == 1, drop=True)
    down_pos = get_down_position(down)
    if down_pos is None:
        warnings.warn(f"No descent data in {path}; only ascent returned.")
        return up, None
    lat, lon, down_launch_time = down_pos
    return up, down.pipe(
        l1_mw_cleanup, 1, sounding_meta_dict["SerialNbr"], lat, lon, down_launch_time
    )


def get_mwx_files_from_path(l0paths):
    files = []
    for l0path in l0paths:
        files.extend(
            [Path(fname) for fname in glob.glob(os.path.join(l0path, "*.mwx"))]
        )
    return files
