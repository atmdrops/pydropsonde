#%%
import pandas as pd
import numpy as np
import xarray as xr
import datetime 
import warnings
import os
import glob
import tempfile
from pathlib import Path
import pydropsonde.utilities.default_settings as default
from pydropsonde.utilities.rawreader import read_xml, decompress

def get_sounding_metadata(file, config):
    itemlist = read_xml(file, False)
    sounding_meta_dict = {}
    keys = config.get("radiosonde", {}).get("radiosonde_meta", default.radiosonde_meta)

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
    keys = config.get("radiosonde", {}).get("radiosonde_vars", default.radiosonde_vars.keys())
    sounding_dict = {}
    try:
        for i, item in enumerate(itemlist):
            level_dict = {}
            for var in keys:
                level_dict[var] = item.attributes[var].value
            sounding_dict[i] = level_dict
    except KeyError:
        warnings.warn(f"Key {var} not found.")
    pd_snd = pd.DataFrame.from_dict(sounding_dict, orient="index")
    types = {c: float for c in pd_snd.columns}
    types.update(config.get("radiosondes", {}).get("radiosonde_types", default.radiosonde_types))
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

def add_units(ds, config):
    units = config.get("radiosonde", {}).get("radiosonde_units", default.radiosonde_units)
    for key, value in units.items():
        ds = ds.assign(
            {key : (ds[key].dims, ds[key].values, {"units":value})}
        )
    return ds

def get_time(radiotime, begin_time_dt, launch_time):
    return begin_time_dt + datetime.timedelta(seconds=float(radiotime) - float(launch_time))

def l1_cleanup(ds, dropval):
    assert len(np.unique(ds.SoundingIdPk)) == 1
    sonde_id =ds.SoundingIdPk[0]
    return (ds.swap_dims({"index":"time"})
            .drop_vars(["index", "RadioRxTimePk", "SoundingIdPk"])
            .dropna(dim="time", subset=["drop"])
            .assign(sonde_id=sonde_id +"_" + str(dropval), drop=dropval)
    )


def open_mw41(path, config):
    tmpdir_obj = tempfile.TemporaryDirectory()
    decompressed_files = np.array(decompress(path, Path(tmpdir_obj.name)))
    a1, sync_filename = check_availability(
                    decompressed_files, "SynchronizedSoundingData.xml", True
                )
    a2, snd_filename = check_availability(
                    decompressed_files, "Soundings.xml", True
                )
    a3, radio_filename = check_availability(
                    decompressed_files, "Radiosondes.xml", True
                )
    if np.any([not a1, not a2, not a3]):
        warnings.warning(f"No sounding data found in {path}. Skipped")
        return None
    itemlist = read_xml(snd_filename)
    for item in itemlist:
        begin_time = item.attributes["BeginTime"].value
        launch_time = item.attributes["LaunchTime"].value
    begin_time_dt = datetime.datetime.strptime(begin_time, "%Y-%m-%dT%H:%M:%S.%f")

    
    dssound = get_sounding_profile(sync_filename, config)
    sounding_meta_dict = get_sounding_metadata(
                    radio_filename, config
                )
    sounding_meta_dict["source"] = str(path)
    dssound = dssound.assign(
        time = xr.apply_ufunc(
            get_time,
            dssound.RadioRxTimePk,
            begin_time_dt,
            launch_time,
            vectorize=True
        )
    )
    
    dssound = dssound.assign_attrs(sounding_meta_dict).rename(
        config.get("radiosonde", {}).get("radiosonde_vars", default.radiosonde_vars)
    )
    return dssound.where(dssound["drop"]==0, drop=True).pipe(l1_cleanup, 0), dssound.where(dssound["drop"]==1, drop=True).pipe(l1_cleanup, 1)


def get_wmx_files_from_path(l0paths, config):
    files = []
    for l0path in l0paths:
        files.extend([
                Path(fname)
                for fname in glob.glob(os.path.join(l0path, "*.wmx"))
                  ])
    return files
