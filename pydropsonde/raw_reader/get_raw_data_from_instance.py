
#%%
from logging import warning
from webbrowser import get

import xarray as xr
import numpy as np
from pathlib import Path
import yaml
import warnings
import pydropsonde.utilities.default_settings as default
import pydropsonde.raw_reader.get_dropsonde_raw_info as dropinfo
import pydropsonde.raw_reader.get_mw41_raw_info as wmxinfo

def get_instance_ids(platform, config):
    instance_path = config["paths"]["base"] / Path(config["paths"].get("path_to_instance_ids", default.path_to_instance_ids).format(platform=platform))
    instances = [d.name for d in instance_path.iterdir() if d.is_dir()]
    if len(instances) > 0:
        return instances
    else:
        return [""]
        

def get_l0_paths(config):
    base = Path(config["paths"]["base"])
    platforms = config["paths"].get("platforms", default.platforms).split(",")
    l0_path_template = config["paths"].get("path_to_l0_files", default.path_to_l0_files)
    l0_paths = []
    for platform in platforms:
        instance_ids = get_instance_ids(platform, config)
        l0_paths.extend([base / Path(l0_path_template.format(platform=platform, instance_id=instance_id)) for instance_id in instance_ids])
    return l0_paths


def get_dropsonde_l1(config):
    l0paths = get_l0_paths(config)
    adfiles = dropinfo.get_dropsonde_adfiles_from_l0(l0paths)
    l1data = []
    for (afile, dfile) in adfiles:
        postaspenfile = dropinfo.run_aspen(dfile=dfile, is_minisonde=(dropinfo.get_sonde_rev_from_afile == "N1"))
        try:
            ds = xr.open_dataset(postaspenfile)
        except ValueError:
            warning.warn(f"No valid L1 file: {postaspenfile}")
        except OSError:
            warnings.warn(
                                f"Empty l1 file. This might be fixed using the ASPEN software manually for {dfile}"
                            )
        else:
            alt, lat, lon = dropinfo.get_spatial_coordinates_at_launch_from_afile(afile)
            ds.attrs["launch_detect"] = dropinfo.check_launch_detect_in_afile(afile)
            ds.attrs["dfilename"] = str(dfile)
            ds = ds.assign(
                    launch_altitude = alt,
                    launch_lat = lat,
                    launch_lon = lon,
                    launch_time = dropinfo.get_launch_time_from_afile(afile),
                    sonde_id = dropinfo.sonde_hash(dfile),
                    vaisala_serial_id = ds.attrs.get("SondeId", 
                                                     ds.attrs["SoundingDescription"].split(" ")[1])
                )
            l1data.append(ds)
        return l1data

def get_mw41_l1(config):
    l0paths = get_l0_paths(config)
    wmxfiles= wmxinfo.get_wmx_files_from_path(l0paths, config)
    l1data = []
    for wmxfile in wmxfiles:
        dsup, dsdown = wmxinfo.open_mw41(wmxfile, config)
        l1data.append(dsup)
        l1data.append(dsdown)
    return l1data