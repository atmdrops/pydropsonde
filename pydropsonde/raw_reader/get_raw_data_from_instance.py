# %%

import xarray as xr
from pathlib import Path
import warnings
import pydropsonde.utilities.default_settings as default
import pydropsonde.raw_reader.get_dropsonde_raw_info as dropinfo
import pydropsonde.raw_reader.get_mw41_raw_info as mwxinfo
import pydropsonde.utilities.writers as writers


def get_instance_ids(platform, config):
    instance_path = config["paths"]["base"] / Path(
        config["paths"]
        .get("path_to_instance_ids", default.path_to_instance_ids)
        .format(platform=platform)
    )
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
        l0_paths.extend(
            [
                base
                / Path(
                    l0_path_template.format(platform=platform, instance_id=instance_id)
                )
                for instance_id in instance_ids
            ]
        )
    return l0_paths


def l1_cleanup(ds, config_key, config, default_dict):
    rename_dict = config.get(config_key, default_dict)
    for key, item in rename_dict.items():
        try:
            ds = ds.assign(
                {
                    item.get("rename_to", key): (
                        ds[key].dims,
                        item.get("SIcalc", lambda x: x)(ds[key].values),
                        item.get("attributes", {}),
                    )
                }
            )
            if item.get("rename_to", key) != key:
                ds = ds.drop_vars(key)
        except KeyError:
            continue
    return ds


def get_dropsonde_l1(config):
    l0paths = get_l0_paths(config)
    adfiles = dropinfo.get_dropsonde_adfiles_from_l0(l0paths)
    l1data = []
    for afile, dfile in adfiles:
        postaspenfile = dropinfo.run_aspen(
            dfile=dfile, is_minisonde=(dropinfo.get_sonde_rev_from_afile(afile) == "N1")
        )
        try:
            ds = xr.open_dataset(postaspenfile)
        except ValueError:
            warnings.warn(f"No valid L1 file: {postaspenfile}")
        except OSError:
            warnings.warn(
                f"Empty l1 file. This might be fixed using the ASPEN software manually for {dfile}"
            )
        else:
            alt, lat, lon = dropinfo.get_spatial_coordinates_at_launch_from_afile(afile)
            ds.attrs["launch_detect"] = dropinfo.check_launch_detect_in_afile(afile)
            ds.attrs["dfilename"] = str(dfile)
            ds = ds.assign(
                launch_altitude=(
                    [],
                    alt,
                    {"units": "m", "long_name": "aircraft altitude at launch"},
                ),
                vaisala_serial_id=(
                    [],
                    ds.attrs.get(
                        "SondeId", ds.attrs["SoundingDescription"].split(" ")[1]
                    ),
                    {"long_name": "Vaisala serial number of the sonde"},
                ),
                launch_lat=(
                    [],
                    lat,
                    {
                        "units": "degrees_north",
                        "long_name": "aircraft latitude at launch",
                        "standard_name": "deployment_latitude",
                    },
                ),
                launch_lon=(
                    [],
                    lon,
                    {
                        "units": "degrees_east",
                        "long_name": "aircraft longitude at launch",
                        "standard_name": "deployment_longitude",
                    },
                ),
                launch_time=(
                    [],
                    dropinfo.get_launch_time_from_afile(afile),
                    {"long_name": "dropsonde launch time", "time_zone": "UTC"},
                ),
                sonde_id=(
                    [],
                    dropinfo.sonde_hash(dfile),
                    {
                        "descripion": "unique sonde ID",
                        "long_name": "sonde identifier",
                        "cf_role": "profile_id",
                    },
                ),
                descent_flag=(
                    [],
                    2,
                    {
                        "long_name": "drop indicator",
                        "description": "0 : up, 1 : down, 2: dropsonde",
                    },
                ),
            )
            l1data.append(
                ds.pipe(l1_cleanup, "dropsonde_vars", config, default.dropsonde_vars)
            )
    return l1data


def get_mw41_l1(config):
    l0paths = get_l0_paths(config)
    mwxfiles = mwxinfo.get_mwx_files_from_path(l0paths)
    l1data = []
    for mwxfile in mwxfiles:
        filename = mwxfile.stem
        dir = Path(
            config["paths"].get(
                "path_to_l1_files",
                str(mwxfile.parent).replace("Level_0", "Level_1"),
            )
        )
        if (dir / (filename + "_0.zarr")).exists() & (
            not config.get("overwrite", default.overwrite)
        ):
            l1data.append(xr.open_dataset(dir / (filename + "_0.zarr")))
            try:
                l1data.append(xr.open_dataset(dir / (filename + "_1.zarr")))
            except FileNotFoundError:
                warnings.warn(
                    f"{dir / (filename + '_1.zarr')} does not exist, probably no descending profile"
                )
        else:
            profiles = mwxinfo.open_mw41(mwxfile, config)
            if profiles is None:
                continue
            dsup, dsdown = profiles
            dsup = dsup.pipe(
                l1_cleanup, "radiosonde_vars", config, default.radiosonde_vars
            )

            l1data.append(dsup)
            if dsdown is not None:
                dsdown = dsdown.pipe(
                    l1_cleanup, "radiosonde_vars", config, default.radiosonde_vars
                )
                l1data.append(dsdown)
                writers.write_ds(
                    dsdown,
                    dir=dir,
                    filename=filename + "_1.zarr",
                    object_dims=(),
                    alt_dim="time",
                )

            writers.write_ds(
                dsup,
                dir=dir,
                filename=filename + "_0.zarr",
                object_dims=(),
                alt_dim="time",
            )
    return l1data
