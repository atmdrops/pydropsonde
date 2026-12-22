import numpy as np
import xarray as xr
from datetime import datetime, timezone


def add_ancillary_var(ds, variable, anc_name):
    """
    add ancillary variable to xarray dataset variable
    """
    var_attrs = ds[variable].attrs
    if "ancillary_variables" in var_attrs.keys():
        anc = var_attrs["ancillary_variables"] + f" {anc_name}"
    else:
        anc = "" + f"{anc_name}"
    var_attrs.update({"ancillary_variables": anc})
    ds = ds.assign(
        {
            f"{variable}": (
                ds[variable].dims,
                ds[variable].values,
                var_attrs,
            )
        }
    )
    return ds


def remove_above_alt(ds, variables, alt_dim, maxalt):
    return ds.assign(
        {
            var: (
                ds[var].dims,
                xr.where(
                    (ds[alt_dim] < maxalt) | (np.isnan(ds[alt_dim])), ds[var], np.nan
                ).values,
                ds[var].attrs,
            )
            for var in variables
            if var != alt_dim
        }
    )


def update_history(ds, new_item):
    history = ds.attrs.get("history", "")
    ds.attrs["history"] = (
        history + datetime.now(timezone.utc).isoformat() + f"{new_item}\n"
    )

    return ds


def separate_qc_vars(ds):
    qc_list = [
        "gps_valid_stduv",
        "alt_near_gpsalt",
        "near_surface",
        "profile_extent",
        "profile_sparsity",
        "sfc_physics",
    ]
    qc_vars = [var for var in ds.variables if any(sub in var for sub in qc_list)]
    value_vars = [var for var in ds.variables if var not in qc_vars]
    return ds[value_vars], ds[qc_vars]
