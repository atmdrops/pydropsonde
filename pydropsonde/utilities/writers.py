import numpy as np
import warnings
from pathlib import Path
import numcodecs
from zarr.errors import ContainsGroupError


# encode and write files
def get_chunks(ds, var, object_dims=("sonde", "circle"), alt_dim="alt"):
    """
    Get standard chunks for object_dims (like sonde_id or circle) and one height dimension

    Variables with an object and the height dimension get chunks of at most 750.
    All other dimensions are written in one chunk.
    """
    dims = ds[var].dims
    chunks = {dim: ds.sizes[dim] for dim in dims}
    if alt_dim in dims and any(object_dim in dims for object_dim in object_dims):
        chunks.update(
            {
                dim: min(750, chunks[dim])
                for dim in dims
                if dim in (*object_dims, alt_dim)
            }
        )

    return tuple(chunks[dim] for dim in dims)


def get_time_encoding(ds_time):
    if np.all(np.isnan(ds_time.values)):
        min_time = np.datetime64("1970-01-01T00:00:00", "us")
    else:
        min_time = np.nanmin(ds_time.values)
        max_time = np.nanmax(ds_time.values)
        if (max_time - min_time) > np.timedelta64(2**53 - 1, "us"):
            warnings.warn(
                "your time range is larger than 2**53 microseconds, consider using another encoding for time"
            )
    return {
        "dtype": "int64",
        "units": f"microseconds since {np.datetime_as_string(min_time, unit='us', timezone='UTC')}",
    }


def get_target_dtype(ds, var):
    """
    reduce float dtypes to float32 and properly encode time
    """
    if isinstance(ds[var].values.flat[0], np.floating):
        return {"dtype": "float32"}
    if np.issubdtype(type(ds[var].values.flat[0]), np.datetime64):
        return get_time_encoding(ds[var])
    else:
        return {"dtype": ds[var].values.dtype}


def get_zarr_encoding(ds, var, **kwargs):
    """
    get zarr encoding for dataset
    """
    numcodecs.blosc.set_nthreads(1)  # IMPORTANT FOR DETERMINISTIC CIDs
    codec = numcodecs.Blosc("zstd")
    enc = {
        "compressors": codec,
        "chunks": get_chunks(ds, var, **kwargs),
    }
    enc.update(get_target_dtype(ds, var))
    return enc


def get_nc_encoding(ds, var, **kwargs):
    """
    get netcdf encoding for dataset
    default compression is zlib for compatibility
    """
    if isinstance(ds[var].values.flat[0], (str, bytes)):
        return {}
    else:
        enc = {
            "compression": "zlib",
            "chunksizes": get_chunks(ds, var, **kwargs),
            "fletcher32": True,
        }
        enc.update(get_target_dtype(ds, var))
        return enc


enc_map = {
    "zarr": get_zarr_encoding,
    "nc": get_nc_encoding,
}


def get_encoding(ds, filetype, exclude_vars=None, **kwargs):
    """
    get encoding for a dataset depending on filetype
    """
    enc_fct = enc_map[filetype]
    if exclude_vars is None:
        exclude_vars = []
    enc_var = {
        var: enc_fct(ds, var, **kwargs)
        for var in ds.variables
        if var not in ds.dims
        if var not in exclude_vars
    }
    return enc_var


def clean_nc_attrs(attrs):
    """
    netcdf cannot store True, False or None as attributes: write 1, 0 or leave it out
    """
    return {
        key: int(val) if isinstance(val, (bool, np.bool_)) else val
        for key, val in attrs.items()
        if val is not None
    }


def to_file(ds, path, filetype, overwrite=True, **kwargs):
    """
    write dataset to file depending on filetype.
    """
    if filetype == "nc":
        ds = ds.drop_attrs(deep=False).assign_attrs(clean_nc_attrs(ds.attrs))
        ds.to_netcdf(path, **kwargs)
    elif filetype == "zarr":
        try:
            ds.to_zarr(path, zarr_format=2, **kwargs)
        except (ContainsGroupError, FileExistsError):
            if overwrite:
                ds.to_zarr(path, zarr_format=2, mode="w", **kwargs)
            else:
                warnings.warn(f"file {path} already exists. no new file written")
    else:
        raise ValueError("Could not write: unrecognized filetype")


def coarsen_time(ds, target_unit="us"):
    """
    Coarsen the time dimension of the dataset to a specified target unit.
    """
    for var in ds.variables:
        if np.issubdtype(type(ds[var].values.flat[0]), np.datetime64):
            ds = ds.assign({var: ds[var].astype(f"datetime64[{target_unit}]")})
    return ds


def write_ds(ds, dir, filename, **kwargs):
    """
    standardized way to write level files;
    includes determination of filetype and encoding
    """
    Path(dir).mkdir(parents=True, exist_ok=True)
    if ".nc" in filename:
        filetype = "nc"
    elif ".zarr" in filename:
        filetype = "zarr"
    else:
        raise ValueError("filetype unknown")
    ds = coarsen_time(ds)
    encoding = get_encoding(ds, filetype=filetype, **kwargs)
    to_file(
        ds=ds,
        filetype=filetype,
        path=Path(dir, filename),
        encoding=encoding,
    )
