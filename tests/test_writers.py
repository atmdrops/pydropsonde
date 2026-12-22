"""Time encoding and output files.

The file name tests replace test_gridded.py, which tested the Gridded class.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import pydropsonde.utilities.default_settings as default
from pydropsonde.utilities import writers

start = "2024-09-03T04:00:00"


@pytest.fixture
def ds_time() -> xr.DataArray:
    """Ten time steps of one minute."""
    time = np.datetime64(f"{start}.500", "us") + np.arange(10) * np.timedelta64(1, "m")
    return xr.DataArray(time, dims="alt")


@pytest.mark.parametrize(
    "valid_until,expected_start",
    [
        ("2024-09-03T05:00:00", start),  # no missing times
        ("2024-09-03T04:09:00", start),  # last time missing
        ("2024-09-03T03:09:00", "1970-01-01T00:00:00"),  # all times missing
    ],
)
def test_time_encoding(
    ds_time: xr.DataArray, valid_until: str, expected_start: str
) -> None:
    """Time is stored as microseconds since the first valid time."""
    ds_time = ds_time.where(ds_time < np.datetime64(valid_until))
    time_encoding = writers.get_time_encoding(ds_time)
    assert time_encoding["dtype"] == "int64"
    assert f"microseconds since {expected_start}" in time_encoding["units"]


@pytest.mark.parametrize("filename", [default.l3_filename, "Level_3.zarr"])
def test_write_ds(tmp_path: Path, filename: str) -> None:
    """write_ds creates the directory and the values survive the round trip."""
    ds = xr.Dataset(
        {"p": ("alt", [1e5, np.nan, 9e4])}, coords={"alt": [0.0, 10.0, 20.0]}
    )
    writers.write_ds(ds, dir=tmp_path / "Level_3", filename=filename, object_dims=())
    with xr.open_dataset(tmp_path / "Level_3" / filename) as ds_out:
        xr.testing.assert_allclose(ds_out.load(), ds)


def test_l3_default() -> None:
    """The default Level 3 file name has not changed."""
    assert default.l3_filename == "Level_3.nc"


def test_unknown_filetype(tmp_path: Path) -> None:
    """Only netCDF and zarr can be written."""
    with pytest.raises(ValueError, match="filetype unknown"):
        writers.write_ds(xr.Dataset(), dir=tmp_path, filename="Level_3.csv")
