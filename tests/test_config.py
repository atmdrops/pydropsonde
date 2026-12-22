"""Settings come from the config and fall back to the defaults.

Replaces test_inspect_function.py: arguments are no longer collected by
inspecting functions, each function reads ``config.get(key, default.key)``.
"""

import numpy as np
import pytest
import xarray as xr

import pydropsonde.level2.qc_checks as qc
import pydropsonde.utilities.default_settings as default


@pytest.fixture
def ds() -> xr.Dataset:
    """Three values near the surface, fewer than the default threshold."""
    return xr.Dataset(
        {
            "p": ("time", [98000.0, 99000.0, 100000.0]),
            "gpsalt": ("time", [30.0, 20.0, 10.0]),
        },
        coords={"time": np.arange(3)},
    )


def test_qc_vars_default(ds: xr.Dataset) -> None:
    """Without config, the default variables that are in the dataset are used."""
    assert "p" in default.qc_variables
    assert qc.get_qc_vars(ds, {}) == {"p"}


def test_qc_vars_from_config(ds: xr.Dataset) -> None:
    """The config overrides the default variables."""
    assert qc.get_qc_vars(ds, {"qc_variables": ["gpsalt", "q"]}) == {"gpsalt"}


@pytest.mark.parametrize(
    "config,flag",
    [
        ({}, 1 << qc.QC_CHECKS["near_surface_coverage"]),
        ({"near_surface": dict(count_threshold=3, alt_bounds=[0, 1000])}, 0),
    ],
)
def test_threshold_from_config(ds: xr.Dataset, config: dict, flag: int) -> None:
    """A threshold in the config replaces the default one."""
    ds_out = ds.pipe(qc.init_qc_vars, config).pipe(qc.near_sfc_coverage, config)
    assert ds_out["p_qc"] == flag
