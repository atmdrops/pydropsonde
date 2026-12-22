"""QC checks and the flags they set."""

import numpy as np
import pytest
import xarray as xr

import pydropsonde.level2.qc_checks as qc

SPARSITY = 1 << qc.QC_CHECKS["profile_sparsity"]
NEAR_SURFACE = 1 << qc.QC_CHECKS["near_surface_coverage"]

config = {
    "qc_variables": ["q", "p", "rh"],
    "sparsity": dict(
        variable_dict={"q": 2, "p": 2, "rh": 4},
        timestep_frequency=4,
        sparsity_threshold=0.2,
    ),
    "near_surface": dict(count_threshold=2, alt_bounds=[0, 18]),
    "altitude_source": {"gps_checks": ["gps_valid"], "preferred_alt": "alt"},
}


@pytest.fixture
def ds() -> xr.Dataset:
    """Dropsonde with a good p, a sparse rh and a q with one value only."""
    time = np.datetime64("2024-01-01T12:00:00", "ns") + np.arange(4) * np.timedelta64(
        500, "ms"
    )
    return xr.Dataset(
        data_vars={
            "q": ("time", [np.nan, np.nan, np.nan, 0.7]),
            "p": ("time", [1.0, 10.0, 100.0, 1000.0]),
            "alt": ("time", [30.0, 20.0, 15.0, 10.0]),
            "gpsalt": ("time", [30.0, 20.0, 15.0, 10.0]),
            "rh": ("time", [30.0, np.nan, np.nan, 10.0]),
            "sonde_id": "test",
            "descent_flag": 2,
        },
        coords={"time": time},
        attrs={"SondeId": "test"},
    ).pipe(qc.init_qc_vars, config)


def test_init_qc_vars(ds: xr.Dataset) -> None:
    """All flags start at 0 and describe one bit per check."""
    for name, checks in [
        ("q_qc", qc.QC_CHECKS),
        ("p_qc", qc.QC_CHECKS),
        ("rh_qc", qc.QC_CHECKS),
        ("gps_qc", qc.GPS_CHECKS),
    ]:
        assert ds[name] == 0
        assert ds[name].dtype == np.uint16
        assert ds[name].attrs["flag_meanings"].split() == list(checks)
        assert list(ds[name].attrs["flag_masks"]) == [1 << n for n in checks.values()]


def test_profile_sparsity(ds: xr.Dataset) -> None:
    """Only rh misses too many values; leading NaNs of q do not count."""
    ds_out = qc.profile_sparsity(ds, config)
    assert ds_out["p_qc"] == 0
    assert ds_out["q_qc"] == 0
    assert ds_out["rh_qc"] == SPARSITY
    # two of four expected values
    assert ds_out["rh_profile_sparsity_fraction"] == 0.5


def test_near_surface(ds: xr.Dataset) -> None:
    """Only p has two values below 18 m."""
    ds_out = qc.near_sfc_coverage(ds, config)
    assert ds_out["p_qc"] == 0
    assert ds_out["q_qc"] == NEAR_SURFACE
    assert ds_out["p_near_surface_count"] == 2
    assert ds_out["q_near_surface_count"] == 1


@pytest.mark.parametrize(
    "varname,flag",
    [
        ("p", 0),  # was GOOD
        ("rh", SPARSITY | NEAR_SURFACE),  # was BAD
        ("q", NEAR_SURFACE),  # was UGLY
    ],
)
@pytest.mark.parametrize("sparsity_first", [True, False])
def test_combined_flags(
    ds: xr.Dataset, varname: str, flag: int, sparsity_first: bool
) -> None:
    """Each check adds its own bit, whatever the order of the checks."""
    checks = [qc.profile_sparsity, qc.near_sfc_coverage]
    for check in checks if sparsity_first else checks[::-1]:
        ds = check(ds, config)
    assert ds[f"{varname}_qc"] == flag
    assert set(ds[varname].attrs["ancillary_variables"].split()) == {
        f"{varname}_qc",
        f"{varname}_profile_sparsity_fraction",
        f"{varname}_near_surface_count",
    }


@pytest.mark.parametrize(
    "check",
    [
        qc.profile_sparsity,
        qc.profile_extent,
        qc.is_floater,
        qc.near_sfc_coverage,
        qc.alt_near_gpsalt,
        qc.alt_below_aircraft,
        qc.sfc_physics,
        qc.gps_valid,
    ],
)
def test_checks_run_with_defaults(ds: xr.Dataset, check: callable) -> None:
    """Every check runs on Level 1 data without any config."""
    assert isinstance(check(ds, {}), xr.Dataset)
