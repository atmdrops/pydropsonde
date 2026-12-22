"""Humidity, temperature and wind conversions."""

import numpy as np
import pytest
import xarray as xr

import pydropsonde.level3.calc_variables as cv

alt = np.linspace(0, 17000, 10)


@pytest.fixture
def ds() -> xr.Dataset:
    """Idealised profile on an altitude grid."""
    return xr.Dataset(
        data_vars=dict(
            ta=(["alt"], np.linspace(300, 200, 10), {"units": "kelvin"}),
            p=(["alt"], np.linspace(100000, 10000, 10), {"units": "Pa"}),
            rh=(["alt"], np.repeat(0.8, 10)),
            q=(["alt"], np.linspace(0.02, 0.002, 10)),
        ),
        coords=dict(alt=("alt", alt)),
    )


def test_q2rh2q(ds: xr.Dataset) -> None:
    """rh is unchanged after converting to q and back."""
    rh2q = cv.calc_q_from_rh(ds)
    q2rh = cv.calc_rh_from_q(rh2q.assign(rh=rh2q.rh * np.nan))
    np.testing.assert_allclose(q2rh.rh, ds.rh, atol=1e-3)


def test_t2theta2t(ds: xr.Dataset) -> None:
    """ta is unchanged after converting to theta and back."""
    t2theta = cv.calc_theta_from_T(ds)
    theta2t = cv.calc_T_from_theta(t2theta.assign(ta=t2theta.ta * np.nan))
    np.testing.assert_allclose(theta2t.ta, ds.ta, atol=1e-2)


def test_rh2q_range(ds: xr.Dataset) -> None:
    """q has a plausible size at the bottom and the top of the profile."""
    rh2q = cv.calc_q_from_rh(ds)
    assert 0.01 < rh2q.q.isel(alt=0).values < 0.02
    assert rh2q.q.isel(alt=-1).values < 1e-4


@pytest.mark.parametrize(
    "u,v",
    [
        (np.linspace(5, 15, 10), np.linspace(-5, -15, 10)),
        (np.linspace(-10, 10, 10), np.linspace(-10, 10, 10)),
        (np.linspace(-5, -15, 10), np.linspace(5, 15, 10)),
    ],
)
def test_wind(u: np.ndarray, v: np.ndarray) -> None:
    """u and v are unchanged after converting to direction and speed and back."""
    ds_wind = xr.Dataset(
        data_vars=dict(
            u=(["alt"], u, {"units": "m/s"}),
            v=(["alt"], v, {"units": "m/s"}),
        ),
        coords=dict(alt=("alt", alt)),
    )
    ds_out = cv.calc_wind_dir_and_speed(ds_wind).drop_vars(["u", "v"])
    ds_out = cv.calc_wind_components(ds_out)
    np.testing.assert_allclose(ds_out.u, u, atol=1e-3)
    np.testing.assert_allclose(ds_out.v, v, atol=1e-3)
