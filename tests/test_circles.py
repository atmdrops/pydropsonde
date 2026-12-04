import numpy as np
import xarray as xr
import pytest

from pydropsonde.circles import Circle
import pydropsonde.helper.physics as hp

alt_dim = "altitude"
H = 8000.0  # density scale height in m
D = 1e-5  # divergence in s-1
ta = 250.0  # isothermal in K, so that p ~ density
rho0 = 1.2  # surface density in kg m-3


def make_circle():
    """Circle with constant divergence and exponentially decreasing density."""
    alt = np.arange(0, 15001, 10.0)
    density = rho0 * np.exp(-alt / H)
    q = np.zeros_like(alt)
    p = density * hp.constants.dry_air_gas_constant * ta
    circle_ds = xr.Dataset(
        data_vars=dict(
            div=(alt_dim, np.full_like(alt, D)),
            p_mean=(alt_dim, p, {"units": "Pa"}),
            ta_mean=(alt_dim, np.full_like(alt, ta), {"units": "K"}),
            q_mean=(alt_dim, q),
        ),
        coords={alt_dim: alt},
    )
    return Circle(
        circle_ds=circle_ds,
        clon=0.0,
        clat=0.0,
        crad=1.0,
        flight_id="test",
        platform_id="test",
        segment_id="test",
        alt_dim=alt_dim,
        sonde_dim="sonde",
    )


def test_wvel_exponential_density():
    """
    Mass continuity with constant D and rho = rho0 exp(-z/H) gives
    w(z) = -D H (exp(z/H) - 1), not the constant-density result -D z.
    """
    circle = make_circle().add_wvel()
    wvel = circle.circle_ds.wvel
    alt = wvel[alt_dim]
    expected = -D * H * (np.exp(alt / H) - 1)
    np.testing.assert_allclose(wvel, expected, rtol=1e-3, atol=1e-12)
    # sanity check that the test discriminates against the constant-density form
    assert not np.allclose(wvel.sel({alt_dim: 10000}), -D * 10000, rtol=0.1)


@pytest.mark.parametrize("nan_levels", [slice(100, 120), slice(0, 5)])
def test_wvel_skips_nan_levels(nan_levels):
    circle = make_circle()
    circle.circle_ds["div"][nan_levels] = np.nan
    wvel = circle.add_wvel().circle_ds.wvel
    assert np.isnan(wvel[nan_levels]).all()
    alt = wvel[alt_dim]
    expected = -D * H * (np.exp(alt / H) - 1)
    valid = ~np.isnan(wvel)
    # levels above the gap: missing layers are bridged by the next valid level
    np.testing.assert_allclose(wvel[valid], expected[valid], rtol=5e-3, atol=1e-12)
