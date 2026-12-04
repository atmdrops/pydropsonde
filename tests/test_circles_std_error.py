import numpy as np
import xarray as xr

from pydropsonde.circles import Circle

alt_dim = "altitude"
sonde_dim = "sonde"


def make_circle(n_sondes=10, seed=0):
    """
    Circle of sondes with noisy linear wind fields, so that the regression
    has a non-zero standard error, and an exponential pressure profile.
    """
    rng = np.random.default_rng(seed)
    alt = np.arange(0, 12001, 100.0)
    angle = np.linspace(0, 2 * np.pi, n_sondes, endpoint=False)
    radius = 100e3
    x = (radius * np.cos(angle))[:, None] * np.ones((1, alt.size))
    y = (radius * np.sin(angle))[:, None] * np.ones((1, alt.size))
    shape = (n_sondes, alt.size)
    u = 5 + 1e-5 * x + rng.normal(0, 1, shape)
    v = -2 + 2e-5 * y + rng.normal(0, 1, shape)
    p = 101325 * np.exp(-alt / 8000)[None, :] * np.ones((n_sondes, 1))

    def attrs(name, units):
        return {"standard_name": name, "long_name": name, "units": units}

    dims = (sonde_dim, alt_dim)
    circle_ds = xr.Dataset(
        data_vars=dict(
            x=(dims, x),
            y=(dims, y),
            u=(dims, u, attrs("eastward_wind", "m s-1")),
            v=(dims, v, attrs("northward_wind", "m s-1")),
            p=(dims, p, attrs("air_pressure", "Pa")),
        ),
        coords={alt_dim: alt},
    )
    return Circle(
        circle_ds=circle_ds,
        clon=0.0,
        clat=0.0,
        crad=radius,
        flight_id="test",
        platform_id="test",
        segment_id="test",
        alt_dim=alt_dim,
        sonde_dim=sonde_dim,
    )


def compute_errors(circle):
    return (
        circle.apply_fit2d(variables=["u", "v", "p"])
        .add_divergence()
        .add_vorticity()
        .add_omega()
        .add_wvel()
        .add_regression_stderr(variables=["u", "v"])
    )


def test_omega_std_error_propagation():
    """
    omega = -sum_k div_k dp_k (add_omega), so for independent errors of div
    sigma_omega = sqrt(sum_k (sigma_div_k dp_k)^2), with dp = 0 at the lowest level.
    """
    ds = compute_errors(make_circle()).circle_ds
    se_div = ds.div_std_error.values
    assert np.isfinite(se_div).all()
    dp = np.concatenate([[0.0], -np.diff(ds.p_mean.values)])
    expected = np.sqrt(np.cumsum((se_div * dp) ** 2))
    np.testing.assert_allclose(ds.omega_std_error, expected, rtol=1e-10)


def test_omega_std_error_nan_levels():
    circle = make_circle()
    circle.circle_ds["u"][:, 30:40] = np.nan
    ds = compute_errors(circle).circle_ds
    assert np.isnan(ds.omega_std_error[30:40]).all()
    valid = ~np.isnan(ds.div_std_error.values)
    se_div = ds.div_std_error.values[valid]
    p = ds.p_mean.values[valid]
    dp = np.concatenate([[0.0], -np.diff(p)])
    expected = np.sqrt(np.cumsum((se_div * dp) ** 2))
    np.testing.assert_allclose(ds.omega_std_error.values[valid], expected, rtol=1e-10)


def test_omega_std_error_no_valid_levels():
    circle = make_circle()
    circle.circle_ds["u"][:] = np.nan
    ds = compute_errors(circle).circle_ds
    assert np.isnan(ds.omega_std_error).all()
