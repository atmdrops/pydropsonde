"""Interpolation to the common altitude grid."""

import numpy as np
import pytest
import xarray as xr

from pydropsonde.level3 import interpolation

NaT = "NaT"


def make_config(interpolation_type: str) -> dict:
    """Return a config with a grid of 0, 10, 20 and 30 m."""
    return {
        "interpolation": dict(
            interpolation_type=interpolation_type,
            altdim="alt",
            time_dimension="time",
            interp_start=-5,
            interp_stop=36,
            interp_step=10,
            p_log=True,
        )
    }


def make_sonde(time: list, alt: list, **variables: list) -> xr.Dataset:
    """Return a single dropsonde dataset along time."""
    return xr.Dataset(
        {
            "alt": ("time", np.array(alt, dtype=float)),
            **{var: ("time", val) for var, val in variables.items()},
            "sonde_id": "test_this_id",
            "vaisala_serial_id": "test_this_id",
            "launch_time": np.datetime64("2020-02-02T20:22:02", "ns"),
            "descent_flag": 2,
        },
        coords={"time": np.array(time, dtype="datetime64[ns]")},
    )


normal = dict(
    time=["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-06"],
    q=[0.8, 0.7, 0.8, 0.7],
    alt=[30.0, 20.0, 15.0, 10.0],
    p=[1.0, 10.0, 100.0, 1000.0],
)
one_missing = dict(
    time=["2024-01-01", "2024-01-02", NaT, "2024-01-06"],
    q=[0.8, 0.7, np.nan, 0.8],
    alt=[30.0, 20.0, 10.0, 1.0],
    p=[1.0, 1e1, np.nan, 1e3],
)
two_missing = dict(
    time=["2024-01-01", NaT, NaT, "2024-01-06"],
    q=[0.8, np.nan, np.nan, 0.8],
    alt=[30.0, 20.0, 10.0, 1.0],
    p=[1.0, 10.0, 100.0, 1000.0],
)


@pytest.mark.parametrize(
    "test_input,expected",
    [
        (
            normal,
            dict(
                time=[NaT, "2024-01-06", "2024-01-03", "2024-01-01"],
                q=[np.nan, 0.7, 0.75, 0.8],
                p=[np.nan, 1000.0, np.sqrt(10 * 100), 1.0],
                Nq=[0, 1, 2, 1],
            ),
        ),
        # The old version filled this gap (max_gap_fill), the new one does not.
        (
            one_missing,
            dict(
                time=["2024-01-06", NaT, "2024-01-02", "2024-01-01"],
                q=[0.8, np.nan, 0.7, 0.8],
                p=[1e3, np.nan, 1e1, 1],
                Nq=[1, 0, 1, 1],
            ),
        ),
        (
            two_missing,
            dict(
                time=["2024-01-06", NaT, NaT, "2024-01-01"],
                q=[0.8, np.nan, np.nan, 0.8],
                p=[1000, 100.0, 10.0, 1.0],
                Nq=[1, 0, 0, 1],
            ),
        ),
    ],
)
def test_binned(test_input: dict, expected: dict) -> None:
    """Values are averaged per altitude bin."""
    ds = make_sonde(**test_input).swap_dims({"time": "alt"})
    ds_out = interpolation.interpolate_to_common_grid(ds, make_config("binned"))
    np.testing.assert_allclose(ds_out.alt, [0, 10, 20, 30])
    np.testing.assert_allclose(ds_out.q, expected["q"])
    np.testing.assert_allclose(ds_out.p, expected["p"])
    np.testing.assert_array_equal(ds_out.q_N_qc, expected["Nq"])
    np.testing.assert_array_equal(
        ds_out.bin_average_time, np.array(expected["time"], dtype="datetime64[ns]")
    )


def test_binned_along_time() -> None:
    """Both interpolation types take the same dataset along time."""
    interpolation.interpolate_to_common_grid(
        make_sonde(**normal), make_config("binned")
    )


@pytest.mark.parametrize(
    "test_input,expected",
    [
        (normal, dict(q=[np.nan, 0.7, 0.7, 0.8], p=[np.nan, 1000.0, 10.0, 1.0])),
        (one_missing, dict(q=[0.8053, np.nan, 0.7, 0.8], p=[1274, np.nan, 1e1, 1])),
        (two_missing, dict(q=[0.8, np.nan, np.nan, 0.8], p=[1291.5, 100.0, 10.0, 1.0])),
    ],
)
def test_linear(test_input: dict, expected: dict) -> None:
    """Values are interpolated, but only to bins that contain measurements."""
    ds_out = interpolation.interpolate_to_common_grid(
        make_sonde(**test_input), make_config("linear")
    )
    np.testing.assert_allclose(ds_out.alt, [0, 10, 20, 30])
    np.testing.assert_allclose(ds_out.q, expected["q"], atol=1e-3)
    np.testing.assert_allclose(ds_out.p, expected["p"], atol=1)


def test_linear_time() -> None:
    """The time is interpolated like the other variables."""
    ds_out = interpolation.interpolate_to_common_grid(
        make_sonde(**normal), make_config("linear")
    )
    expected = np.array(["2024-01-06", "2024-01-02", "2024-01-01"], "datetime64[ns]")
    diff = np.abs(ds_out.interpolated_time.values[1:] - expected)
    assert np.all(diff < np.timedelta64(1, "h"))


def test_linear_time_empty_bin() -> None:
    """A bin without measurements has no time."""
    ds_out = interpolation.interpolate_to_common_grid(
        make_sonde(**normal), make_config("linear")
    )
    assert np.isnat(ds_out.interpolated_time.values[0])


@pytest.mark.parametrize(
    "alt,exp_bottom_up,exp_top_down",
    [
        ([10, 9, 8, 9, 7], [7, 9, np.nan, np.nan, 10], [10, 9, 8, np.nan, 7]),
        ([10, 10, 9, 7, 7], [7, np.nan, 9, 10, np.nan], [10, np.nan, 9, 7, np.nan]),
        # top down keeps less than three values, so bottom up is used
        ([4, 7, 6, 5, 4], [4, 5, 6, 7, np.nan], [4, 5, 6, 7, np.nan]),
        # bottom up keeps less than three values, so top down is used
        ([10, 7, 6, 5, 10], [10, 7, 6, 5, np.nan], [10, 7, 6, 5, np.nan]),
    ],
)
@pytest.mark.parametrize("bottom_up", [True, False])
@pytest.mark.parametrize("descent_flag", [0, 1, 2])
def test_remove_alt(
    alt: list,
    exp_bottom_up: list,
    exp_top_down: list,
    bottom_up: bool,
    descent_flag: int,
) -> None:
    """Only altitudes that continue the profile are kept, also for an ascent."""
    alt = alt if descent_flag else alt[::-1]
    time = np.datetime64("2024-01-01", "ns") + np.arange(5) * np.timedelta64(1, "s")
    ds = make_sonde(time=time, alt=alt).assign(descent_flag=descent_flag)
    ds_out = interpolation.remove_non_mono_incr_alt(
        ds, make_config("linear"), bottom_up=bottom_up
    )
    np.testing.assert_allclose(ds_out.alt, exp_bottom_up if bottom_up else exp_top_down)


@pytest.mark.parametrize("alt", [[4, 7, 6, 5, 4], [10, 7, 6, 5, 10]])
@pytest.mark.parametrize("bottom_up", [True, False])
def test_remove_alt_wrong_direction(alt: list, bottom_up: bool) -> None:
    """A falling profile that is marked as an ascent is dropped."""
    time = np.datetime64("2024-01-01", "ns") + np.arange(5) * np.timedelta64(1, "s")
    ds = make_sonde(time=time, alt=alt).assign(descent_flag=0)
    ds_out = interpolation.remove_non_mono_incr_alt(
        ds, make_config("linear"), bottom_up=bottom_up
    )
    assert ds_out is None
