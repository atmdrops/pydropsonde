"""Reading Vaisala MW41 files (.mwx).

The expected values were taken directly from the XML files in the archive, not
from the output of the reader. A file that is not in example_data is skipped.
"""

import warnings
import zipfile
from pathlib import Path

import numpy as np
import pyproj
import pytest
import xarray as xr

import pydropsonde.raw_reader.get_mw41_raw_info as mwxinfo
import pydropsonde.raw_reader.get_raw_data_from_instance as rr
import pydropsonde.utilities.default_settings as default

data_directory = Path(__file__).parents[1] / "example_data"
l0_path = data_directory / "RS/Level_0"

EXPECTED = {
    "test.mwx": dict(
        sonde_id="35d1f262-fbc3-4636-bce2-9a7caea6d780",
        serial_id="R4530775",
        launch_time="2024-09-08T04:50:13.327",
        launch_position=(13.16258, -59.42889),
        n_up=7848,
        n_down=1477,
        n_wind_interpolated=53,
        first_row=dict(
            p=100895.61, ta=302.15, rh=0.767, alt=30.616, distance_alt=-18.0
        ),
    ),
}


def geoid_grid_available() -> bool:
    """Return True if PROJ can load the EGM96 grid (download or local copy)."""
    pyproj.network.set_network_enabled(True)
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4979", "EPSG:4326+5773", always_xy=True
    )
    height = transformer.transform(-59.43, 13.16, 0)[2]
    return bool(np.isfinite(height) and height != 0)


@pytest.fixture(scope="module", params=EXPECTED)
def mwx(request: pytest.FixtureRequest) -> tuple[xr.Dataset, xr.Dataset, dict]:
    """Return the raw ascent, the raw descent and the expected values."""
    path = l0_path / request.param
    if not path.exists():
        pytest.skip(f"{path} not found")
    return *mwxinfo.open_mw41(path, {}), EXPECTED[request.param]


def test_get_mwx_files() -> None:
    """The mwx files are found in the Level 0 folder."""
    config = {"paths": {"base": data_directory, "platforms": "RS"}}
    files = mwxinfo.get_mwx_files_from_path(rr.get_l0_paths(config))
    assert l0_path / "test.mwx" in files


def test_split(mwx: tuple) -> None:
    """The sounding is split into ascent and descent without losing rows."""
    up, down, expected = mwx
    assert up.sizes["time"] == expected["n_up"]
    assert down.sizes["time"] == expected["n_down"]
    assert up.descent_flag == 0
    assert down.descent_flag == 1
    assert up.sonde_id == f"{expected['sonde_id']}_0"
    assert down.sonde_id == f"{expected['sonde_id']}_1"
    assert up.vaisala_serial_id == down.vaisala_serial_id == expected["serial_id"]
    assert up.time.to_index().is_monotonic_increasing
    assert up.time[-1] < down.time[0]


def test_launch(mwx: tuple) -> None:
    """The ascent starts at the launch, the descent at its own first row."""
    up, down, expected = mwx
    launch_time = np.datetime64(expected["launch_time"])
    assert up.launch_time == launch_time
    assert np.abs(up.time.values[0] - launch_time) < np.timedelta64(1, "s")
    np.testing.assert_allclose(
        [up.launch_lat, up.launch_lon], expected["launch_position"], atol=1e-5
    )
    assert down.launch_time == down.time[0]
    assert down.launch_lat == down.Latitude[0]
    assert down.launch_lon == down.Longitude[0]


def test_l1_cleanup(mwx: tuple) -> None:
    """Variables are renamed and converted to SI units."""
    up, _, expected = mwx
    ds = rr.l1_cleanup(up, "radiosonde_vars", {}, default.radiosonde_vars)
    assert "Pressure" not in ds
    assert ds.p.attrs["units"] == "Pa"
    for var in ["p", "ta", "rh", "alt"]:
        np.testing.assert_allclose(ds[var][0], expected["first_row"][var], rtol=1e-4)


def test_gps_altitude(mwx: tuple) -> None:
    """The geoid height is added, so gpsalt is above mean sea level."""
    if not geoid_grid_available():
        pytest.skip("EGM96 grid not available, PROJ needs access to cdn.proj.org")
    up, _, expected = mwx
    assert np.all(np.isfinite(up.corr_alt))
    # The geoid is 37 to 49 m below the ellipsoid at both launch sites.
    geoid_height = expected["first_row"]["distance_alt"] - up.corr_alt[0]
    assert -50 < geoid_height < -35
    # GPS and pressure based heights agree at launch.
    assert np.abs(up.corr_alt[0] - up.GeometricHeight[0]) < 1


def test_wind_interpolated(mwx: tuple) -> None:
    """Only the rows marked in the file are flagged as interpolated."""
    up, down, expected = mwx
    n_flagged = up.WindInterpolated.sum() + down.WindInterpolated.sum()
    assert n_flagged == expected["n_wind_interpolated"]


def test_missing_sounding(tmp_path: Path) -> None:
    """A file without sounding data is skipped with a warning."""
    path = tmp_path / "empty.mwx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("VersionInfo.xml", "<Rows/>")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert mwxinfo.open_mw41(path, {}) is None
    assert any("No sounding data" in str(w.message) for w in caught)


@pytest.fixture
def fake_mw41(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Path]:
    """Replace the reader by a small dataset and collect the files it reads."""
    calls = []

    def open_mw41(path: Path, config: dict) -> tuple[xr.Dataset, xr.Dataset]:
        """Return a short ascent and descent."""
        calls.append(path)
        time = np.datetime64("2024-01-01", "us") + np.arange(3) * np.timedelta64(1, "s")
        up = xr.Dataset({"Pressure": ("time", [1000.0, 900.0, 800.0])}, {"time": time})
        return up, up.isel(time=slice(None, None, -1)).assign_coords(time=time)

    monkeypatch.setattr(mwxinfo, "open_mw41", open_mw41)
    monkeypatch.setattr(
        mwxinfo, "get_mwx_files_from_path", lambda l0paths: [Path("test.mwx")]
    )
    monkeypatch.chdir(tmp_path)
    return calls


def test_mw41_l1_overwrite(fake_mw41: list[Path], tmp_path: Path) -> None:
    """Existing Level 1 files are only read again if overwrite is False."""
    config = {
        "paths": {
            "base": data_directory,
            "platforms": "RS",
            "path_to_l1_files": str(tmp_path / "Level_1"),
        },
        "overwrite": False,
    }
    first = rr.get_mw41_l1(config)
    second = rr.get_mw41_l1(config)
    assert len(fake_mw41) == 1
    assert len(first) == len(second) == 2
    for ds_first, ds_second in zip(first, second):
        np.testing.assert_allclose(ds_first.p, ds_second.p)

    rr.get_mw41_l1({**config, "overwrite": True})
    assert len(fake_mw41) == 2


def test_mw41_l1_default_path(fake_mw41: list[Path], tmp_path: Path) -> None:
    """The placeholders of the default Level 1 path are replaced."""
    rr.get_mw41_l1({"paths": {"base": data_directory, "platforms": "RS"}})
    assert not (tmp_path / "{platform}").exists()
