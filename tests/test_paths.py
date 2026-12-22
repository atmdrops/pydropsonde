"""Finding and reading the dropsonde files in example_data."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import pydropsonde.raw_reader.get_dropsonde_raw_info as dropinfo
import pydropsonde.raw_reader.get_raw_data_from_instance as rr

data_directory = Path(__file__).parents[1] / "example_data"
p3_afile = data_directory / "P3/Level_0/20200210/A20200210_062412.1"
empty_afile = data_directory / "HALO/Level_0/empty_afile/A20200119_165514.1"


def make_config(platforms: str, **paths: str) -> dict:
    """Return a config for the example data of the given platforms."""
    return {"paths": {"base": data_directory, "platforms": platforms, **paths}}


def test_get_instance_ids() -> None:
    """Every platform only finds its own flights."""
    halo_ids = rr.get_instance_ids("HALO", make_config("HALO"))
    p3_ids = rr.get_instance_ids("P3", make_config("P3"))
    assert {"empty_afile", "HALO-20240831a"} <= set(halo_ids)
    assert {"20200210", "20200117"} <= set(p3_ids)
    assert not set(halo_ids) & set(p3_ids)


def test_get_l0_paths() -> None:
    """The Level 0 paths of several platforms are combined."""
    l0_paths = rr.get_l0_paths(make_config("HALO,P3"))
    assert data_directory / "HALO/Level_0/empty_afile" in l0_paths
    assert data_directory / "P3/Level_0/20200210" in l0_paths


def test_get_l0_paths_without_instances() -> None:
    """A platform without flight folders uses the Level 0 folder itself."""
    assert rr.get_l0_paths(make_config("RS")) == [data_directory / "RS/Level_0"]


def test_l1_path() -> None:
    """The ASPEN file is in the same folder structure in Level 1."""
    dfile = data_directory / "P3/Level_0/20200210/D20200210_062412.1"
    l1_file = data_directory / "P3/Level_1/20200210/D20200210_062412QC.nc"
    assert l1_file.exists()  # otherwise run_aspen would start docker
    assert dropinfo.run_aspen(dfile=dfile) == l1_file


def test_raw_reader() -> None:
    """The A-file gives launch time, launch detect and sonde revision."""
    launch_time = np.datetime64("2020-02-10T06:24:12")
    assert dropinfo.get_launch_time_from_afile(p3_afile) == launch_time
    assert dropinfo.get_sonde_rev_from_afile(p3_afile) == "A2"
    assert dropinfo.check_launch_detect_in_afile(p3_afile)


def test_empty_afile() -> None:
    """An empty A-file gives missing values instead of an error."""
    assert np.isnat(dropinfo.get_launch_time_from_afile(empty_afile))
    assert dropinfo.get_sonde_rev_from_afile(empty_afile) is None
    assert dropinfo.check_launch_detect_in_afile(empty_afile) is None
    position = dropinfo.get_spatial_coordinates_at_launch_from_afile(empty_afile)
    assert np.all(np.isnan(position))


def test_launch_position() -> None:
    """The launch position is read from an A-file with non-UTF-8 bytes."""
    position = dropinfo.get_spatial_coordinates_at_launch_from_afile(p3_afile)
    assert np.all(np.isfinite(position))


def test_dropsonde_l1() -> None:
    """Level 1 has the new names, SI units and the launch information."""
    config = make_config("P3", path_to_l0_files="{platform}/Level_0/20200117")
    ds = rr.get_dropsonde_l1(config)[0]
    afile = data_directory / "P3/Level_0/20200117/A20200117_143249.1"
    assert ds.launch_time == dropinfo.get_launch_time_from_afile(afile)
    assert ds.descent_flag == 2
    assert ds.p.attrs["units"] == "Pa"
    assert 100000 < ds.p.max() < 105000
    assert 290 < ds.ta.max() < 310
    assert 0 < ds.rh.max() <= 1.1


@pytest.fixture
def fake_aspen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[bool]:
    """Replace ASPEN and collect the is_minisonde argument of each call."""
    calls = []
    l1_file = tmp_path / "test.nc"
    xr.Dataset(attrs={"SondeId": "test", "SoundingDescription": "ID test"}).to_netcdf(
        l1_file
    )

    def run_aspen(dfile: Path, is_minisonde: bool) -> Path:
        """Return an empty Level 1 file."""
        calls.append(is_minisonde)
        return l1_file

    monkeypatch.setattr(dropinfo, "run_aspen", run_aspen)
    monkeypatch.setattr(
        dropinfo,
        "get_spatial_coordinates_at_launch_from_afile",
        lambda a_file: [np.nan, np.nan, np.nan],
    )
    return calls


def test_all_dropsondes_are_read(fake_aspen: list[bool]) -> None:
    """Level 1 has one dataset per D-file."""
    config = make_config("P3")
    adfiles = dropinfo.get_dropsonde_adfiles_from_l0(rr.get_l0_paths(config))
    assert len(rr.get_dropsonde_l1(config)) == len(adfiles)


def test_minisonde(fake_aspen: list[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    """ASPEN is told if the sonde is a mini-dropsonde."""
    monkeypatch.setattr(dropinfo, "get_sonde_rev_from_afile", lambda a_file: "N1")
    rr.get_dropsonde_l1(make_config("P3"))
    assert all(fake_aspen)


def test_dropsonde_l1_without_launch_time(fake_aspen: list[bool]) -> None:
    """A sonde with an empty A-file has a missing launch time."""
    config = make_config("HALO", path_to_l0_files="{platform}/Level_0/empty_afile")
    assert np.isnat(rr.get_dropsonde_l1(config)[0].launch_time)
