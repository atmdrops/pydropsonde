import os
import numpy as np
import re
import warnings
import glob
from pathlib import Path
from datetime import datetime
import hashlib
from typing import List, Optional
import logging
import subprocess
from pydropsonde.utilities.rawreader import find_string_in_file
module_logger = logging.getLogger("pydropsonde.helper.rawreader")

def check_launch_detect_in_afile(a_file: Optional[str]) -> Optional[bool]:
    """Returns bool value of launch detect for a given A-file

    Given the path for an A-file, the function parses through the lines
    till it encounters the phrase 'Launch Obs Done?' and returns the
    boolean value for the 1 or 0 found after the '=' sign in the line with
    the aforementioned phrase.

    Parameters
    ----------
    a_file : str
        Path to A-file

    Returns
    -------
    bool
        True if launch is detected (1), else False (0)
    """
    search_phrase = "Launch Obs Done? (0,1) ="
    line = find_string_in_file(a_file, search_phrase)
    if not line:
        return None
    return bool(int(line[0]))

def get_sonde_rev_from_afile(a_file: str | None) -> Optional[str]:
    search_phrase = "Sonde ID/Type/Rev/Built/Sensors:"
    line = find_string_in_file(
        a_file, search_phrase, end_char=",", number_of_records=3
    )
    if not line:
        return None
    return line[2].lstrip()

def get_launch_time_from_afile(a_file: str | None) -> np.datetime64:
    """Returns launch time for a given A-file

    Given the path for an A-file, the function parses through the lines
    till it encounters the phrase 'Launch Time (y,m,d,h,m,s)' and returns the launch time.

    The launch time is strictly defined as the time mentioned in the line with the
    aforementioned phrase. This might lead to some discrepancies for sondes with a
    launch detect failure, because these sondes do not have a correct launch time. For
    these sondes, since the launch detect is absent, the launch time becomes the same as
    the time when the data started being stored during the initialization phase.

    Parameters
    ----------
    a_file : str
        Path to A-file

    Returns
    -------
    np.datetime64
        Launch time
    """
    if a_file is None or not os.path.getsize(a_file) > 0:
        return np.datetime64("NaT")

    search_phrase = "Launch Time (y,m,d,h,m,s):"
    line = find_string_in_file(a_file, search_phrase)
    if not line:
        return np.datetime64("NaT")
    ltime = line[0].lstrip().rstrip()
    format = "%Y-%m-%d, %H:%M:%S"

    return np.datetime64(datetime.strptime(ltime, format))


def get_spatial_coordinates_at_launch_from_afile(a_file: str | None) -> List[float]:
    """Returns spatial coordinates of sonde at launch

    For the provided A-file, if the sonde has detected a launch (see `check_launch_detect_in_afile` function)
    then the function returns the altitude, latitude and longitude of the sonde at the time of detected launch
    by parsing lines having the phrases "MSL Altitude (m)", "Latitude (deg)" and "Longitude (deg)".
    Unit convention is meter above sea level, degree north and degree east.

    If the sonde has not detected a launch, an empty list will be returned.

    Parameters
    ----------
    a_file : str
        Path to A-file

    Returns
    -------
    List
        [altitude at launch, latitude at launch, longitude at launch]
    """

    if check_launch_detect_in_afile(a_file):
        with open(a_file, "r") as f:
            module_logger.debug(f"Opened File: {a_file=}")
            lines = f.readlines()

            alt_id = 0
            lat_id = 0
            lon_id = 0
            while alt_id + lat_id + lon_id < 3:
                for i, line in enumerate(lines):
                    if "MSL Altitude (m)" in line:
                        line_id = i
                        module_logger.debug(
                            f'"MSL Altitude (m)" found on line {line_id=}'
                        )
                        alt_id = 1
                        alt = float(line.split("=")[1].lstrip().rstrip())
                    elif "Latitude (deg)" in line:
                        line_id = i
                        module_logger.debug(
                            f'"Latitude (deg)" found on line {line_id=}'
                        )
                        lat_id = 1
                        lat = float(line.split("=")[1].lstrip().rstrip())
                    elif "Longitude (deg)" in line:
                        line_id = i
                        module_logger.debug(
                            f'"Longitude (deg)" found on line {line_id=}'
                        )
                        lon_id = 1
                        lon = float(line.split("=")[1].lstrip().rstrip())
                    else:
                        pass
            return [alt, lat, lon]

    else:
        return [np.nan, np.nan, np.nan]

def get_all_dfiles(l0_dir: str) -> List[str]:
    """Returns a list of paths to all D-files for the given directory
    and also sets it as attribute named 'dfiles_list'
    """
    return [
        Path(fname)
        for fname in glob.glob(os.path.join(l0_dir, "D*"))
        if re.match(r"^(?:.*/)?D(?:[0-9]{8}_)?[0-9]{6}\.[1-8]$", fname)
    ]
    
def get_dropsonde_adfiles_from_l0(l0paths):
    files = []
    for l0path in l0paths:
        dfiles = get_all_dfiles(l0path)
        for dfile in dfiles:
            if Path(a_file := dfile.parent / dfile.name.replace("D", "A")).is_file():
                files.append((a_file, dfile))
            else:
                warnings.warn(f"No a-file for {dfile}, there is no launch detect or time information")
                files.append((None, dfile))
        
    return files

def run_aspen(path_to_postaspenfile: Path = None, 
              dfile: Path = None,
              is_minisonde: bool = False) -> None:
    """Runs aspen and sets attribute with path to post-ASPEN file of the sonde

    If the A-file path is known for the sonde, i.e. if the attribute `path_to_afile` exists,
    then the function will attempt to look for a post-ASPEN file of the same date-time as in the A-file's name.
    Sometimes, the post-ASPEN file might not exist (e.g. because launch was not detected), and in
    such cases, ASPEN will run in a docker image and create the file.

    If the A-file path is not known for the sonde, the function will expect the argument
    `path_to_postaspenfile` to be not empty.

    Parameters
    ----------
    path_to_postaspenfile : str, optional
        The path to the post-ASPEN file. If not provided, the function will attempt to construct the path from the `afile` attribute.

    Attributes Set
    --------------
    postaspenfile : str
        The path to the post-ASPEN file. This attribute is set if the file exists at the constructed or provided path.
    """

    l0dir = dfile.absolute().parent
    dname = dfile.name
    l1dir = Path(str(l0dir).replace("Level_0", "Level_1"))
    
    l1name = dname.split(".")[0] + "QC.nc"

    if path_to_postaspenfile is None:
        path_to_postaspenfile = l1dir / l1name
    if not path_to_postaspenfile.exists():
        if os.path.getsize(os.path.join(l0dir, dname)) > 0:
            os.makedirs(l1dir, exist_ok=True)

            command = [
                "docker",
                "run",
                "--rm",
                "--mount",
                f"type=bind,source={l0dir},target=/input",
                "--mount",
                f"type=bind,source={l1dir},target=/output",
                "ghcr.io/atmdrops/aspenqc:4.0.4",
                "-i",
                f"/input/{dname}",
                "-n",
                f"/output/{l1name}",
            ]

            if is_minisonde:
                command += ["-1", "mini-dropsonde"]

            subprocess.run(
                command,
                check=True,
            )
        else:
            warnings.warn(
                f"L0 file {dname} is empty. No processing done"
            )
    return path_to_postaspenfile


def sonde_hash(dfile):
    with open(dfile, "r") as f:
        header = f.readline()
        return hashlib.sha256(header.encode("ascii")).hexdigest()[-8:]
        