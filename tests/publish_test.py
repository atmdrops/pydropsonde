import pydropsonde
import pydropsonde.level2.qc_checks as qc
import pydropsonde.level3.calc_variables as cv
import pydropsonde.raw_reader.get_raw_data_from_instance as rr
from pydropsonde.level2 import altitude_source
from pydropsonde.level3 import interpolation
from pydropsonde.utilities import writers


def test_version() -> None:
    """The package has a version."""
    assert pydropsonde.__version__


def test_imports() -> None:
    """The main functions can be imported from the installed package."""
    assert callable(rr.get_dropsonde_l1)
    assert callable(rr.get_mw41_l1)
    assert callable(qc.init_qc_vars)
    assert callable(altitude_source.replace_alt_dim)
    assert callable(interpolation.interpolate_to_common_grid)
    assert callable(cv.calc_iwv)
    assert callable(writers.write_ds)
