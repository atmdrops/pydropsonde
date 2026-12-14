import os
import pytest
import yaml
import pydropsonde.raw_reader.get_raw_data_from_instance as rr
import pydropsonde.raw_reader.get_mw41_raw_info as radioinfo
import pydropsonde.raw_reader.get_dropsonde_raw_info as dropinfo


config_path = "../pydropsonde/example_data/example_config.yml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

halo_config = config.copy()
halo_config["paths"]["platforms"] = "HALO"
rs_config = {
    "paths":
    {
        "base": "../pydropsonde/example_data/",
        "platforms": "RS",
        "path_to_l0_files": "{platform}/Level_0/"
    }
}

def test_get_instance_ids():
    all_instances = ['HALO-20240831a',
                    'duplicate_sonde_id',
                    'HALO-20240818a',
                    'HALO-20240811a',
                    'empty_afile',
                    'same_gpsalt',
                    '20200210',
                    '20200117']
    instance_ids_halo = rr.get_instance_ids("HALO", config)

    instance_ids_p3 = rr.get_l0_paths("P3", config)
    instance_ids_rs = rr.get_l0_paths("RS", rs_config)
    for instance in all_instances[:-2]:
        assert instance in instance_ids_halo
    for instance in all_instances[-2:]:
        assert instance in instance_ids_p3
    assert "test.wmx" in instance_ids_rs
    assert '20200210' not in instance_ids_halo
    assert '20200117' not in instance_ids_halo


