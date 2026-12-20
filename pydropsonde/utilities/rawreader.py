import logging
import os
import glob
import shutil
from typing import List, Optional
from xml.dom import minidom

import zipfile
from pydropsonde.old.helper.rawreader import find_string_in_afile

module_logger = logging.getLogger("pydropsonde.helper.rawreader")


def read_xml(filename, return_handle=False):
    xmldoc = minidom.parse(filename)
    itemlist = xmldoc.getElementsByTagName("Row")
    if return_handle:
        return itemlist, xmldoc
    else:
        return itemlist


def find_string_in_file(
    a_file: str, search_phrase: str, end_char="\n", number_of_records=1
) -> Optional[List[str]]:
    if a_file is None or not os.path.getsize(a_file) > 0:
        return None

    with open(a_file, "rb") as f:
        module_logger.debug(f"Opened File: {a_file=}")

        content = f.read()
        pos = content.find(bytes(search_phrase, encoding="ascii"))
        if pos == -1:
            module_logger.debug(f"{search_phrase} not found in file")
            return []
        end_pos = pos + len(search_phrase) - 1
        for _ in range(number_of_records):
            end_pos = content.find(bytes(end_char, encoding="ascii"), end_pos + 1)
            if end_pos == -1:
                module_logger.debug(
                    f"End of search phrase not found after {search_phrase}"
                )
                return []
        module_logger.debug(f"{search_phrase} found")
        try:
            res = content[pos + len(search_phrase) : end_pos].decode("ascii").strip()
        except UnicodeDecodeError:
            module_logger.warning(f"Could not decode {search_phrase} in {a_file}")
            return None
        return res.split(end_char)


def decompress(file, tmp_folder):
    """
    Decompress file to temporary folder
    """
    with zipfile.ZipFile(file) as z:
        z.extractall(tmp_folder)
    decompressed_files = sorted(glob.glob(os.path.join(f"{tmp_folder}", "*")))

    return decompressed_files


def compress(folder, compressed_file):
    """
    Compress folder to compressed file
    """
    archive = shutil.make_archive(compressed_file, "zip", folder)
    os.rename(archive, compressed_file)
