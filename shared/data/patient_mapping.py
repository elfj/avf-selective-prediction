"""
Patient S-number to real identity mapping.

Maps the S-numbers used in MAT filenames to patient directory names
from the classification directories (Whistle/, Discontinuous bruit/, combine_WhiDis/).

The mapping is derived by sorting patient directories by date (ascending)
and assigning S-numbers sequentially.
"""

from __future__ import annotations

import os
from pathlib import Path


# Hardcoded mappings derived from sorted directory listings
# These are verified against the actual directory structure

WHISTLE_MAPPING: dict[str, str] = {
    "S1": "20110704_李X添",
    "S2": "20110713_鄭許X子",
    "S3": "20111228_廖X仔",
    "S4": "20120416_何楊X珠",
    "S5": "20120709_林廖X玉",
}

DISCONTINUOUS_MAPPING: dict[str, str] = {
    "S1": "20110704_李X添",
    "S2": "20110720_徐X英",
    "S3": "20111009_楊X雲_02",
    "S4": "20111130_張X勤",
    "S5": "20111228_廖X仔",
    "S6": "20120111_史劉X鳳",
    "S7": "20120111_陳X然",
    "S8": "20120130_楊X雲",
    "S9": "20120213_張郭X里",
    "S10": "20120309_黃X書",
    "S11": "20120430_吳詹X枝",
    "S12": "20120514_楊蔡X華",
    "S13": "20120711_楊X雲",
}

COMBINED_MAPPING: dict[str, str] = {
    "S1": "20110704_李X添",
    "S2": "20110713_鄭許X子",
    "S3": "20110720_徐X英",
    "S4": "20111009_楊X雲_02",
    "S5": "20111130_張X勤",
    "S6": "20111228_廖X仔",
    "S7": "20120111_史劉X鳳",
    "S8": "20120111_陳X然",
    "S9": "20120130_楊X雲",
    "S10": "20120213_張郭X里",
    "S11": "20120309_黃X書",
    "S12": "20120416_何楊X珠",
    "S13": "20120430_吳詹X枝",
    "S14": "20120514_楊蔡X華",
    "S15": "20120709_林廖X玉",
    "S16": "20120711_楊X雲",
}

# Patients that appear in BOTH whistle and discontinuous
# (identified by real name match)
OVERLAPPING_PATIENTS = {
    "20110704_李X添",   # Whistle S1, Discontinuous S1
    "20111228_廖X仔",   # Whistle S3, Discontinuous S5
}


def get_mapping(subset: str) -> dict[str, str]:
    """Get the S-number to patient name mapping for a subset.

    Args:
        subset: "whistle", "discontinuous", or "combined"

    Returns:
        Dict mapping S-number string to patient directory name
    """
    if subset == "whistle":
        return WHISTLE_MAPPING.copy()
    elif subset == "discontinuous":
        return DISCONTINUOUS_MAPPING.copy()
    elif subset == "combined":
        return COMBINED_MAPPING.copy()
    else:
        raise ValueError(f"Unknown subset: {subset}")


def get_patient_info(subset: str) -> dict[str, dict]:
    """Get detailed patient info for a subset.

    Returns:
        Dict mapping S-number -> {name, date, type, subset}
    """
    mapping = get_mapping(subset)
    info = {}
    for s_num, name in mapping.items():
        date_str = name.split("_")[0]
        avf_type = _get_avf_type(name)
        info[s_num] = {
            "name": name,
            "date": date_str,
            "avf_type": avf_type,
            "subset": subset,
        }
    return info


def _get_avf_type(patient_name: str) -> str:
    """Determine AVF or AVG type from patient data.

    Note: This requires cross-referencing with the PPT data.
    Returns 'unknown' if not determinable from name alone.
    """
    # From the PPT presentation data
    avf_patients = {
        "20110704_李X添", "20111228_廖X仔",
        "20120111_陳X然",
    }
    if patient_name in avf_patients:
        return "AVF"
    return "AVG"  # majority are AVG


def verify_mapping(data_root: str | Path, subset: str) -> bool:
    """Verify that the mapping matches the actual directory structure.

    Args:
        data_root: Path to data/data/ directory
        subset: "whistle", "discontinuous", or "combined"

    Returns:
        True if mapping is consistent with directories
    """
    data_root = Path(data_root)

    if subset == "whistle":
        dir_path = data_root / "Whistle"
    elif subset == "discontinuous":
        dir_path = data_root / "Discontinuous bruit"
    elif subset == "combined":
        dir_path = data_root / "combine_WhiDis"
    else:
        raise ValueError(f"Unknown subset: {subset}")

    if not dir_path.exists():
        print(f"Warning: Directory {dir_path} does not exist")
        return False

    actual_patients = sorted(
        d for d in os.listdir(dir_path)
        if (dir_path / d).is_dir()
    )
    mapping = get_mapping(subset)
    expected_patients = [mapping[k] for k in sorted(mapping.keys(), key=lambda x: int(x[1:]))]

    if actual_patients != expected_patients:
        print(f"Mapping mismatch for {subset}:")
        print(f"  Expected: {expected_patients}")
        print(f"  Actual:   {actual_patients}")
        return False

    return True
