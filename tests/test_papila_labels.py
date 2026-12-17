"""PAPILA diagnosis labels: header words in different rows (as in the official PAPILA spreadsheets)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import openpyxl

from odoc.datasets import _papila_labels


def _sheet(path, rows):
    wb = openpyxl.Workbook()
    for r in rows:
        wb.active.append(r)
    wb.save(path)


def test_labels_with_split_header(tmp_path):
    # same layout as patient_data_od.xlsx: 'Diagnosis' in rows 1-2, 'ID' only in row 3, then '#002'-style ids
    header = [[None, "Age", "Gender", "Diagnosis"], [None, "Age", "Gender", "Diagnosis"], ["ID", None, None, None]]
    _sheet(tmp_path / "patient_data_od.xlsx", header + [["#002", 47, 0, 2], ["#004", 58, 1, 1], ["#007", 60, 0, 0]])
    _sheet(tmp_path / "patient_data_os.xlsx", header + [["#002", 47, 0, 0]])
    lab = _papila_labels(tmp_path, "exclude")                # 0 healthy, 1 glaucoma, 2 suspect (excluded -> None)
    assert lab == {"RET002OD": None, "RET004OD": 1, "RET007OD": 0, "RET002OS": 0}
    assert _papila_labels(tmp_path, "positive")["RET002OD"] == 1
