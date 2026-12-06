from io import BytesIO

import pandas as pd
import pytest

from datasathi.core import apply_action, profile_dataset, quality_score
from datasathi.io import csv_bytes, excel_bytes, read_uploaded


class Upload:
    def __init__(self, name, data):
        self.name = name
        self.data = data
    def getvalue(self):
        return self.data


def test_profile_detects_missing_duplicates_and_whitespace_without_mutating():
    frame = pd.DataFrame({"name": [" Ava ", "Bob", "Bob"], "age": [20, None, 30]})
    before = frame.copy(deep=True)
    findings = profile_dataset(frame)
    kinds = {item["kind"] for item in findings}
    assert "missing" in kinds
    assert "duplicates" in kinds
    assert "whitespace" in kinds
    pd.testing.assert_frame_equal(frame, before)


def test_approved_fill_isolated_from_original():
    frame = pd.DataFrame({"amount": [10.0, None, 30.0]})
    finding = next(i for i in profile_dataset(frame) if i["kind"] == "missing")
    cleaned, changed = apply_action(frame, finding, "Fill with median")
    assert cleaned["amount"].tolist() == [10.0, 20.0, 30.0]
    assert changed == 1
    assert pd.isna(frame.loc[1, "amount"])


def test_remove_duplicate_rows():
    frame = pd.DataFrame({"id": [1, 1], "value": ["x", "x"]})
    finding = next(i for i in profile_dataset(frame) if i["kind"] == "duplicates")
    cleaned, _ = apply_action(frame, finding, "Remove affected rows")
    assert len(cleaned) == 1
    assert len(frame) == 2


def test_quality_score_is_completeness_only():
    assert quality_score(pd.DataFrame({"a": [1, None], "b": [3, 4]})) == 75
    assert quality_score(pd.DataFrame()) == 0


def test_upload_csv_and_exports():
    frame = read_uploaded(Upload("test.csv", b"name,value\nA,1\n"))
    assert frame.to_dict("records") == [{"name": "A", "value": 1}]
    assert b"name" in csv_bytes(frame)
    xlsx = excel_bytes(frame)
    reread = pd.read_excel(BytesIO(xlsx))
    assert reread.equals(frame)


def test_empty_upload_rejected():
    with pytest.raises(ValueError, match="empty"):
        read_uploaded(Upload("empty.csv", b""))
