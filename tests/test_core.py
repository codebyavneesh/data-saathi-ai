from io import BytesIO

import pandas as pd
import pytest

from datasathi.core import apply_action, profile_dataset, quality_score
from datasathi.io import csv_bytes, excel_bytes, export_csv, parsed_copy, read_uploaded


class Upload:
    def __init__(self, name, data):
        self.name = name
        self.data = data
    def getvalue(self):
        return self.data


def read_raw_csv(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False, na_filter=False, skip_blank_lines=False)


def changed_coordinates(before: pd.DataFrame, after: pd.DataFrame) -> set[tuple[int, str]]:
    changed = set()
    for idx in before.index.intersection(after.index):
        for col in before.columns.intersection(after.columns):
            if str(before.at[idx, col]) != str(after.at[idx, col]):
                changed.add((idx, col))
    return changed


def test_profile_detects_missing_duplicates_and_whitespace_without_mutating():
    frame = pd.DataFrame({"name": [" Ava ", "Bob", "Bob"], "age": ["20", "", "30"]})
    before = frame.copy(deep=True)
    findings = profile_dataset(parsed_copy(frame))
    kinds = {item["kind"] for item in findings}
    assert "missing" in kinds
    assert "duplicates" in kinds
    assert "whitespace" in kinds
    pd.testing.assert_frame_equal(frame, before)


def test_approved_fill_isolated_from_original():
    frame = pd.DataFrame({"amount": ["10", "", "30"]})
    finding = next(i for i in profile_dataset(parsed_copy(frame)) if i["kind"] == "missing")
    cleaned, changed = apply_action(frame, finding, "Fill with median")
    assert cleaned["amount"].tolist() == ["10", "20.0", "30"]
    assert changed == 1
    assert frame.loc[1, "amount"] == ""


def test_remove_duplicate_rows():
    frame = pd.DataFrame({"id": ["1", "1"], "value": ["x", "x"]})
    finding = next(i for i in profile_dataset(parsed_copy(frame)) if i["kind"] == "duplicates")
    cleaned, _ = apply_action(frame, finding, "Remove affected rows")
    assert len(cleaned) == 1
    assert len(frame) == 2


def test_quality_score_is_completeness_only():
    assert quality_score(pd.DataFrame({"a": [1, None], "b": [3, 4]})) == 75
    assert quality_score(pd.DataFrame()) == 0


def test_upload_keeps_csv_cells_as_raw_strings_and_blank_records():
    raw = b"id,amount,note\r\n0,4625,N/A\r\n,,\r\n2,1,?\r\n"
    frame = read_uploaded(Upload("test.csv", raw))
    assert frame.iloc[0].tolist() == ["0", "4625", "N/A"]
    assert frame.iloc[1].tolist() == ["", "", ""]
    assert frame.iloc[2].tolist() == ["2", "1", "?"]


def test_zero_decisions_export_is_byte_for_byte_identical():
    raw = b"id,amount,note\r\n0,4625,N/A\r\n,,\r\n2,1,?\r\n"
    original = read_uploaded(Upload("orders.csv", raw))
    cleaned = original.copy(deep=True)
    assert export_csv(raw, original, cleaned, "orders.csv") == raw


def test_only_approved_empty_row_removal_changes_the_row_set():
    raw = b"id,amount,note\r\n0,4625,N/A\r\n,,\r\n2,1,?\r\n"
    original = read_uploaded(Upload("orders.csv", raw))
    parsed = parsed_copy(original)
    finding = next(i for i in profile_dataset(parsed) if i["kind"] == "empty_rows")
    cleaned, changed = apply_action(original, finding, "Remove affected rows")
    exported = export_csv(raw, original, cleaned, "orders.csv")
    reread = read_raw_csv(exported)
    expected = original.drop(index=finding["rows"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(reread.reset_index(drop=True), expected)
    assert changed == 0
    assert len(reread) == len(original) - 1
    assert reread.iloc[0].tolist() == ["0", "4625", "N/A"]
    assert reread.iloc[1].tolist() == ["2", "1", "?"]


def test_each_action_changes_only_its_target_cell_or_row():
    frame = pd.DataFrame({"text": [" A ", "keep", "untouched"], "amount": ["1", "", "9"]})
    trim_finding = {"rows": [0], "column": "text"}
    trimmed, _ = apply_action(frame, trim_finding, "Trim spaces")
    assert changed_coordinates(frame, trimmed) == {(0, "text")}

    fill_finding = {"rows": [1], "column": "amount"}
    filled, _ = apply_action(frame, fill_finding, "Enter custom value", "5")
    assert changed_coordinates(frame, filled) == {(1, "amount")}

    case_frame = pd.DataFrame({"category": ["north", "South", "unchanged"]})
    lower, _ = apply_action(case_frame, {"rows": [0], "column": "category"}, "Convert to lowercase")
    assert changed_coordinates(case_frame, lower) == {(0, "category")}

    number_frame = pd.DataFrame({"amount": ["1,200", "keep", "40"]})
    converted, _ = apply_action(number_frame, {"rows": [0], "column": "amount"}, "Convert parseable values to numbers")
    assert changed_coordinates(number_frame, converted) == {(0, "amount")}
    assert converted.loc[1, "amount"] == "keep"
    assert converted.loc[2, "amount"] == "40"

    row_frame = pd.DataFrame({"a": ["x", "", "z"], "b": ["1", "", "3"]})
    removed, _ = apply_action(row_frame, {"rows": [1], "column": None}, "Remove affected rows")
    assert removed.index.tolist() == [0, 2]
    pd.testing.assert_frame_equal(row_frame, pd.DataFrame({"a": ["x", "", "z"], "b": ["1", "", "3"]}))


def test_upload_csv_and_excel_export():
    frame = read_uploaded(Upload("test.csv", b"name,value\nA,1\n"))
    assert frame.to_dict("records") == [{"name": "A", "value": "1"}]
    assert b"name" in csv_bytes(frame)
    xlsx = excel_bytes(frame)
    reread = pd.read_excel(BytesIO(xlsx), dtype=str, keep_default_na=False)
    assert reread.equals(frame)


def test_empty_upload_rejected():
    with pytest.raises(ValueError, match="empty"):
        read_uploaded(Upload("empty.csv", b""))
