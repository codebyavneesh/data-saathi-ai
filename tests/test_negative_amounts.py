import pandas as pd

from datasathi.checks import negative_amount_findings
from datasathi.core import apply_action


def test_negative_amounts_are_reported_by_column_with_exact_rows_and_examples():
    frame = pd.DataFrame({
        "order_id": ["1", "2", "3", "4"],
        "amount": ["125.00", "-45.50", "0", "-10"],
        "quantity": ["1", "2", "1", "3"],
    })
    findings = negative_amount_findings(frame)
    assert len(findings) == 1
    issue = findings[0]
    assert issue["column"] == "amount"
    assert issue["count"] == 2
    assert issue["rows"] == [1, 3]
    assert issue["examples"][0]["amount"] == "-45.50"
    assert "refunds" in issue["uncertainty"] or "refunds" in issue["explanation"]
    assert "Replace with blank" in issue["actions"]


def test_negative_amount_action_only_blanks_flagged_amount_cells():
    frame = pd.DataFrame({"amount": ["12", "-45", "7"], "note": ["a", "b", "c"]})
    issue = negative_amount_findings(frame)[0]
    cleaned, changed = apply_action(frame, issue, "Replace with blank")
    assert cleaned["amount"].tolist() == ["12", "", "7"]
    assert cleaned["note"].tolist() == ["a", "b", "c"]
    assert changed == 1
    assert frame.loc[1, "amount"] == "-45"


def test_negative_balance_is_flagged_as_review_not_asserted_error():
    frame = pd.DataFrame({"account_balance": ["-200", "100"]})
    issue = negative_amount_findings(frame)[0]
    assert issue["count"] == 1
    assert "may be valid" in issue["explanation"]
    assert "Skip" in issue["actions"]
