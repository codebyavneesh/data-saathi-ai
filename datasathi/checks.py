from __future__ import annotations

import re
from typing import Any

import pandas as pd

from datasathi.core import _number


_AMOUNT_WORDS = re.compile(r"amount|price|cost|revenue|sales|total|balance|payment|fee|charge", re.I)


def negative_amount_findings(df: pd.DataFrame, max_examples: int = 5) -> list[dict[str, Any]]:
    """Return a column-specific review finding for negative monetary/amount-like values.

    Negative amounts can be legitimate (refunds, discounts, debt, or bank balances),
    so the finding is informational and never edits data automatically.
    """
    findings = []
    for position, column in enumerate(df.columns):
        label = str(column)
        if not _AMOUNT_WORDS.search(label):
            continue
        rows = []
        for index, value in df[column].items():
            parsed = _number(value)
            if parsed is not None and parsed < 0:
                rows.append(index)
        if not rows:
            continue
        examples = df.loc[rows[:max_examples]].to_dict(orient="records")
        findings.append({
            "id": f"negative-amount-{position}",
            "kind": "negative_amount",
            "title": f"Negative values to review: {label}",
            "column": label,
            "rows": rows,
            "count": len(rows),
            "percent": len(rows) / len(df) * 100 if len(df) else 0.0,
            "severity": "Medium",
            "explanation": (
                f"Found {len(rows):,} negative value(s) in column '{label}'. "
                "Negative values may be valid—for example refunds, discounts, debt, "
                "or account balances. If approved, only these cells will be replaced with blanks."
            ),
            "actions": ["Replace with blank", "Skip"],
            "examples": examples,
            "uncertainty": "Review the business meaning before approving. No values are changed during analysis.",
            "metadata": {"column_position": position},
        })
    return findings
