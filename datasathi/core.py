from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any
import re

import numpy as np
import pandas as pd


def _finding(issue_id: str, kind: str, title: str, column: str | None, rows: list[Any],
             total_rows: int, severity: str, explanation: str, actions: list[str],
             examples: list[dict[str, Any]] | None = None, uncertainty: str = "") -> dict[str, Any]:
    unique_rows = list(dict.fromkeys(rows))
    count = len(unique_rows)
    return {
        "id": issue_id, "kind": kind, "title": title, "column": column,
        "rows": unique_rows, "count": count,
        "percent": (count / total_rows * 100) if total_rows else 0.0,
        "severity": severity, "explanation": explanation, "actions": actions,
        "examples": examples or [], "uncertainty": uncertainty,
    }


def _examples(df: pd.DataFrame, rows: list[Any], column: Any | None = None, limit: int = 5) -> list[dict[str, Any]]:
    valid = [idx for idx in rows if idx in df.index][:limit]
    if not valid:
        return []
    view = df.loc[valid]
    if column is not None and column in view.columns:
        view = view[[column]]
    return view.head(limit).where(pd.notna(view), None).to_dict(orient="records")


def profile_dataset(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rule-based quality checks. Findings are hypotheses; this function never mutates df."""
    findings: list[dict[str, Any]] = []
    if len(df.columns) == 0:
        return [_finding("no-columns", "informational", "No columns found", None, [], len(df), "Critical",
                         "The uploaded sheet has no columns to analyse.", ["Skip"])]
    total = len(df)
    if total == 0:
        findings.append(_finding("no-rows", "informational", "No data rows", None, [], total, "Informational",
                                 "This sheet contains column headers but no data rows.", ["Skip"]))
        return findings

    # Entirely blank rows/cells should not be hidden by normal missing-value checks.
    blank_row_mask = df.isna().all(axis=1)
    blank_rows = df.index[blank_row_mask].tolist()
    if blank_rows:
        findings.append(_finding("empty-rows", "empty_rows", "Entirely empty rows", None, blank_rows, total,
                                 "Low", "Rows with no values are usually accidental separators, but may be intentional layout.",
                                 ["Remove affected rows", "Skip"], _examples(df, blank_rows)))

    dup_mask = df.duplicated(keep="first")
    dup_rows = df.index[dup_mask].tolist()
    if dup_rows:
        findings.append(_finding("duplicate-rows", "duplicates", "Completely duplicated rows", None, dup_rows, total,
                                 "Medium", "Rows match all columns of an earlier row. Repeated transactions can be legitimate; verify before removing.",
                                 ["Remove affected rows", "Skip"], _examples(df, dup_rows)))

    for pos, column in enumerate(df.columns):
        series = df.iloc[:, pos]
        label = str(column) if str(column).strip() else f"Unnamed column {pos + 1}"
        key = f"c{pos}"
        missing_mask = series.isna() | (series.astype("string").str.strip() == "")
        missing_rows = df.index[missing_mask.fillna(False)].tolist()
        if len(missing_rows) == total:
            findings.append(_finding(f"empty-col-{key}", "empty_column", f"Entirely empty column: {label}", label,
                                     missing_rows, total, "Low", "Every row is blank or missing in this column.",
                                     ["Remove column", "Skip"], _examples(df, missing_rows, column)))
        elif missing_rows:
            pct = len(missing_rows) / total * 100
            findings.append(_finding(f"missing-{key}", "missing", f"Missing values: {label}", label,
                                     missing_rows, total, "High" if pct >= 30 else "Medium",
                                     f"{len(missing_rows):,} of {total:,} rows ({pct:.1f}%) are blank or missing. Filling values can introduce assumptions.",
                                     ["Fill with mean", "Fill with median", "Fill with mode", "Enter custom value", "Remove affected rows", "Skip"],
                                     _examples(df, missing_rows, column)))

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            texts = series.dropna().astype(str)
            stripped = texts.str.strip()
            whitespace_idx = texts.index[texts != stripped].tolist()
            if whitespace_idx:
                findings.append(_finding(f"whitespace-{key}", "whitespace", f"Leading/trailing spaces: {label}", label,
                                         whitespace_idx, total, "Low", "Text values contain whitespace at their edges; trimming may merge distinct categories.",
                                         ["Trim spaces", "Skip"], _examples(df, whitespace_idx, column)))
            extra_idx = texts.index[texts.str.contains(r"\s{2,}", regex=True)].tolist()
            if extra_idx:
                findings.append(_finding(f"internal-space-{key}", "extra_spaces", f"Repeated internal spaces: {label}", label,
                                         extra_idx, total, "Low", "Some values contain multiple consecutive spaces.",
                                         ["Normalize repeated spaces", "Skip"], _examples(df, extra_idx, column)))
            empty_idx = series.index[series.notna() & (series.astype(str).str.strip() == "")].tolist()
            if empty_idx:
                findings.append(_finding(f"empty-text-{key}", "empty_text", f"Empty text strings: {label}", label,
                                         empty_idx, total, "Low", "Empty strings are not always interpreted as missing values.",
                                         ["Convert to missing value", "Skip"], _examples(df, empty_idx, column)))
            # Case inconsistencies: only present when case folding makes categories collide.
            clean_text = stripped.dropna()
            folded = {}
            for value in clean_text.unique():
                folded.setdefault(value.casefold(), set()).add(value)
            case_values = {v for group in folded.values() if len(group) > 1 for v in group}
            case_idx = texts.index[texts.isin(case_values)].tolist()
            if case_idx:
                findings.append(_finding(f"case-{key}", "case", f"Capitalization differs: {label}", label,
                                         case_idx, total, "Low", "Values differ only by capitalization. Standardizing can change proper nouns or codes.",
                                         ["Convert to lowercase", "Convert to Title Case", "Skip"], _examples(df, case_idx, column)))
            # Near-duplicate category candidates, kept informational until reviewed.
            categories = list(pd.unique(stripped.dropna()))
            near_pairs = []
            if 1 < len(categories) <= 150:
                for i, left in enumerate(categories):
                    for right in categories[i + 1:]:
                        if len(left) >= 4 and len(right) >= 4 and left.casefold() != right.casefold() and SequenceMatcher(None, left.casefold(), right.casefold()).ratio() >= 0.88:
                            near_pairs.append((left, right))
            if near_pairs:
                affected = texts.index[texts.isin({v for pair in near_pairs for v in pair})].tolist()
                details = "; ".join(f"{a} ↔ {b}" for a, b in near_pairs[:5])
                findings.append(_finding(f"similar-category-{key}", "similar_categories", f"Similar category labels: {label}", label,
                                         affected, total, "Informational", f"Possible spelling variants: {details}. Similarity is only a suggestion.",
                                         ["Skip"], _examples(df, affected, column), "Review values manually; no automatic replacement is offered."))

            nonblank = series.notna() & (series.astype(str).str.strip() != "")
            parsed_num = pd.to_numeric(series.astype(str).str.replace(r"[$€£,\s]", "", regex=True), errors="coerce")
            valid_num = int(parsed_num[nonblank].notna().sum())
            nonblank_count = int(nonblank.sum())
            if nonblank_count >= 2 and valid_num / nonblank_count >= 0.7 and valid_num < nonblank_count:
                bad = df.index[nonblank & parsed_num.isna()].tolist()
                currency_rows = df.index[nonblank & series.astype(str).str.contains(r"[$€£]", regex=True)].tolist()
                if currency_rows:
                    findings.append(_finding(f"currency-{key}", "currency", f"Currency symbols in numeric text: {label}", label,
                                             currency_rows, total, "Medium", "Currency-formatted strings can be difficult to calculate consistently. Currency and scale should be confirmed.",
                                             ["Remove currency symbols and convert to number", "Skip"], _examples(df, currency_rows, column),
                                             "Conversion removes symbols; it does not infer or convert currencies."))
                elif bad:
                    findings.append(_finding(f"numeric-text-{key}", "numeric_text", f"Numbers stored as text: {label}", label,
                                             bad, total, "Medium", f"{valid_num:,} of {nonblank_count:,} nonblank values parse as numbers; some values do not.",
                                             ["Convert parseable values to numbers", "Skip"], _examples(df, bad, column)))

            date_parse = pd.to_datetime(series, errors="coerce", format="mixed")
            date_count = int(date_parse[nonblank].notna().sum())
            if nonblank_count >= 2 and date_count / nonblank_count >= 0.7 and date_count < nonblank_count:
                bad = df.index[nonblank & date_parse.isna()].tolist()
                findings.append(_finding(f"date-text-{key}", "date_text", f"Possible inconsistent dates: {label}", label,
                                         bad, total, "Medium", f"{date_count:,} nonblank values parse as dates while others do not. Ambiguous formats may be interpreted differently.",
                                         ["Convert parseable values to dates", "Skip"], _examples(df, bad, column),
                                         "Date parsing can be ambiguous (for example, day/month versus month/day). Inspect the preview."))
            if re.search(r"email|e-mail", label, re.I):
                email_mask = nonblank & ~series.astype(str).str.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", na=False)
                invalid = df.index[email_mask].tolist()
                if invalid:
                    findings.append(_finding(f"email-{key}", "validation", f"Email format review: {label}", label, invalid, total,
                                             "Medium", "Values do not match a simple email pattern. This does not verify that an address exists.",
                                             ["Skip"], _examples(df, invalid, column), "Validation is format-only; do not treat as proof of deliverability."))
            if re.search(r"phone|mobile|telephone", label, re.I):
                phone_mask = nonblank & ~series.astype(str).str.match(r"^[+()\d.\-\s]{7,}$", na=False)
                invalid = df.index[phone_mask].tolist()
                if invalid:
                    findings.append(_finding(f"phone-{key}", "validation", f"Phone format review: {label}", label, invalid, total,
                                             "Informational", "Values contain characters outside a basic phone-number pattern; country-specific formats vary.",
                                             ["Skip"], _examples(df, invalid, column), "No region-specific phone number validation is performed."))

        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            nonnull = values.dropna()
            if len(nonnull) and nonnull.nunique() == 1:
                findings.append(_finding(f"constant-{key}", "constant", f"Constant column: {label}", label,
                                         nonnull.index.tolist(), total, "Informational", "All observed nonmissing values are identical.", ["Skip"], _examples(df, nonnull.index.tolist(), column)))
            if len(nonnull) and (nonnull == 0).all():
                findings.append(_finding(f"zero-{key}", "zero_column", f"All-zero column: {label}", label,
                                         nonnull.index.tolist(), total, "Low", "Every nonmissing value is zero.", ["Remove column", "Skip"], _examples(df, nonnull.index.tolist(), column)))
            if len(nonnull) >= 4:
                q1, q3 = nonnull.quantile([.25, .75])
                spread = q3 - q1
                if spread > 0:
                    mask = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
                    outliers = df.index[mask.fillna(False)].tolist()
                    if outliers:
                        findings.append(_finding(f"outlier-{key}", "outlier", f"Potential statistical outliers: {label}", label,
                                                 outliers, total, "Informational", f"{len(outliers):,} values are outside the 1.5×IQR range. They may be valid observations.",
                                                 ["Replace with missing", "Cap at IQR bounds", "Skip"], _examples(df, outliers, column),
                                                 "Anomaly detection is not a judgment of correctness; negative values may be valid."))
            if re.search(r"age|quantity|count|price|amount|revenue|salary|income|balance", label, re.I):
                negatives = df.index[values < 0].tolist()
                if negatives:
                    findings.append(_finding(f"negative-{key}", "negative", f"Negative values to review: {label}", label,
                                             negatives, total, "Informational", "Negative values may be valid (for example, refunds, debt, or account balances). Review context.",
                                             ["Replace with missing", "Skip"], _examples(df, negatives, column), "No values are changed automatically."))

    # Likely identifier uniqueness and duplicate IDs.
    for pos, column in enumerate(df.columns):
        label = str(column)
        if re.search(r"(^|[_\s-])(id|key|identifier)$", label, re.I) or label.lower() in {"id", "customer_id", "order_id", "user_id"}:
            nonnull = df[column].notna()
            dup_mask = df[column].duplicated(keep=False) & nonnull
            rows = df.index[dup_mask].tolist()
            if rows:
                findings.append(_finding(f"duplicate-id-{pos}", "duplicate_id", f"Repeated identifier values: {label}", label, rows,
                                         total, "High", "Identifier-like values repeat. This may indicate duplicate entities, or the column may not be a unique key.",
                                         ["Skip"], _examples(df, rows, column), "No rows are removed because identifier semantics are uncertain."))

    return findings


def quality_score(df: pd.DataFrame) -> int:
    """Transparent completeness score: 100 × nonmissing cells / all cells; not overall correctness."""
    cells = int(df.shape[0] * df.shape[1])
    if cells == 0:
        return 0
    missing = int(df.isna().sum().sum())
    return max(0, min(100, round(100 * (cells - missing) / cells)))


def apply_action(df: pd.DataFrame, finding: dict[str, Any], action: str, custom_value: str = "") -> tuple[pd.DataFrame, int]:
    """Apply one explicitly selected action to a copy; preserve original index for audit and undo."""
    result = df.copy(deep=True)
    rows = [idx for idx in finding.get("rows", []) if idx in result.index]
    column = finding.get("column")
    before = result.copy(deep=True)
    if action in ("Skip", "Leave unchanged", ""):
        return result, 0
    if action == "Remove affected rows":
        result = result.drop(index=rows)
    elif action == "Remove column" and column in result.columns:
        result = result.drop(columns=[column])
    elif action == "Fill with mean" and column in result.columns:
        nums = pd.to_numeric(result[column], errors="coerce")
        if nums.notna().any():
            result[column] = nums.fillna(nums.mean())
    elif action == "Fill with median" and column in result.columns:
        nums = pd.to_numeric(result[column], errors="coerce")
        if nums.notna().any():
            result[column] = nums.fillna(nums.median())
    elif action == "Fill with mode" and column in result.columns:
        modes = result[column].mode(dropna=True)
        if not modes.empty:
            result[column] = result[column].fillna(modes.iloc[0])
    elif action == "Enter custom value" and column in result.columns:
        result[column] = result[column].replace(r"^\s*$", np.nan, regex=True).fillna(custom_value)
    elif action == "Trim spaces" and column in result.columns:
        result[column] = result[column].map(lambda x: x.strip() if isinstance(x, str) else x)
    elif action == "Normalize repeated spaces" and column in result.columns:
        result[column] = result[column].map(lambda x: re.sub(r"\s{2,}", " ", x) if isinstance(x, str) else x)
    elif action == "Convert to missing value" and column in result.columns:
        result[column] = result[column].replace(r"^\s*$", np.nan, regex=True)
    elif action == "Convert to lowercase" and column in result.columns:
        result[column] = result[column].map(lambda x: x.lower() if isinstance(x, str) else x)
    elif action == "Convert to Title Case" and column in result.columns:
        result[column] = result[column].map(lambda x: x.title() if isinstance(x, str) else x)
    elif action == "Convert parseable values to numbers" and column in result.columns:
        result[column] = pd.to_numeric(result[column].astype(str).str.replace(r"[$€£,\s]", "", regex=True), errors="coerce")
    elif action == "Remove currency symbols and convert to number" and column in result.columns:
        result[column] = pd.to_numeric(result[column].astype(str).str.replace(r"[$€£,\s]", "", regex=True), errors="coerce")
    elif action == "Convert parseable values to dates" and column in result.columns:
        result[column] = pd.to_datetime(result[column], errors="coerce", format="mixed")
    elif action in ("Replace with missing", "Replace outliers with blank") and column in result.columns:
        result.loc[rows, column] = np.nan
    elif action in ("Cap at IQR bounds", "Cap outliers at 1.5×IQR limits") and column in result.columns:
        numeric = pd.to_numeric(result[column], errors="coerce")
        q1, q3 = numeric.quantile([.25, .75])
        spread = q3 - q1
        if pd.notna(spread):
            result[column] = numeric.clip(q1 - 1.5 * spread, q3 + 1.5 * spread)
    changed = int((before.fillna("__DS_NA__").astype(str) != result.reindex(before.index).fillna("__DS_NA__").astype(str)).to_numpy().sum())
    return result, changed
