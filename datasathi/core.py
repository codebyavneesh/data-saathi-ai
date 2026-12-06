from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
import re
from typing import Any

import numpy as np
import pandas as pd

MISSING_TOKENS = ("", "-", "?", "na", "n/a", "null", "none", "nan")
DATE_FORMATS = (
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$"), ("%Y-%m-%d",)),
    ("DD/MM/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"), ("%d/%m/%Y",)),
    ("DD-Mon-YY", re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{2,4}$"), ("%d-%b-%y", "%d-%b-%Y")),
    ("Month DD, YYYY", re.compile(r"^[A-Za-z]+\s+\d{1,2},\s*\d{4}$"), ("%B %d, %Y", "%b %d, %Y")),
    ("MM-DD-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$"), ("%m-%d-%Y",)),
)


def _finding(issue_id: str, kind: str, title: str, column: str | None, rows: list[Any],
             total_rows: int, severity: str, explanation: str, actions: list[str],
             examples: list[dict[str, Any]] | None = None, uncertainty: str = "",
             metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    unique_rows = list(dict.fromkeys(rows))
    count = len(unique_rows)
    return {"id": issue_id, "kind": kind, "title": title, "column": column, "rows": unique_rows,
            "count": count, "percent": (count / total_rows * 100) if total_rows else 0.0,
            "severity": severity, "explanation": explanation, "actions": actions,
            "examples": examples or [], "uncertainty": uncertainty, "metadata": metadata or {}}


def _examples(df: pd.DataFrame, rows: list[Any], column: Any | None = None, limit: int = 5) -> list[dict[str, Any]]:
    valid = [idx for idx in rows if idx in df.index][:limit]
    if not valid:
        return []
    view = df.loc[valid]
    if column is not None and column in view.columns:
        view = view[[column]]
    return view.head(limit).where(pd.notna(view), None).to_dict(orient="records")


def _token(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip().casefold()


def _is_missing(value: Any) -> bool:
    return _token(value) in MISSING_TOKENS


def _parse_date(value: Any) -> tuple[datetime | None, str | None]:
    text = str(value).strip()
    for name, pattern, formats in DATE_FORMATS:
        if pattern.fullmatch(text):
            for fmt in formats:
                try:
                    return datetime.strptime(text, fmt), name
                except ValueError:
                    pass
            return None, name
    return None, None


def _index_column(name: Any) -> bool:
    return bool(re.match(r"^(Unnamed:\s*\d+|index|row_?number)$", str(name).strip(), re.I))


def _text_column_kind(name: Any) -> str:
    label = str(name).lower()
    if re.search(r"email|e-mail", label): return "email"
    if re.search(r"(^|[_\s-])(id|key|identifier)([_\s-]|$)", label) or label in {"id", "order_id", "customer_id", "user_id"}: return "id"
    if re.search(r"name|address|description|comment|note|phone|mobile|telephone", label): return "free_text"
    return "categorical"


def _number(value: Any) -> float | None:
    """Parse common number strings; do not silently repair ambiguous letter-O values."""
    text = str(value).strip()
    text = re.sub(r"^(Rs\.?|INR)\s*", "", text, flags=re.I)
    text = re.sub(r"\s*(/-|₹|\$|€|£)$", "", text)
    text = text.replace(",", "").replace("₹", "").replace("$", "").replace("€", "").replace("£", "")
    try:
        value = float(text)
        return value if np.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def profile_dataset(df: pd.DataFrame, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Inspect raw string data. Findings are hypotheses and never mutate the input."""
    config = config or {}
    max_age = float(config.get("max_age", 100))
    min_quantity = float(config.get("min_quantity", 1))
    max_price = float(config.get("max_price", 1_000_000))
    checks_enabled = bool(config.get("cross_column_checks", False))
    findings: list[dict[str, Any]] = []
    total = len(df)
    if not len(df.columns):
        return [_finding("no-columns", "informational", "No columns found", None, [], total, "Critical", "The sheet has no columns to analyse.", ["Skip"])]
    if total == 0:
        return [_finding("no-rows", "informational", "No data rows", None, [], total, "Informational", "The sheet contains headers but no records.", ["Skip"])]

    tokens_by_column: dict[Any, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    blank_rows: list[Any] = []
    for idx, row in df.iterrows():
        if all(_token(value) == "" for value in row.tolist()):
            blank_rows.append(idx)
    if blank_rows:
        findings.append(_finding("empty-rows", "empty_rows", "Entirely empty rows", None, blank_rows, total, "Low",
                                 "Rows contain no visible values. Only these rows will be removed if approved.",
                                 ["Remove affected rows", "Skip"], _examples(df, blank_rows)))

    nonblank_row_indices = [idx for idx in df.index if idx not in set(blank_rows)]
    # Candidates are separated by token and column so the user approves each normalization explicitly.
    for col_pos, column in enumerate(df.columns):
        label = str(column)
        series = df[column]
        for idx, value in series.items():
            token = _token(value)
            if token in MISSING_TOKENS and idx not in blank_rows:
                tokens_by_column[column][token].append(idx)
        for token, rows in tokens_by_column[column].items():
            visible = "whitespace-only" if token == "" else str(df.at[rows[0], column])
            findings.append(_finding(f"missing-token-{col_pos}-{token or 'blank'}", "missing_token",
                                     f"Possible missing token in {label}: {visible!r}", label, rows, total, "Medium",
                                     f"Found {len(rows):,} occurrence(s) of token {visible!r}. It may be a valid literal value; approve converting only these cells to blank.",
                                     ["Convert token to blank", "Skip"], _examples(df, rows, column),
                                     "This is a candidate only; it is not normalized unless approved.", {"token": token}))

        blank_cells = [idx for idx in nonblank_row_indices if _token(df.at[idx, column]) == ""]
        if blank_cells:
            findings.append(_finding(f"blank-cell-{col_pos}", "missing", f"Blank cells: {label}", label, blank_cells, total, "Medium",
                                     f"{len(blank_cells):,} non-empty rows have no value in this column.",
                                     ["Fill with mean", "Fill with median", "Fill with mode", "Enter custom value", "Remove affected rows", "Skip"],
                                     _examples(df, blank_cells, column)))

    dup_columns = [column for column in df.columns if not _index_column(column)]
    if dup_columns:
        duplicate_mask = df.loc[nonblank_row_indices, dup_columns].duplicated(keep="first")
        duplicate_rows = df.loc[nonblank_row_indices].index[duplicate_mask].tolist()
        if duplicate_rows:
            findings.append(_finding("duplicate-rows", "duplicates", "Exact duplicate rows (index columns ignored)", None,
                                     duplicate_rows, total, "Medium", f"{len(duplicate_rows):,} rows repeat all non-index columns. Verify repeated transactions before removal.",
                                     ["Remove affected rows", "Skip"], _examples(df, duplicate_rows)))

    for pos, column in enumerate(df.columns):
        label = str(column)
        values = df[column].astype(str)
        live_rows = [idx for idx in nonblank_row_indices if not _is_missing(df.at[idx, column])]
        if not live_rows:
            continue
        live_values = values.loc[live_rows]
        # Constant columns include string-valued columns and are informational, not destructive.
        if live_values.nunique(dropna=False) == 1:
            findings.append(_finding(f"constant-{pos}", "constant", f"Constant column: {label}", label, live_rows, total,
                                     "Informational", f"All {len(live_rows):,} observed values are {live_values.iloc[0]!r}.", ["Skip"], _examples(df, live_rows[:5], column)))

        text_kind = _text_column_kind(label)
        is_textish = not all(_number(df.at[idx, column]) is not None for idx in live_rows)
        if is_textish:
            trim_rows = [idx for idx in live_rows if str(df.at[idx, column]) != str(df.at[idx, column]).strip()]
            if trim_rows:
                findings.append(_finding(f"whitespace-{pos}", "whitespace", f"Leading/trailing spaces: {label}", label,
                                         trim_rows, total, "Low", "Text has edge spaces; trimming may merge distinct categories.", ["Trim spaces", "Skip"], _examples(df, trim_rows, column)))
            repeated_rows = [idx for idx in live_rows if re.search(r"\s{2,}", str(df.at[idx, column]))]
            if repeated_rows:
                findings.append(_finding(f"extra-spaces-{pos}", "extra_spaces", f"Repeated internal spaces: {label}", label,
                                         repeated_rows, total, "Low", "Text contains repeated whitespace; approving normalizes repeated spaces in these rows.", ["Normalize repeated spaces", "Skip"], _examples(df, repeated_rows, column)))
            # Count only minority spellings within casefold groups and explain the variants.
            groups: dict[str, list[Any]] = defaultdict(list)
            for idx in live_rows:
                groups[str(df.at[idx, column]).strip().casefold()].append(idx)
            case_rows, group_notes = [], []
            for rows in groups.values():
                variants = Counter(str(df.at[idx, column]).strip() for idx in rows)
                if len(variants) > 1:
                    majority = max(variants.values())
                    for variant, count in variants.items():
                        group_notes.append(f"{variant} ({count})")
                        if count < majority:
                            case_rows.extend(idx for idx in rows if str(df.at[idx, column]).strip() == variant)
            if case_rows:
                findings.append(_finding(f"case-{pos}", "case", f"Capitalization variants: {label}", label, case_rows, total, "Low",
                                         "Minority variants only are counted. Variants: " + "; ".join(group_notes[:12]),
                                         ["Convert to lowercase", "Convert to Title Case", "Skip"], _examples(df, case_rows, column)))
            categories = list(pd.unique([str(df.at[idx, column]).strip() for idx in live_rows]))
            if text_kind == "categorical" and 1 < len(categories) <= 30 and len(live_rows) >= 5:
                pairs = []
                for i, left in enumerate(categories):
                    for right in categories[i + 1:]:
                        if min(len(left), len(right)) >= 4 and SequenceMatcher(None, left.casefold(), right.casefold()).ratio() >= .88:
                            pairs.append((left, right))
                if pairs:
                    affected_values = {item for pair in pairs for item in pair}
                    affected = [idx for idx in live_rows if str(df.at[idx, column]).strip() in affected_values]
                    findings.append(_finding(f"similar-category-{pos}", "similar_categories", f"Similar category labels: {label}", label,
                                             affected, total, "Informational", "Possible variants: " + "; ".join(f"{a} ↔ {b}" for a,b in pairs[:8]),
                                             ["Skip"], _examples(df, affected, column), "Similarity is a hint only; no automatic replacement is offered."))

            suspicious = [idx for idx in live_rows if re.search(r"Ã.|Â.|â€™|â€œ|â€", str(df.at[idx, column]))]
            if suspicious:
                findings.append(_finding(f"mojibake-{pos}", "encoding_noise", f"Possible encoding noise: {label}", label, suspicious,
                                         total, "Medium", "Text contains common mojibake markers such as 'Ã©'. Do not repair without verifying the source encoding.",
                                         ["Skip"], _examples(df, suspicious, column), "No automatic encoding repair is offered."))

        # Number-like text, currency formatting, and common suspicious numeric entries.
        parsed = {idx: _number(df.at[idx, column]) for idx in live_rows}
        parsed_count = sum(value is not None for value in parsed.values())
        currency_rows = [idx for idx in live_rows if re.search(r"Rs\.?|INR|₹|[$€£]|/-", str(df.at[idx, column]), re.I)]
        bad_numeric_look = [idx for idx in live_rows if re.search(r"\d", str(df.at[idx, column])) and re.search(r"[oO]", str(df.at[idx, column])) and text_kind != "free_text"]
        if currency_rows:
            findings.append(_finding(f"currency-{pos}", "currency", f"Currency-formatted numeric text: {label}", label, currency_rows,
                                     total, "Medium", "Currency strings detected (for example Rs. 450 or 1,299/-). Conversion removes formatting only; it does not convert currency.",
                                     ["Convert parseable values to numbers", "Skip"], _examples(df, currency_rows, column)))
        elif parsed_count and parsed_count < len(live_rows) and parsed_count / len(live_rows) >= .5:
            text_rows = [idx for idx in live_rows if parsed[idx] is not None]
            findings.append(_finding(f"numeric-text-{pos}", "numeric_text", f"Numbers stored as text: {label}", label, text_rows,
                                     total, "Medium", f"{parsed_count} of {len(live_rows)} values parse as numbers. Approving converts only these parseable cells.",
                                     ["Convert parseable values to numbers", "Skip"], _examples(df, text_rows, column)))
        if bad_numeric_look:
            findings.append(_finding(f"numeric-ambiguous-{pos}", "invalid_numeric", f"Ambiguous numeric values: {label}", label, bad_numeric_look,
                                     total, "Medium", "Values contain digit/letter mixtures such as '1,2OO'. They are not auto-corrected because O/0 intent is ambiguous.",
                                     ["Replace with blank", "Skip"], _examples(df, bad_numeric_look, column)))

        lower = label.lower()
        is_age = "age" in lower
        is_qty = any(term in lower for term in ("quantity", "qty"))
        is_price = any(term in lower for term in ("price", "amount", "total", "cost", "revenue"))
        numeric_rows = [idx for idx, value in parsed.items() if value is not None]
        invalid = []
        for idx in numeric_rows:
            value = parsed[idx]
            if (is_age and (value <= 0 or value > max_age)) or (is_qty and value < min_quantity) or (is_price and abs(value) > max_price):
                invalid.append(idx)
        if invalid:
            rules = []
            if is_age: rules.append(f"age must be > 0 and ≤ {max_age:g}")
            if is_qty: rules.append(f"quantity must be ≥ {min_quantity:g}")
            if is_price: rules.append(f"absolute value must be ≤ {max_price:g}")
            findings.append(_finding(f"numeric-range-{pos}", "invalid_numeric", f"Numeric values outside configured range: {label}", label, invalid,
                                     total, "High", "Configured check: " + "; ".join(rules) + ". Confirm business rules before changing these values.",
                                     ["Replace with blank", "Skip"], _examples(df, invalid, column)))

        # Per-value date format classification, including impossible calendar dates.
        date_named = bool(re.search(r"date|time", lower))
        parsed_dates: dict[Any, datetime] = {}
        format_counts: Counter[str] = Counter()
        invalid_dates: list[Any] = []
        for idx in live_rows:
            parsed_date, fmt = _parse_date(df.at[idx, column])
            if fmt:
                if parsed_date is None: invalid_dates.append(idx)
                else:
                    parsed_dates[idx] = parsed_date
                    format_counts[fmt] += 1
        if date_named and (format_counts or invalid_dates):
            valid_date_rows = list(parsed_dates)
            if len(format_counts) > 1 or any(fmt != "YYYY-MM-DD" for fmt in format_counts):
                detail = ", ".join(f"{fmt}: {count}" for fmt, count in format_counts.items())
                findings.append(_finding(f"date-formats-{pos}", "date_formats", f"Mixed / non-ISO date formats: {label}", label, valid_date_rows,
                                         total, "Medium", f"Recognized date formats: {detail}. Normalization changes only recognized date values to YYYY-MM-DD.",
                                         ["Normalize recognized dates to ISO", "Skip"], _examples(df, valid_date_rows, column),
                                         "Numeric dates can be ambiguous; verify DD/MM versus MM/DD meaning.", {"format_counts": dict(format_counts)}))
            if invalid_dates:
                findings.append(_finding(f"invalid-dates-{pos}", "invalid_dates", f"Impossible or invalid dates: {label}", label, invalid_dates,
                                         total, "High", f"{len(invalid_dates)} values match a known date pattern but are not valid calendar dates.",
                                         ["Replace with blank", "Skip"], _examples(df, invalid_dates, column)))
            future = [idx for idx, value in parsed_dates.items() if value.date() > datetime.now().date()]
            if future:
                findings.append(_finding(f"future-dates-{pos}", "future_dates", f"Future dates to review: {label}", label, future,
                                         total, "Informational", "Future dates can be valid for scheduled orders; review before changing.", ["Skip"], _examples(df, future, column)))

        if re.search(r"email|e-mail", lower):
            invalid_email = [idx for idx in live_rows if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", str(df.at[idx,column]).strip())]
            if invalid_email:
                findings.append(_finding(f"email-{pos}", "validation", f"Email format review: {label}", label, invalid_email, total,
                                         "Medium", "These values fail a simple address pattern; this does not verify address existence.", ["Skip"], _examples(df, invalid_email, column)))
        if re.search(r"phone|mobile|telephone", lower):
            invalid_phone = [idx for idx in live_rows if not re.fullmatch(r"[+()\d.\-\s]{7,}", str(df.at[idx,column]).strip())]
            if invalid_phone:
                findings.append(_finding(f"phone-{pos}", "validation", f"Phone format review: {label}", label, invalid_phone, total,
                                         "Informational", "These values do not match a basic phone pattern; country-specific formats vary.", ["Skip"], _examples(df, invalid_phone, column)))

        # Statistical outliers are warnings, not errors.
        if len(numeric_rows) >= 4:
            numeric_series = pd.Series({idx: parsed[idx] for idx in numeric_rows}, dtype=float)
            q1, q3 = numeric_series.quantile([.25,.75]); spread = q3-q1
            if spread > 0:
                outlier_rows = numeric_series.index[(numeric_series < q1-1.5*spread) | (numeric_series > q3+1.5*spread)].tolist()
                if outlier_rows:
                    findings.append(_finding(f"outlier-{pos}", "outlier", f"Potential statistical outliers: {label}", label, outlier_rows, total,
                                             "Informational", f"{len(outlier_rows)} values fall outside 1.5×IQR; unusual values may still be correct.",
                                             ["Replace with blank", "Cap at IQR bounds", "Skip"], _examples(df, outlier_rows, column), "No automatic correction is performed."))

    # Duplicate identifiers are divided into identical records and conflicting records.
    for pos, column in enumerate(df.columns):
        label = str(column)
        if not re.search(r"(^|[_\s-])(id|key|identifier)$", label, re.I) and label.lower() not in {"id", "order_id", "customer_id", "user_id"}:
            continue
        groups: dict[str, list[Any]] = defaultdict(list)
        for idx in nonblank_row_indices:
            value = str(df.at[idx, column]).strip()
            if value and value.casefold() not in MISSING_TOKENS: groups[value].append(idx)
        repeated = [idx for rows in groups.values() if len(rows)>1 for idx in rows]
        conflicting, same = [], []
        for rows in groups.values():
            if len(rows)<2: continue
            signatures = {tuple(str(df.at[idx,c]) for c in df.columns if c != column and not _index_column(c)) for idx in rows}
            (conflicting if len(signatures)>1 else same).extend(rows)
        if repeated:
            findings.append(_finding(f"duplicate-id-{pos}", "duplicate_id", f"Repeated identifier values: {label}", label, repeated,
                                     total, "High", f"{len(repeated)} rows share identifier values. Duplicate ID alone does not establish which row is correct.",
                                     ["Skip"], _examples(df, repeated), "No automatic row deletion is offered."))
        if conflicting:
            findings.append(_finding(f"conflicting-id-{pos}", "conflicting_id", f"Conflicting records share IDs: {label}", label, conflicting,
                                     total, "High", "The same identifier has different non-ID fields. Compare these rows and resolve manually; there is no blind drop action.",
                                     ["Skip"], _examples(df, conflicting), "Resolve the source-of-truth record outside this automatic action system."))

    if checks_enabled:
        columns_lower = {str(c).lower(): c for c in df.columns}
        order_col = next((c for c in df.columns if "order" in str(c).lower() and "date" in str(c).lower()), None)
        delivery_col = next((c for c in df.columns if any(k in str(c).lower() for k in ("delivery", "deliver", "ship")) and "date" in str(c).lower()), None)
        if order_col is not None and delivery_col is not None:
            bad = []
            for idx in df.index:
                order_date, _ = _parse_date(df.at[idx, order_col]); delivery_date, _ = _parse_date(df.at[idx, delivery_col])
                if order_date and delivery_date and delivery_date < order_date: bad.append(idx)
            if bad:
                findings.append(_finding("delivery-before-order", "cross_column", "Delivery date before order date", f"{order_col} / {delivery_col}", bad, total,
                                         "High", "Delivery precedes order in these rows. Confirm date formats and business meaning.", ["Skip"], _examples(df,bad)))
        qty_col = next((c for c in df.columns if re.search(r"quantity|qty",str(c),re.I)),None)
        unit_col = next((c for c in df.columns if re.search(r"unit.?price|price.?per.?unit",str(c),re.I)),None)
        total_col = next((c for c in df.columns if re.search(r"(^|[_\s])total($|[_\s])|order.?total|line.?total",str(c),re.I)),None)
        if qty_col is not None and unit_col is not None and total_col is not None:
            bad=[]
            for idx in df.index:
                q,p,t=(_number(df.at[idx,c]) for c in (qty_col,unit_col,total_col))
                if q is not None and p is not None and t is not None and not np.isclose(q*p,t,rtol=.01,atol=.01): bad.append(idx)
            if bad:
                findings.append(_finding("total-mismatch", "total_mismatch", "Total differs from quantity × unit price", f"{qty_col} / {unit_col} / {total_col}", bad,total,
                                         "Medium", "Calculated line total differs by more than 1% or 0.01. Discounts, tax, shipping, or rounding may explain the difference.",
                                         ["Set total to quantity × unit price", "Skip"], _examples(df,bad), "This check does not account for tax, discount, shipping, or currency."))
    return findings


def quality_score(df: pd.DataFrame) -> int:
    """Completeness only: 100 × non-missing cells / all cells; not a correctness score."""
    cells = int(df.shape[0] * df.shape[1])
    if cells == 0: return 0
    missing = sum(_is_missing(value) for value in df.to_numpy().ravel())
    return max(0, min(100, round(100 * (cells - missing) / cells)))


def _parse_numeric(value: Any) -> float | None:
    text = re.sub(r"^(Rs\.?|INR)\s*", "", str(value).strip(), flags=re.I)
    text = re.sub(r"\s*(/-|₹|\$|€|£)$", "", text)
    text = re.sub(r"[,₹$€£\s]", "", text)
    try:
        result = float(text)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError): return None


def apply_action(df: pd.DataFrame, finding: dict[str, Any], action: str, custom_value: str = "") -> tuple[pd.DataFrame, int]:
    """Pure transformation: apply a selected action only to finding rows/cells; return copy and change count."""
    result=df.copy(deep=True); before=df.copy(deep=True)
    rows=[idx for idx in finding.get("rows",[]) if idx in result.index]
    column=finding.get("column"); kind=finding.get("kind")
    if action in ("Skip","Leave unchanged",""): return result,0
    if action == "Remove affected rows": result=result.drop(index=rows)
    elif action == "Remove column" and column in result.columns: result=result.drop(columns=[column])
    elif action == "Convert token to blank" and column in result.columns:
        token=finding.get("metadata",{}).get("token","")
        for idx in rows:
            if _token(result.at[idx,column]) == token: result.at[idx,column]=""
    elif action in ("Fill with mean","Fill with median","Fill with mode","Enter custom value") and column in result.columns:
        vals=pd.Series([_parse_numeric(v) for v in result[column]],index=result.index,dtype="float64")
        if action in ("Fill with mean","Fill with median"):
            valid=vals.dropna()
            if not valid.empty:
                fill=valid.mean() if action=="Fill with mean" else valid.median()
                for idx in rows:
                    if _is_missing(result.at[idx,column]): result.at[idx,column]=str(fill)
        elif action=="Fill with mode":
            present=[result.at[idx,column] for idx in result.index if not _is_missing(result.at[idx,column])]
            modes=pd.Series(present,dtype="object").mode()
            if not modes.empty:
                for idx in rows:
                    if _is_missing(result.at[idx,column]): result.at[idx,column]=str(modes.iloc[0])
        else:
            for idx in rows:
                if _is_missing(result.at[idx,column]): result.at[idx,column]=custom_value
    elif action in ("Trim spaces","Normalize repeated spaces","Convert to lowercase","Convert to Title Case") and column in result.columns:
        for idx in rows:
            value=result.at[idx,column]
            if action=="Trim spaces": result.at[idx,column]=str(value).strip()
            elif action=="Normalize repeated spaces": result.at[idx,column]=re.sub(r"\s{2,}"," ",str(value))
            elif action=="Convert to lowercase": result.at[idx,column]=str(value).lower()
            else: result.at[idx,column]=str(value).title()
    elif action=="Convert to missing value" and column in result.columns:
        for idx in rows: result.at[idx,column]=""
    elif action in ("Convert parseable values to numbers","Normalize recognized dates to ISO") and column in result.columns:
        if action=="Convert parseable values to numbers":
            for idx in rows:
                parsed=_parse_numeric(result.at[idx,column])
                if parsed is not None: result.at[idx,column]=str(int(parsed)) if parsed.is_integer() else str(parsed)
        else:
            for idx in rows:
                parsed,_=_parse_date(result.at[idx,column])
                if parsed: result.at[idx,column]=parsed.strftime("%Y-%m-%d")
    elif action=="Replace with blank" and column in result.columns:
        for idx in rows: result.at[idx,column]=""
    elif action=="Cap at IQR bounds" and column in result.columns:
        numeric=pd.Series({idx:_parse_numeric(result.at[idx,column]) for idx in result.index}).dropna()
        if len(numeric)>=4:
            q1,q3=numeric.quantile([.25,.75]); spread=q3-q1
            for idx in rows:
                val=_parse_numeric(result.at[idx,column])
                if val is not None:
                    clipped=min(max(val,q1-1.5*spread),q3+1.5*spread)
                    if clipped != val: result.at[idx,column]=str(int(clipped)) if float(clipped).is_integer() else str(clipped)
    elif action=="Set total to quantity × unit price" and kind=="total_mismatch":
        columns=str(finding.get("column") or "").split(" / ")
        if len(columns)==3 and all(c in result.columns for c in columns):
            qcol,pcol,tcol=columns
            for idx in rows:
                q,p=_parse_numeric(result.at[idx,qcol]),_parse_numeric(result.at[idx,pcol])
                if q is not None and p is not None:
                    val=q*p; result.at[idx,tcol]=str(int(val)) if val.is_integer() else str(val)

    common_rows=before.index.intersection(result.index); common_cols=before.columns.intersection(result.columns)
    changed=0
    for idx in common_rows:
        for col in common_cols:
            left,right=before.at[idx,col],result.at[idx,col]
            if _is_missing(left) != _is_missing(right) or (not _is_missing(left) and str(left)!=str(right)): changed+=1
    return result,changed
