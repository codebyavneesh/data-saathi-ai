from __future__ import annotations

from datetime import date, datetime
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DataSaathi AI", page_icon="🧹", layout="wide")

st.title("🧹 DataSaathi AI")
st.caption("Upload your data, review what may need attention, choose what to fix, and export a cleaned file.")


def load_data(uploaded_file: Any) -> pd.DataFrame:
    """Load supported files without changing the source data."""
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if suffix == "csv":
        raw = uploaded_file.getvalue()
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return pd.read_csv(BytesIO(raw), encoding=encoding, low_memory=False)
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not read the CSV encoding. Please save it as UTF-8 and try again.")
    if suffix in ("xlsx", "xlsm"):
        return pd.read_excel(uploaded_file, engine="openpyxl")
    raise ValueError("Unsupported file type. Please upload a CSV or Excel (.xlsx/.xlsm) file.")


def issue(key: str, kind: str, column: str | None, title: str, detail: str,
          choices: list[str], examples: str = "") -> dict[str, Any]:
    return {"key": key, "kind": kind, "column": column, "title": title,
            "detail": detail, "choices": choices, "examples": examples}


def analyze(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find common quality issues; findings are suggestions, not automatic changes."""
    findings: list[dict[str, Any]] = []
    if df.empty:
        findings.append(issue("empty", "info", None, "No data rows", "The file has column headers but no data rows.", ["Keep as is"]))
        return findings

    missing_rows = int(df.isna().any(axis=1).sum())
    if missing_rows:
        findings.append(issue("missing_rows", "missing_rows", None, "Missing values",
                              f"{missing_rows:,} rows have at least one blank / missing value.",
                              ["Keep as is", "Drop rows with any missing values"]))

    duplicates = int(df.duplicated().sum())
    if duplicates:
        findings.append(issue("duplicates", "duplicates", None, "Duplicate rows",
                              f"{duplicates:,} fully duplicated rows were found.",
                              ["Keep as is", "Remove duplicate rows"]))

    for pos, column in enumerate(df.columns):
        series = df.iloc[:, pos]
        label = str(column) if str(column).strip() else f"Unnamed column {pos + 1}"
        col_key = f"col_{pos}"
        null_count = int(series.isna().sum())
        if null_count:
            findings.append(issue(f"missing_{pos}", "missing", label, f"Missing values in {label}",
                                  f"{null_count:,} of {len(df):,} values are missing ({null_count / len(df):.1%}).",
                                  ["Keep as is", "Drop rows missing this value", "Fill with mean", "Fill with median", "Fill with mode", "Fill with a custom value"]))
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            text = series.dropna().astype(str)
            whitespace = int((text != text.str.strip()).sum())
            if whitespace:
                findings.append(issue(f"whitespace_{pos}", "strip", label, f"Extra spaces in {label}",
                                      f"{whitespace:,} text values have leading or trailing spaces.",
                                      ["Keep as is", "Trim leading/trailing spaces"]))
            unique = text.str.strip().dropna()
            if len(unique) and unique.str.lower().nunique() < unique.nunique():
                findings.append(issue(f"case_{pos}", "case", label, f"Inconsistent capitalization in {label}",
                                      "Some values differ only by letter case (for example, 'North' and 'north').",
                                      ["Keep as is", "Convert text to lowercase", "Convert text to Title Case"]))
            numeric = pd.to_numeric(series, errors="coerce")
            nonblank = series.notna().sum()
            if nonblank and numeric.notna().sum() / nonblank >= 0.8 and numeric.notna().sum() < nonblank:
                examples = ", ".join(text[numeric.loc[text.index].isna()].head(3).tolist()) if len(text) else ""
                findings.append(issue(f"numeric_text_{pos}", "numeric_text", label, f"Possible numbers stored as text in {label}",
                                      f"{numeric.notna().sum():,} of {nonblank:,} nonblank values can be parsed as numbers.",
                                      ["Keep as is", "Convert valid values to numbers (unparseable values become blank)"], examples))
            parsed_dates = pd.to_datetime(series, errors="coerce")
            if nonblank and parsed_dates.notna().sum() / nonblank >= 0.8 and parsed_dates.notna().sum() < nonblank:
                findings.append(issue(f"date_text_{pos}", "date_text", label, f"Possible dates stored as text in {label}",
                                      f"{parsed_dates.notna().sum():,} of {nonblank:,} nonblank values look like dates.",
                                      ["Keep as is", "Convert valid values to dates (unparseable values become blank)"],
                                      ", ".join(text.head(3).tolist())))
        if pd.api.types.is_numeric_dtype(series):
            values = series.dropna()
            if len(values) >= 4:
                q1, q3 = values.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
                    if outliers:
                        findings.append(issue(f"outliers_{pos}", "outliers", label, f"Possible outliers in {label}",
                                              f"{outliers:,} values fall outside the 1.5×IQR range. These may be valid values.",
                                              ["Keep as is", "Replace outliers with blank", "Cap outliers at 1.5×IQR limits"]))
            if values.nunique() == 1:
                findings.append(issue(f"constant_{pos}", "info", label, f"Constant column: {label}",
                                      "Every nonblank value in this column is the same.", ["Keep as is"]))

    if not findings:
        findings.append(issue("clean", "info", None, "No common problems detected",
                              "The basic quality checks did not find any issues. Review the preview before exporting.", ["Keep as is"]))
    return findings


def apply_choices(source: pd.DataFrame, findings: list[dict[str, Any]], choices: dict[str, str], custom: dict[str, str]) -> pd.DataFrame:
    result = source.copy()
    for finding in findings:
        action = choices.get(finding["key"], "Keep as is")
        kind, column = finding["kind"], finding["column"]
        if action == "Keep as is" or kind == "info":
            continue
        if kind == "missing_rows" and action == "Drop rows with any missing values":
            result = result.dropna(how="any")
        elif kind == "duplicates" and action == "Remove duplicate rows":
            result = result.drop_duplicates()
        elif kind == "missing" and column in result.columns:
            if action == "Drop rows missing this value":
                result = result.dropna(subset=[column])
            elif action in ("Fill with mean", "Fill with median", "Fill with mode"):
                numeric = pd.to_numeric(result[column], errors="coerce")
                if action == "Fill with mean" and numeric.notna().any():
                    result[column] = result[column].fillna(numeric.mean())
                elif action == "Fill with median" and numeric.notna().any():
                    result[column] = result[column].fillna(numeric.median())
                elif action == "Fill with mode" and not result[column].mode(dropna=True).empty:
                    result[column] = result[column].fillna(result[column].mode(dropna=True).iloc[0])
            elif action == "Fill with a custom value":
                result[column] = result[column].fillna(custom.get(finding["key"], ""))
        elif kind == "strip" and column in result.columns and action == "Trim leading/trailing spaces":
            result[column] = result[column].map(lambda value: value.strip() if isinstance(value, str) else value)
        elif kind == "case" and column in result.columns:
            if action == "Convert text to lowercase":
                result[column] = result[column].map(lambda value: value.lower() if isinstance(value, str) else value)
            elif action == "Convert text to Title Case":
                result[column] = result[column].map(lambda value: value.title() if isinstance(value, str) else value)
        elif kind == "numeric_text" and column in result.columns and action.startswith("Convert"):
            result[column] = pd.to_numeric(result[column], errors="coerce")
        elif kind == "date_text" and column in result.columns and action.startswith("Convert"):
            result[column] = pd.to_datetime(result[column], errors="coerce")
        elif kind == "outliers" and column in result.columns:
            values = pd.to_numeric(result[column], errors="coerce")
            q1, q3 = values.quantile([0.25, 0.75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            mask = (values < low) | (values > high)
            if action == "Replace outliers with blank":
                result.loc[mask, column] = np.nan
            elif action == "Cap outliers at 1.5×IQR limits":
                result[column] = values.clip(lower=low, upper=high)
    return result.reset_index(drop=True)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def excel_bytes(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned Data")
    return output.getvalue()


def pdf_bytes(df: pd.DataFrame, source_name: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfgen import canvas

    output = BytesIO()
    page_width, page_height = landscape(A4)
    pdf = canvas.Canvas(output, pagesize=(page_width, page_height))
    margin, top = 32, page_height - 40
    columns = list(df.columns) or ["(no columns)"]
    col_chunk_size, rows_per_page = 6, 28
    total_col_pages = max(1, (len(columns) + col_chunk_size - 1) // col_chunk_size)
    row_starts = range(0, max(1, len(df)), rows_per_page)
    for row_start in row_starts:
        for col_page, col_start in enumerate(range(0, len(columns), col_chunk_size)):
            shown_cols = columns[col_start:col_start + col_chunk_size]
            pdf.setFont("Helvetica-Bold", 13)
            pdf.drawString(margin, top, "DataSaathi AI — Cleaned Data")
            pdf.setFont("Helvetica", 8)
            pdf.drawString(margin, top - 15, f"Source: {source_name} | Rows: {len(df):,} | Columns: {len(columns):,} | Column section {col_page + 1}/{total_col_pages}")
            available_width = page_width - 2 * margin
            cell_width = available_width / max(1, len(shown_cols))
            header_y = top - 42
            pdf.setFillColor(colors.HexColor("#e8eef7"))
            pdf.rect(margin, header_y - 4, available_width, 18, fill=1, stroke=0)
            pdf.setFillColor(colors.black)
            pdf.setFont("Helvetica-Bold", 7)
            for i, col in enumerate(shown_cols):
                pdf.drawString(margin + i * cell_width + 3, header_y + 2, str(col)[:28])
            pdf.setFont("Helvetica", 7)
            subset = df.iloc[row_start:row_start + rows_per_page]
            for r, (_, row) in enumerate(subset.iterrows()):
                y = header_y - 17 - r * 17
                for i, col in enumerate(shown_cols):
                    value = row[col]
                    text = "" if pd.isna(value) else str(value)
                    # Built-in PDF fonts are Latin-1; replace unsupported glyphs safely.
                    text = text.encode("latin-1", errors="replace").decode("latin-1")
                    pdf.drawString(margin + i * cell_width + 3, y, text[:40])
                if r % 2 == 1:
                    pdf.setStrokeColor(colors.HexColor("#eeeeee"))
                    pdf.line(margin, y - 4, page_width - margin, y - 4)
            pdf.setFont("Helvetica", 7)
            pdf.drawRightString(page_width - margin, 18, f"Rows {row_start + 1}–{min(row_start + rows_per_page, len(df))} | Page section {col_page + 1}/{total_col_pages}")
            pdf.showPage()
    pdf.save()
    return output.getvalue()


uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xlsm"], help="Your file is processed in this app session and is not sent to an AI service.")
if uploaded is None:
    st.info("Start by uploading a CSV or Excel file. The original file will not be changed.")
    st.stop()

try:
    original = load_data(uploaded)
except Exception as exc:
    st.error(f"Could not open this file: {exc}")
    st.stop()

if original.shape[1] == 0:
    st.error("This file has no columns to analyse.")
    st.stop()

st.subheader("Data overview")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{len(original):,}")
col2.metric("Columns", f"{original.shape[1]:,}")
col3.metric("Missing cells", f"{int(original.isna().sum().sum()):,}")
with st.expander("Preview uploaded data", expanded=True):
    st.dataframe(original.head(100), use_container_width=True)
findings = analyze(original)
st.subheader(f"Analysis: {len(findings)} finding(s)")
st.caption("These are automated checks, not guarantees. Outliers or unusual values can be valid—review each suggestion carefully.")
choices: dict[str, str] = {}
custom_values: dict[str, str] = {}
with st.form("cleaning_decisions"):
    for finding in findings:
        with st.container(border=True):
            st.markdown(f"**{finding['title']}**")
            st.write(finding["detail"])
            if finding["examples"]:
                st.caption(f"Examples: {finding['examples']}")
            selected = st.selectbox("What should DataSaathi do?", finding["choices"], key=f"choice_{finding['key']}")
            choices[finding["key"]] = selected
            if selected == "Fill with a custom value":
                custom_values[finding["key"]] = st.text_input("Value to use for missing cells", key=f"custom_{finding['key']}")
    submitted = st.form_submit_button("Apply my decisions and preview cleaned data", type="primary")

if submitted:
    cleaned = apply_choices(original, findings, choices, custom_values)
    st.session_state["cleaned_data"] = cleaned
    st.session_state["cleaned_source"] = uploaded.name

if "cleaned_data" in st.session_state:
    cleaned = st.session_state["cleaned_data"]
    st.subheader("Cleaned data preview")
    before, after = st.columns(2)
    before.metric("Original rows", f"{len(original):,}")
    after.metric("Cleaned rows", f"{len(cleaned):,}")
    st.dataframe(cleaned.head(100), use_container_width=True)
    st.markdown("#### Download cleaned file")
    stem = uploaded.name.rsplit(".", 1)[0]
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download CSV", csv_bytes(cleaned), f"{stem}_cleaned.csv", "text/csv", use_container_width=True)
    d2.download_button("Download Excel", excel_bytes(cleaned), f"{stem}_cleaned.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    d3.download_button("Download PDF", pdf_bytes(cleaned, uploaded.name), f"{stem}_cleaned.pdf", "application/pdf", use_container_width=True)
    st.caption("PDF output is a printable, paginated table. Long cell values are shortened for readability; CSV/Excel preserve full cell values.")
