from __future__ import annotations

import csv
from io import BytesIO, StringIO
from typing import Any

import pandas as pd


def _decode_csv(raw: bytes) -> tuple[str, str]:
    candidates = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    for encoding in candidates:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode this CSV. Please save it with a supported text encoding.")


def read_uploaded(uploaded: Any, sheet_name: str | None = None) -> pd.DataFrame:
    """Read an analysis/export copy. CSV values stay strings; original bytes are kept separately by the app."""
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if name.endswith(".csv"):
        text, encoding = _decode_csv(raw)
        try:
            frame = pd.read_csv(BytesIO(raw), encoding=encoding, dtype=str, keep_default_na=False,
                                na_filter=False, skip_blank_lines=False, low_memory=False)
        except Exception as exc:
            raise ValueError(f"Could not parse this CSV: {exc}") from exc
        if len(frame.columns) == 0:
            raise ValueError("No columns were found in this CSV.")
        # Pandas represents a physically blank record as NaN even with NA parsing disabled.
        frame = frame.fillna("").astype(str)
        return frame
    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        try:
            book = pd.ExcelFile(BytesIO(raw), engine=engine)
            selected = sheet_name or book.sheet_names[0]
            if selected not in book.sheet_names:
                raise ValueError("Select a valid worksheet.")
            frame = pd.read_excel(book, sheet_name=selected, dtype=object)
            return frame.map(lambda value: "" if pd.isna(value) else str(value))
        except ImportError as exc:
            if name.endswith(".xls"):
                raise ValueError("Legacy .xls support needs xlrd. Please install requirements or save as .xlsx.") from exc
            raise
    raise ValueError("Unsupported file. Upload CSV, .xlsx, or .xls.")


def parsed_copy(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build a disposable detection copy; do not use it as the source for cleaning/export."""
    parsed = raw_df.copy(deep=True)
    missing_tokens = {"", "na", "n/a", "nan", "none", "null"}
    for column in parsed.columns:
        values = parsed[column].astype("string")
        parsed[column] = parsed[column].mask(values.str.strip().str.casefold().isin(missing_tokens), pd.NA)
        nonmissing = parsed[column].dropna()
        if nonmissing.empty:
            continue
        numeric = pd.to_numeric(nonmissing, errors="coerce")
        if numeric.notna().all():
            converted = pd.to_numeric(parsed[column], errors="coerce")
            parsed[column] = converted
            continue
        try:
            dates = pd.to_datetime(nonmissing, errors="coerce", format="mixed")
            if dates.notna().all():
                parsed[column] = pd.to_datetime(parsed[column], errors="coerce", format="mixed")
        except (ValueError, TypeError):
            pass
    return parsed


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8-sig", lineterminator="\n").encode("utf-8-sig")


def export_csv(raw_bytes: bytes | None, original: pd.DataFrame | None, cleaned: pd.DataFrame,
               source_name: str | None = None) -> bytes:
    """Return exact source bytes for a no-op CSV; otherwise serialize the raw-string working copy."""
    is_csv = bool(source_name and source_name.lower().endswith(".csv"))
    if is_csv and raw_bytes is not None and original is not None and cleaned.equals(original):
        return raw_bytes
    if is_csv and raw_bytes is not None:
        text, encoding = _decode_csv(raw_bytes)
        line_ending = "\r\n" if "\r\n" in text else ("\r" if "\r" in text and "\n" not in text else "\n")
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=",\t;|")
            separator, quotechar, quoting, escapechar = dialect.delimiter, dialect.quotechar, dialect.quoting, dialect.escapechar
        except csv.Error:
            separator, quotechar, quoting, escapechar = ",", '"', csv.QUOTE_MINIMAL, None
        output = StringIO(newline="")
        cleaned.to_csv(output, index=False, sep=separator, quotechar=quotechar, quoting=quoting,
                       escapechar=escapechar, lineterminator=line_ending)
        content = output.getvalue()
        # Preserve a UTF-8 BOM when the source used one; otherwise retain decoded encoding.
        if raw_bytes.startswith(b"\xef\xbb\xbf") and encoding == "utf-8-sig":
            return content.encode("utf-8-sig")
        return content.encode(encoding)
    return csv_bytes(cleaned)


def excel_bytes(df: pd.DataFrame) -> bytes:
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned Data")
        ws = writer.sheets["Cleaned Data"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="172B4D")
            cell.alignment = Alignment(wrap_text=True)
        for idx, column in enumerate(df.columns, 1):
            values = [str(column)] + [str(v)[:70] for v in df[column].head(500).dropna()]
            ws.column_dimensions[get_column_letter(idx)].width = min(max(max(map(len, values), default=12) + 2, 12), 36)
    return output.getvalue()


def report_csv_bytes(report: dict[str, Any]) -> bytes:
    rows = [{"section": section, "item": key, "value": value} for section, values in report.items() for key, value in values.items()]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def pdf_bytes(df: pd.DataFrame, report: dict[str, Any], max_rows: int = 5000) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.units import mm
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=landscape(A4), rightMargin=12*mm, leftMargin=12*mm, topMargin=12*mm, bottomMargin=12*mm)
    styles = getSampleStyleSheet()
    story = [Paragraph("DataSaathi AI — Cleaned Dataset", styles["Title"]), Spacer(1, 5*mm)]
    for section, values in report.items():
        story.append(Paragraph(section, styles["Heading2"]))
        table_data = [[str(k), str(v)] for k, v in values.items()]
        if table_data:
            table = Table(table_data, colWidths=[55*mm, 190*mm], repeatRows=0)
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.HexColor("#eaf0f6")), ("GRID", (0,0), (-1,-1), .25, colors.lightgrey), ("VALIGN", (0,0), (-1,-1), "TOP"), ("FONTSIZE", (0,0), (-1,-1), 8)]))
            story.extend([table, Spacer(1, 4*mm)])
    if len(df.columns) > 12:
        story.append(Paragraph(f"Dataset table omitted: {len(df.columns)} columns exceeds the PDF readability limit of 12. Download CSV or Excel for the complete data.", styles["BodyText"]))
    else:
        exported = df.head(max_rows)
        story.append(Paragraph("Cleaned data preview", styles["Heading2"]))
        if len(df) > max_rows:
            story.append(Paragraph(f"PDF includes the first {max_rows:,} of {len(df):,} rows. Download CSV or Excel for the complete dataset.", styles["BodyText"]))
        data = [[Paragraph(str(c)[:50], styles["BodyText"]) for c in exported.columns]]
        for row in exported.itertuples(index=False, name=None):
            data.append([Paragraph("" if pd.isna(v) else str(v)[:120], styles["BodyText"]) for v in row])
        width = 270*mm / max(1, len(df.columns))
        table = Table(data, colWidths=[width]*len(df.columns), repeatRows=1, splitByRow=1)
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#172B4D")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .25, colors.lightgrey), ("VALIGN", (0,0), (-1,-1), "TOP"), ("FONTSIZE", (0,0), (-1,-1), 6), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f5f7fa")])]))
        story.append(table)
    doc.build(story)
    return output.getvalue()
