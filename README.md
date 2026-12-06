# DataSaathi AI 🧹

An interactive data-cleaning assistant for CSV and Excel files. It profiles common data-quality issues, asks you what to do for each finding, previews the result, and exports cleaned data as CSV, Excel, or PDF.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit, then upload a `.csv`, `.xlsx`, or `.xlsm` file.

## What it checks

- Missing values, including affected rows and per-column counts
- Exact duplicate rows
- Leading/trailing whitespace and capitalization differences in text columns
- Numeric or date-like values stored as text
- Numeric outliers using the 1.5×IQR rule
- Constant numeric columns

Each finding includes a suggested action. Nothing is changed until you select your choices and submit them. You can keep every value unchanged. Always review the data and the suggestions: automated checks can flag legitimate values, and this MVP does not infer business-specific rules.

## Export formats

- **CSV** and **Excel** preserve the cleaned values.
- **PDF** is a paginated, printable table. Long cell values are shortened to fit; the PDF uses standard fonts and may replace unsupported glyphs. Prefer CSV or Excel when you need an exact machine-readable copy.

## Privacy

The app currently performs analysis locally in the Streamlit process and does not call an external AI service. Uploaded files are not intentionally saved by the app. If you deploy it publicly, configure deployment access and storage policies appropriately; this MVP is not designed for confidential or regulated data.

## Current scope

This is the first version: rule-based profiling and user-approved cleaning. “AI” in the project name describes the assistant experience; no generative AI model is connected yet. Additional checks, undo/audit history, larger-file support, and optional AI guidance can be added later.
