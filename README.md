# DataSaathi AI

**Your Data. Your Decisions. Cleaner Insights.**

DataSaathi AI is a browser-based, in-session data-cleaning assistant. Upload CSV or Excel data, review rule-based quality findings, choose actions, preview changes, and export CSV, Excel, or PDF. The application does not currently use a generative AI model; checks are transparent heuristics and never change data during analysis.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit address in your browser. Upload limit is 50 MB.

## Workflow

1. Upload `.csv`, `.xlsx`, or legacy `.xls`; choose a sheet for Excel.
2. Preview the source and click **Analyse dataset**.
3. Review findings in Data Analysis; examples and affected rows are available.
4. Select actions in Cleaning Workspace. Nothing is applied until approval.
5. Inspect original and cleaned data, undo the last batch, or restart from the unchanged original.
6. Export a cleaned dataset and a separate data quality report.

## Checks

Missing/empty values, wholly empty rows and columns, exact duplicate rows, repeated ID-like values, whitespace, capitalization, similar category labels, likely numeric/date text, currency symbols, simple email/phone pattern checks, numeric constant/all-zero columns, and IQR outliers. Some detectors are heuristics; findings include uncertainty notes where appropriate. No automatic category replacement or destructive action is made on upload.

## Quality score

The score is **completeness only**: `100 × non-missing cells / all cells`, rounded to an integer. It does not measure accuracy, validity, uniqueness, or business correctness. Zero-cell datasets score 0. A high score does not mean the data is perfect.

## Export limitations

- CSV is UTF-8 with BOM for broad spreadsheet compatibility.
- Excel is `.xlsx`, with frozen header, filters, and readable column widths.
- PDF includes a quality summary and up to 5,000 rows; tables with more than 12 columns are omitted for readability. Use CSV/Excel for full, machine-readable data.
- Legacy `.xls` reading uses `xlrd`; workbook macros, formulas, and original formatting are not preserved in the exported dataset.

## Privacy and deployment

Files are held in Streamlit session memory and are not intentionally saved by the app or sent to external AI services. Public deployment behavior also depends on the hosting provider's infrastructure, logs, backups, and session settings. Avoid uploading confidential, personal, or regulated data to an untrusted deployment. This MVP has a 50 MB UI upload limit and is not designed as an enterprise security boundary.

## Tests

```bash
pytest -q
```

The tests cover detection without mutation, approved transformations, duplicate removal, completeness scoring, CSV parsing, and Excel export.

## Deploy

A simple public deployment can use Streamlit Community Cloud: connect this repository, set `app.py` as the entry point, and install packages from `requirements.txt`. Check the host's current privacy and resource limits before publishing. The repository is ready for that deployment flow; no deployment has been performed automatically.
