# DataSaathi AI

**Your Data. Your Decisions. Cleaner Insights.**

A Streamlit/Pandas data cleaning assistant. Upload CSV/Excel files as raw strings, inspect rule-based findings, explicitly approve selected transformations, compare the working copy, and export. It does not call a paid or external AI API, and it does not auto-clean on analysis.

## Run on Windows or macOS/Linux

Python 3.10+:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Windows cmd: .venv\\Scripts\\activate.bat
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Workflow and safety

1. Upload `.csv`, `.xlsx`, or `.xls` (50 MB UI limit); select an Excel worksheet.
2. CSV cells are loaded as strings with Pandas NA inference disabled. Original bytes are retained in session memory.
3. Analysis does not modify the source. Missing tokens such as `-`, `?`, `na`, `N/A`, `null`, `none`, and `nan` are surfaced as separate candidates per column; they are not normalized unless approved.
4. Review affected values/examples and select actions. Only approved affected cells/rows are modified in a working copy. The uploaded source stays unchanged.
5. A CSV export with no applied decisions returns the exact uploaded bytes. After a decision, CSV export preserves the delimiter, line endings, and encoding where possible; CSV quoting may be regenerated.
6. Export shows before/after rows, columns, changed cells, removed rows, and operation history.

## Detection

- Blank rows/cells, candidate missing tokens, exact duplicate rows ignoring common index columns.
- Repeated and conflicting identifier rows (conflicting records do not offer blind deletion).
- Recognized date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `DD-Mon-YY`, `Month DD, YYYY`, `MM-DD-YYYY`), impossible dates, and optional cross-column order/delivery validation.
- Currency and text-numeric patterns; suspicious numeric entries; configurable age/quantity/amount thresholds.
- Optional quantity × unit price comparison, whitespace, minority capitalization variants, low-cardinality category similarity, encoding noise, email/phone format checks, constant columns, and IQR outliers.

All detections are heuristics. For example, outliers, repeated IDs, negative amounts, future dates, and similar categories may be legitimate. Configure thresholds and review examples. Quality score is completeness only: `100 × non-missing cells / all cells`; it is not a correctness score.

## Export caveats

CSV preserves raw text and exports exact original bytes when no decision was applied. A changed CSV retains the source delimiter/line endings/encoding if detectable, but quoting may be regenerated. Excel output is a new `.xlsx` and does not preserve workbook formulas, macros, or formatting. PDF includes a summary and at most 5,000 rows/12 columns; CSV/Excel are the complete data exports.

## Tests

Run `pytest -q`. Regression coverage includes no-op byte-identical CSV export, approved blank-row removal, scoped changes, missing-token decisions, date formats/impossible dates, configurable range checks, conflicting identifiers, category-noise limits, upload and Excel export.

## Deployment

Connect this repository and `main` branch to Streamlit Community Cloud with `app.py` as the entry point. Commits to the connected branch normally trigger a redeploy; the public site changes only after the deployment succeeds. Check hosting logs/status if it remains unchanged. Public hosting has provider-specific logs/session policies; do not upload confidential data to an untrusted host.
