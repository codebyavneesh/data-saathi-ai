from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from datasathi.core import apply_action, profile_dataset, quality_score
from datasathi.io import csv_bytes, export_csv, excel_bytes, parsed_copy, pdf_bytes, read_uploaded, report_csv_bytes

st.set_page_config(page_title="DataSaathi AI", page_icon="🧹", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172b4d; --muted:#667085; --line:#e6eaf0; --surface:#fff; --accent:#286a5d; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: #f5f7fa; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e6eaf0; }
h1,h2,h3 { font-family:'Manrope',sans-serif!important; color:#172b4d; letter-spacing:-.03em; }
.hero { background:#fff; border:1px solid var(--line); border-radius:18px; padding:28px 30px; margin:4px 0 20px; }
.hero-kicker { color:#286a5d; font-weight:700; font-size:12px; letter-spacing:.12em; text-transform:uppercase; }
.hero-title { font-family:Manrope,sans-serif; font-size:32px; line-height:1.2; font-weight:800; color:#172b4d; margin:7px 0; }
.hero-copy { color:#667085; font-size:15px; max-width:760px; }
.metric-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:17px 18px; min-height:110px; }
.metric-label { color:#667085; font-size:13px; }
.metric-value { color:#172b4d; font-size:28px; font-weight:800; font-family:Manrope,sans-serif; margin-top:5px; }
.pill { display:inline-block; padding:4px 9px; border-radius:99px; font-size:11px; font-weight:700; background:#edf2f7; color:#475467; }
.issue-card { background:white; border:1px solid #e6eaf0; border-radius:14px; padding:18px; margin:10px 0; }
.small-note { color:#667085; font-size:12px; }
div[data-testid="stFileUploader"] { background:white; border:1px dashed #b6c4d2; border-radius:14px; padding:12px; }
.stButton>button[kind="primary"] { background:#286a5d; border-color:#286a5d; }
@media (prefers-color-scheme: dark) { .stApp {background:#0d1420;} .hero,.metric-card,.issue-card {background:#141f2d;border-color:#263447;} h1,h2,h3,.hero-title,.metric-value {color:#eef4fb!important;} .hero-copy,.metric-label,.small-note {color:#a7b3c2;} }
</style>
""", unsafe_allow_html=True)

NAV = ["Dashboard", "Upload Dataset", "Data Analysis", "Cleaning Workspace", "Data Preview", "Cleaning History", "Export Data", "About DataSaathi"]
for key, default in {"page": "Dashboard", "original": None, "cleaned": None, "original_bytes": None, "issues": [], "decisions": {}, "history": [], "undo_stack": [], "source_name": None, "sheet_name": None, "analysis_done": False, "last_report": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def go(page: str) -> None:
    st.session_state.page = page


def metric(label: str, value: str, note: str = "") -> None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="small-note">{note}</div></div>', unsafe_allow_html=True)


def active_df() -> pd.DataFrame | None:
    return st.session_state.cleaned if st.session_state.cleaned is not None else st.session_state.original


def make_report() -> dict[str, Any]:
    original, cleaned = st.session_state.original, active_df()
    if original is None or cleaned is None:
        return {}
    issues = st.session_state.issues
    history = st.session_state.history
    severity = {name: sum(i["severity"] == name for i in issues) for name in ["Critical", "High", "Medium", "Low", "Informational"]}
    resolved = sum(entry.get("status") == "Applied" for entry in history)
    skipped = sum(entry.get("status") == "Skipped" for entry in history)
    return {
        "Dataset overview": {"File": st.session_state.source_name or "Uploaded dataset", "Rows before": len(original), "Rows after": len(cleaned), "Columns before": original.shape[1], "Columns after": cleaned.shape[1]},
        "Quality scores": {"Initial completeness score": f"{quality_score(original)}/100", "Final completeness score": f"{quality_score(cleaned)}/100", "Calculation": "100 × non-missing cells / all cells; this measures completeness only, not correctness."},
        "Analysis": {"Issues detected": len(issues), **{f"{key} severity": value for key, value in severity.items()}, "Resolved operations": resolved, "Skipped operations": skipped, "Unreviewed": max(0, len(issues) - len(st.session_state.decisions))},
        "Changes": {"Cleaning operations": len(history), "Rows removed": max(0, len(original) - len(cleaned)), "Modified cells (logged estimate)": sum(int(e.get("modified_cells", 0)) for e in history)},
    }


def reset_current() -> None:
    st.session_state.original = None
    st.session_state.cleaned = None
    st.session_state.original_bytes = None
    st.session_state.issues = []
    st.session_state.decisions = {}
    st.session_state.history = []
    st.session_state.undo_stack = []
    st.session_state.source_name = None
    st.session_state.sheet_name = None
    st.session_state.analysis_done = False
    st.session_state.last_report = None


with st.sidebar:
    st.markdown("## 🧹 DataSaathi AI")
    st.caption("Your Data. Your Decisions. Cleaner Insights.")
    st.divider()
    for item in NAV:
        if st.button(("●  " if st.session_state.page == item else "   ") + item, key=f"nav_{item}", use_container_width=True):
            go(item)
    st.divider()
    if st.session_state.original is not None:
        st.caption(f"Current dataset · {st.session_state.source_name}")
        if st.button("Start new session", use_container_width=True):
            reset_current()
            go("Upload Dataset")
    st.markdown('<div class="small-note">Files are processed in this app session. No external AI API is used.</div>', unsafe_allow_html=True)

page = st.session_state.page

if page == "Dashboard":
    st.markdown('<div class="hero"><div class="hero-kicker">Your workspace</div><div class="hero-title">Your data deserves a careful clean.</div><div class="hero-copy">Find potential data quality issues, decide what should change, and export a cleaned dataset. You stay in control at every step.</div></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    if st.session_state.original is not None:
        d = active_df(); resolved = sum(e.get("status") == "Applied" for e in st.session_state.history)
        with c1: metric("Rows in current session", f"{len(d):,}", "Current working dataset")
        with c2: metric("Potential issues", f"{len(st.session_state.issues):,}", "Rule-based findings")
        with c3: metric("Applied decisions", f"{resolved:,}", "Explicitly approved operations")
        with c4: metric("Completeness score", f"{quality_score(d)}", "Out of 100 · completeness only")
        a, b = st.columns([1, 1])
        with a:
            st.subheader("Recent activity")
            if st.session_state.history:
                st.dataframe(pd.DataFrame(st.session_state.history).tail(6), use_container_width=True, hide_index=True)
            else: st.info("No cleaning decisions yet.")
        with b:
            st.subheader("Recent sessions")
            st.caption("Session history exists only while this browser session is active.")
            st.write(f"**{st.session_state.source_name}** · {len(d):,} rows · {len(st.session_state.history)} operations")
        if st.button("Continue cleaning", type="primary"): go("Cleaning Workspace"); st.rerun()
    else:
        st.info("No dataset in this session yet. Upload a file to begin; dashboard metrics will reflect real session data only.")
        if st.button("Upload dataset", type="primary"): go("Upload Dataset"); st.rerun()

elif page == "Upload Dataset":
    st.title("Upload dataset")
    st.write("Start with a CSV or Excel workbook. Your source data is kept unchanged throughout the cleaning process.")
    uploaded = st.file_uploader("Drop your file here or browse", type=["csv", "xlsx", "xls"], help="Maximum upload size: 50 MB. Files are held in memory during this session.")
    if uploaded:
        st.caption(f"**{uploaded.name}** · {uploaded.size / (1024*1024):.2f} MB")
        if uploaded.size > 50 * 1024 * 1024:
            st.error("This file exceeds the 50 MB upload limit.")
        else:
            selected_sheet = None
            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                try:
                    import io
                    book = pd.ExcelFile(io.BytesIO(uploaded.getvalue()))
                    selected_sheet = st.selectbox("Choose a worksheet", book.sheet_names)
                except Exception as exc:
                    st.error(f"Could not inspect this workbook: {exc}")
            if st.button("Load and preview dataset", type="primary", disabled=uploaded.size > 50 * 1024 * 1024):
                try:
                    frame = read_uploaded(uploaded, selected_sheet)
                    if frame.shape[1] == 0: raise ValueError("The file contains no columns.")
                    if frame.empty: st.warning("This sheet has column headers but no data rows.")
                    st.session_state.original = frame.copy(deep=True)
                    st.session_state.cleaned = None
                    st.session_state.original_bytes = uploaded.getvalue()
                    st.session_state.issues = []
                    st.session_state.decisions = {}
                    st.session_state.history = []
                    st.session_state.undo_stack = []
                    st.session_state.source_name = uploaded.name
                    st.session_state.sheet_name = selected_sheet
                    st.session_state.analysis_done = False
                    st.success("Dataset loaded. Review the preview before analysis.")
                except Exception as exc: st.error(f"Could not load this file: {exc}")
    if st.session_state.original is not None:
        frame = st.session_state.original
        st.subheader("Dataset preview")
        st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns")
        st.dataframe(frame.head(100), use_container_width=True, hide_index=True)
        st.info("No data has been changed. Analysis is read-only until you explicitly apply a decision.")
        if st.button("Analyse dataset", type="primary"):
            with st.spinner("Profiling columns and checking data quality…"):
                st.session_state.issues = profile_dataset(parsed_copy(frame))
                st.session_state.analysis_done = True
                st.session_state.cleaned = None
                st.session_state.decisions = {}
                st.session_state.history = []
            go("Data Analysis"); st.rerun()

elif page == "Data Analysis":
    st.title("Data analysis")
    original = st.session_state.original
    if original is None: st.warning("Upload a dataset first."); st.button("Go to upload", on_click=go, args=("Upload Dataset",))
    elif not st.session_state.analysis_done:
        st.info("Analysis has not run yet.")
        if st.button("Analyse dataset", type="primary"):
            st.session_state.issues = profile_dataset(parsed_copy(original)); st.session_state.analysis_done = True; st.rerun()
    else:
        issues = st.session_state.issues
        c1,c2,c3,c4 = st.columns(4)
        with c1: metric("Findings", str(len(issues)), "Potential issues; review needed")
        with c2: metric("Critical / High", str(sum(i["severity"] in ("Critical","High") for i in issues)), "Severity is a review aid")
        with c3: metric("Missing cells", f"{int(parsed_copy(original).isna().sum().sum()):,}", "Detection copy only")
        with c4: metric("Completeness", f"{quality_score(parsed_copy(original))}/100", "Not a correctness score")
        st.caption("Automated findings are hypotheses. No data has been changed. Statistical outliers and unusual values can be valid.")
        if not issues: st.success("No issues matched the current rule checks. This does not prove that the dataset is error-free.")
        for item in issues:
            with st.expander(f"{item['title']}  ·  {item['severity']}  ·  {item['count']:,} affected ({item['percent']:.1f}%)", expanded=False):
                st.write(item["explanation"])
                if item.get("uncertainty"): st.info(item["uncertainty"])
                if item.get("examples"): st.write("Affected examples"); st.dataframe(pd.DataFrame(item["examples"]), use_container_width=True, hide_index=True)
                if item["rows"]:
                    st.caption("Affected row positions (first 20): " + ", ".join(str(original.index.get_loc(i)+1) if i in original.index else str(i) for i in item["rows"][:20]))
        if st.button("Review findings in cleaning workspace", type="primary"): go("Cleaning Workspace"); st.rerun()

elif page == "Cleaning Workspace":
    st.title("Cleaning workspace")
    if st.session_state.original is None: st.warning("Upload and analyse a dataset first.")
    elif not st.session_state.analysis_done: st.warning("Run analysis before configuring cleaning actions.")
    else:
        issues = st.session_state.issues
        reviewed = len(st.session_state.decisions)
        approved = sum(v.get("action") not in ("Skip", "") for v in st.session_state.decisions.values())
        resolved = sum(e.get("status") == "Applied" for e in st.session_state.history)
        skipped = sum(v.get("action") == "Skip" for v in st.session_state.decisions.values())
        remaining = max(0, len(issues) - reviewed)
        cols = st.columns(6)
        for col, label, value in zip(cols, ["Detected","Reviewed","Approved","Resolved","Skipped","Remaining"],[len(issues),reviewed,approved,resolved,skipped,remaining]):
            with col: metric(label, str(value))
        st.progress(1 if not issues else min(reviewed / len(issues), 1.0), text="Review progress")
        st.caption("Choose an action for each finding. Changes are applied only after you click Apply approved decisions; the original remains available.")
        for item in issues:
            with st.expander(f"{item['title']} · {item['severity']} · {item['count']} rows", expanded=False):
                st.write(item["explanation"])
                if item.get("uncertainty"): st.info(item["uncertainty"])
                action = st.selectbox("Decision", ["Leave unchanged"] + item["actions"], key=f"action_{item['id']}")
                custom = st.text_input("Custom fill value", key=f"custom_{item['id']}") if action == "Enter custom value" else ""
                st.session_state.decisions[item["id"]] = {"action": "Skip" if action == "Leave unchanged" else action, "custom": custom}
                if item["rows"] and st.checkbox("Review affected rows", key=f"review_{item['id']}"):
                    safe_rows = [idx for idx in item["rows"] if idx in st.session_state.original.index]
                    st.dataframe(st.session_state.original.loc[safe_rows].head(100), use_container_width=True)
        if st.button("Apply approved decisions", type="primary", disabled=not any(v.get("action") not in ("Skip", "") for v in st.session_state.decisions.values())):
            working = st.session_state.original.copy(deep=True)
            st.session_state.undo_stack.append(working.copy(deep=True))
            log = []
            for item in issues:
                decision = st.session_state.decisions.get(item["id"], {"action":"Skip", "custom":""})
                action = decision.get("action", "Skip")
                if action == "Skip":
                    log.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":"Skip","affected_records":item["count"],"modified_cells":0,"status":"Skipped"})
                    continue
                try:
                    working, changed = apply_action(working, item, action, decision.get("custom", ""))
                    log.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":changed,"status":"Applied"})
                except Exception as exc:
                    log.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":0,"status":f"Failed: {exc}"})
            st.session_state.cleaned = working
            st.session_state.history.extend(log)
            st.success("Approved decisions processed. Review the before/after preview before export.")
            st.rerun()
        if st.session_state.undo_stack and st.button("Undo last applied batch"):
            st.session_state.cleaned = st.session_state.undo_stack.pop()
            st.session_state.history.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":"Batch operation","column":"—","action":"Undo last batch","affected_records":0,"modified_cells":0,"status":"Undone"})
            st.rerun()
        if st.button("Restart from original data"):
            st.session_state.cleaned = None; st.session_state.history = []; st.session_state.undo_stack = []; st.session_state.decisions = {}; st.rerun()

elif page == "Data Preview":
    st.title("Before and after")
    original, cleaned = st.session_state.original, active_df()
    if original is None or cleaned is None: st.info("Upload a dataset to view its preview.")
    else:
        changed_cells = sum(int(e.get("modified_cells",0)) for e in st.session_state.history if e.get("status") == "Applied")
        cols = st.columns(5)
        vals = [("Rows before",len(original)),("Rows after",len(cleaned)),("Columns before",original.shape[1]),("Columns after",cleaned.shape[1]),("Completeness",f"{quality_score(parsed_copy(original))} → {quality_score(parsed_copy(cleaned))}")]
        for col,(label,value) in zip(cols,vals):
            with col: metric(label, f"{value:,}" if isinstance(value,int) else value)
        st.caption(f"Logged modified cells: {changed_cells:,} · Rows removed: {max(0,len(original)-len(cleaned)):,}.")
        tab1,tab2,tab3 = st.tabs(["Original data","Cleaned data","Comparison"])
        with tab1: st.dataframe(original.head(500),use_container_width=True,hide_index=True)
        with tab2: st.dataframe(cleaned.head(500),use_container_width=True,hide_index=True)
        with tab3:
            comparison = pd.DataFrame({"Original missing":parsed_copy(original).isna().sum(),"Cleaned missing":parsed_copy(cleaned).isna().sum().reindex(original.columns,fill_value=0),"Original unique":original.nunique(dropna=True),"Cleaned unique":cleaned.nunique(dropna=True)})
            st.dataframe(comparison,use_container_width=True)
            st.caption("Row-level diffs can be complicated by removed rows, type conversions, and multiple sequential decisions; inspect the original and cleaned tabs for specific values.")

elif page == "Cleaning History":
    st.title("Cleaning history")
    st.caption("Audit log is kept for this in-session workspace only and disappears when the session is cleared.")
    if not st.session_state.history: st.info("No cleaning operations have been recorded.")
    else: st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
    if st.session_state.undo_stack and st.button("Undo latest batch", type="secondary"):
        st.session_state.cleaned = st.session_state.undo_stack.pop()
        st.session_state.history.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":"Batch operation","column":"—","action":"Undo last batch","affected_records":0,"modified_cells":0,"status":"Undone"})
        st.rerun()

elif page == "Export Data":
    st.title("Export data")
    frame = active_df()
    if frame is None: st.info("Upload and clean a dataset before exporting.")
    else:
        report = make_report()
        st.subheader("Export cleaned dataset")
        fmt = st.radio("Choose format",["CSV","Excel (.xlsx)","PDF"],horizontal=True)
        try:
            stem = (st.session_state.source_name or "dataset").rsplit(".",1)[0]
            if fmt == "CSV": payload,name,mime=export_csv(st.session_state.original_bytes,st.session_state.original,frame,st.session_state.source_name),f"{stem}_cleaned.csv","text/csv"
            elif fmt.startswith("Excel"): payload,name,mime=excel_bytes(frame),f"{stem}_cleaned.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            else: payload,name,mime=pdf_bytes(frame,report),f"{stem}_cleaned.pdf","application/pdf"
            st.download_button(f"Download {fmt}",payload,name,mime,type="primary")
            if fmt == "PDF": st.caption("PDF includes the report and up to 5,000 data rows; datasets with more than 12 columns omit the table for readability. CSV/Excel preserve full dataset values.")
            st.subheader("Before / after summary")
            common_rows = st.session_state.original.index.intersection(frame.index)
            common_cols = st.session_state.original.columns.intersection(frame.columns)
            cells_changed = 0
            for row in common_rows:
                for col in common_cols:
                    left, right = st.session_state.original.at[row,col], frame.at[row,col]
                    if pd.isna(left) != pd.isna(right) or (pd.notna(left) and str(left) != str(right)):
                        cells_changed += 1
            removed_rows = max(0, len(st.session_state.original) - len(frame))
            summary = pd.DataFrame([{"Metric":"Rows before","Value":len(st.session_state.original)}, {"Metric":"Rows after","Value":len(frame)}, {"Metric":"Columns before","Value":st.session_state.original.shape[1]}, {"Metric":"Columns after","Value":frame.shape[1]}, {"Metric":"Cells changed (retained rows)","Value":cells_changed}, {"Metric":"Rows removed","Value":removed_rows}])
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.caption("Changes by approved decision")
            if st.session_state.history:
                st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
            else:
                st.info("No decisions have been applied. For CSV uploads, the exported download is the original byte-for-byte file.")
            st.subheader("Cleaning report")
            st.json(report,expanded=True)
            st.download_button("Download report (CSV)",report_csv_bytes(report),f"{stem}_quality_report.csv","text/csv")
        except Exception as exc: st.error(f"Export failed: {exc}")

elif page == "About DataSaathi":
    st.title("About DataSaathi AI")
    st.markdown('<div class="hero"><div class="hero-kicker">Your Data. Your Decisions. Cleaner Insights.</div><div class="hero-title">A transparent assistant for data quality.</div><div class="hero-copy">DataSaathi uses explainable, rule-based checks to highlight potential issues. It does not connect to a generative AI model today. You review every finding and approve every change.</div></div>',unsafe_allow_html=True)
    st.subheader("Privacy and data handling")
    st.write("Uploaded files are processed by the Python app in memory during the active Streamlit session. The app does not intentionally write source files to disk or send them to an external AI API. A public deployment still depends on its host's session, logging, backup, and infrastructure policies. Do not upload sensitive or regulated data to an untrusted deployment.")
    st.subheader("How the score works")
    st.write("Completeness score = 100 × non-missing cells ÷ all cells, rounded to the nearest whole number. It is not a measure of validity, accuracy, uniqueness, or business correctness. A high score does not mean data is perfect.")
    st.subheader("Current analysis scope")
    st.write("Checks include missing/empty values, empty rows and columns, full duplicate rows, repeated ID-like values, text whitespace and capitalization, likely numeric/date text, currency symbols, simple email/phone format checks, constant/all-zero values, and IQR outliers. Rules are heuristics and require human review.")
