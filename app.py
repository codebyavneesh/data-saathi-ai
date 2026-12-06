from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from datasathi.core import apply_action, profile_dataset, quality_score
from datasathi.io import csv_bytes, export_csv, excel_bytes, parsed_copy, pdf_bytes, read_uploaded, report_csv_bytes

st.set_page_config(page_title="DataSaathi AI",page_icon="🧹",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {--ink:#172b4d;--muted:#667085;--line:#e6eaf0;--accent:#286a5d} html,body,[class*="css"]{font-family:'DM Sans',sans-serif}.stApp{background:#f5f7fa}[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e6eaf0}h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#172b4d;letter-spacing:-.03em}.hero{background:#fff;border:1px solid var(--line);border-radius:18px;padding:28px 30px;margin:4px 0 20px}.hero-kicker{color:#286a5d;font-weight:700;font-size:12px;letter-spacing:.12em;text-transform:uppercase}.hero-title{font-family:Manrope,sans-serif;font-size:32px;line-height:1.2;font-weight:800;color:#172b4d;margin:7px 0}.hero-copy{color:#667085;font-size:15px;max-width:760px}.metric-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:17px 18px;min-height:110px}.metric-label{color:#667085;font-size:13px}.metric-value{color:#172b4d;font-size:28px;font-weight:800;font-family:Manrope,sans-serif;margin-top:5px}.small-note{color:#667085;font-size:12px}div[data-testid="stFileUploader"]{background:white;border:1px dashed #b6c4d2;border-radius:14px;padding:12px}.stButton>button[kind="primary"]{background:#286a5d;border-color:#286a5d}@media(prefers-color-scheme:dark){.stApp{background:#0d1420}.hero,.metric-card{background:#141f2d;border-color:#263447}h1,h2,h3,.hero-title,.metric-value{color:#eef4fb!important}.hero-copy,.metric-label,.small-note{color:#a7b3c2}}
</style>""",unsafe_allow_html=True)

NAV=["Dashboard","Upload Dataset","Data Analysis","Cleaning Workspace","Data Preview","Cleaning History","Export Data","About DataSaathi"]
DEFAULTS={"page":"Dashboard","original":None,"cleaned":None,"original_bytes":None,"issues":[],"decisions":{},"history":[],"undo_stack":[],"source_name":None,"sheet_name":None,"analysis_done":False,"last_report":None,"profile_config":{"max_age":100,"min_quantity":1,"max_price":1000000,"cross_column_checks":False}}
for key,value in DEFAULTS.items():
    if key not in st.session_state: st.session_state[key]=value


def go(page:str)->None: st.session_state.page=page
def metric(label:str,value:str,note:str="")->None: st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="small-note">{note}</div></div>',unsafe_allow_html=True)
def active_df()->pd.DataFrame|None: return st.session_state.cleaned if st.session_state.cleaned is not None else st.session_state.original


def make_report()->dict[str,Any]:
    original,cleaned=st.session_state.original,active_df()
    if original is None or cleaned is None:return {}
    history=st.session_state.history; severity={name:sum(i["severity"]==name for i in st.session_state.issues) for name in ["Critical","High","Medium","Low","Informational"]}
    return {"Dataset overview":{"File":st.session_state.source_name or "Uploaded dataset","Rows before":len(original),"Rows after":len(cleaned),"Columns before":original.shape[1],"Columns after":cleaned.shape[1]},"Quality scores":{"Initial completeness":f"{quality_score(original)}/100","Final completeness":f"{quality_score(cleaned)}/100","Calculation":"100 × non-missing cells / all cells; completeness only, not correctness."},"Findings":{"Detected":len(st.session_state.issues),**{f"{k} severity":v for k,v in severity.items()}},"Decisions":{"Applied":sum(e.get("status")=="Applied" for e in history),"Skipped":sum(e.get("status")=="Skipped" for e in history),"Remaining":max(0,len(st.session_state.issues)-len(st.session_state.decisions))},"Changes":{"Operations":len(history),"Rows removed":max(0,len(original)-len(cleaned)),"Cell changes":sum(int(e.get("modified_cells",0)) for e in history)}}


def reset_current()->None:
    for key,value in DEFAULTS.items(): st.session_state[key]=value
    st.session_state.page="Upload Dataset"


with st.sidebar:
    st.markdown("## 🧹 DataSaathi AI");st.caption("Your Data. Your Decisions. Cleaner Insights.");st.divider()
    for item in NAV:
        if st.button(("●  " if st.session_state.page==item else "   ")+item,key=f"nav_{item}",use_container_width=True):go(item)
    st.divider()
    if st.session_state.original is not None:
        st.caption(f"Current dataset · {st.session_state.source_name}")
        if st.button("Start new session",use_container_width=True):reset_current();st.rerun()
    st.markdown('<div class="small-note">In-memory session processing. No external AI API.</div>',unsafe_allow_html=True)
page=st.session_state.page

if page=="Dashboard":
    st.markdown('<div class="hero"><div class="hero-kicker">Your workspace</div><div class="hero-title">Your data deserves a careful clean.</div><div class="hero-copy">Find potential data quality issues, decide what should change, and export a cleaned dataset. You stay in control at every step.</div></div>',unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    if st.session_state.original is not None:
        d=active_df();resolved=sum(e.get("status")=="Applied" for e in st.session_state.history)
        with c1:metric("Rows in current session",f"{len(d):,}")
        with c2:metric("Potential issues",f"{len(st.session_state.issues):,}")
        with c3:metric("Applied decisions",f"{resolved:,}")
        with c4:metric("Completeness score",str(quality_score(d)),"Out of 100 · completeness only")
        a,b=st.columns(2)
        with a:st.subheader("Recent activity");st.dataframe(pd.DataFrame(st.session_state.history).tail(6),use_container_width=True,hide_index=True) if st.session_state.history else st.info("No cleaning decisions yet.")
        with b:st.subheader("Current session");st.write(f"**{st.session_state.source_name}** · {len(d):,} rows · {len(st.session_state.history)} operations")
        if st.button("Continue cleaning",type="primary"):go("Cleaning Workspace");st.rerun()
    else:
        st.info("No dataset in this session. Upload a file to begin.")
        if st.button("Upload dataset",type="primary"):go("Upload Dataset");st.rerun()

elif page=="Upload Dataset":
    st.title("Upload dataset");st.write("CSV and Excel data are loaded as raw text to avoid implicit type or missing-token changes. Limit: 50 MB.")
    uploaded=st.file_uploader("Drop your file here or browse",type=["csv","xlsx","xls"],help="Files remain in session memory.")
    if uploaded:
        st.caption(f"**{uploaded.name}** · {uploaded.size/(1024*1024):.2f} MB")
        if uploaded.size>50*1024*1024:st.error("This file exceeds the 50 MB limit.")
        else:
            selected_sheet=None
            if uploaded.name.lower().endswith((".xlsx",".xls")):
                try:book=pd.ExcelFile(uploaded);selected_sheet=st.selectbox("Choose a worksheet",book.sheet_names)
                except Exception as exc:st.error(f"Could not inspect workbook: {exc}")
            if st.button("Load and preview dataset",type="primary"):
                try:
                    frame=read_uploaded(uploaded,selected_sheet)
                    if not len(frame.columns):raise ValueError("The file contains no columns.")
                    st.session_state.original=frame.copy(deep=True);st.session_state.cleaned=None;st.session_state.original_bytes=uploaded.getvalue();st.session_state.issues=[];st.session_state.decisions={};st.session_state.history=[];st.session_state.undo_stack=[];st.session_state.source_name=uploaded.name;st.session_state.sheet_name=selected_sheet;st.session_state.analysis_done=False
                    st.success("Dataset loaded.")
                except Exception as exc:st.error(f"Could not load file: {exc}")
    if st.session_state.original is not None:
        frame=st.session_state.original;st.subheader("Dataset preview");st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns");st.dataframe(frame.head(100),use_container_width=True,hide_index=True)
        st.info("No data has been changed. Analysis is read-only until you explicitly apply a decision.")
        if st.button("Analyse dataset",type="primary"):
            st.session_state.issues=profile_dataset(frame,st.session_state.profile_config);st.session_state.analysis_done=True;st.session_state.cleaned=None;st.session_state.decisions={};st.session_state.history=[];go("Data Analysis");st.rerun()

elif page=="Data Analysis":
    st.title("Data analysis");original=st.session_state.original
    if original is None:st.warning("Upload a dataset first.")
    elif not st.session_state.analysis_done:
        st.info("Analysis has not run yet.")
        if st.button("Analyse dataset",type="primary"):st.session_state.issues=profile_dataset(original,st.session_state.profile_config);st.session_state.analysis_done=True;st.rerun()
    else:
        with st.expander("Validation thresholds and optional checks"):
            conf=st.session_state.profile_config
            x,y,z=st.columns(3)
            conf["max_age"]=x.number_input("Maximum age",min_value=1.0,max_value=150.0,value=float(conf["max_age"]),step=1.0)
            conf["min_quantity"]=y.number_input("Minimum valid quantity",min_value=-1000000.0,max_value=1000000.0,value=float(conf["min_quantity"]),step=1.0)
            conf["max_price"]=z.number_input("Maximum absolute price/amount",min_value=0.0,max_value=1e12,value=float(conf["max_price"]),step=1000.0)
            conf["cross_column_checks"]=st.checkbox("Enable order/delivery date and quantity × unit price checks",value=bool(conf["cross_column_checks"]))
            if st.button("Re-run analysis with these settings"):
                st.session_state.profile_config=conf;st.session_state.issues=profile_dataset(original,conf);st.session_state.decisions={};st.rerun()
        issues=st.session_state.issues;c1,c2,c3,c4=st.columns(4)
        with c1:metric("Findings",str(len(issues)),"Potential issues")
        with c2:metric("Critical / High",str(sum(i["severity"] in ("Critical","High") for i in issues)))
        with c3:metric("Missing candidates",str(sum(i["kind"] in ("missing","missing_token") for i in issues)))
        with c4:metric("Completeness",f"{quality_score(original)}/100","Not correctness")
        if st.session_state.cleaned is None:st.info("No data has been changed. Findings are read-only until a cleaning decision is applied.")
        else:st.warning("Approved changes have been applied to the working copy; the original upload remains unchanged.")
        st.caption("Findings are rule-based hypotheses, not a guarantee of correctness. Outliers, duplicate IDs, and unusual values may be valid.")
        for item in issues:
            with st.expander(f"{item['title']} · {item['severity']} · {item['count']} rows ({item['percent']:.1f}%)"):
                st.write(item["explanation"])
                if item.get("uncertainty"):st.info(item["uncertainty"])
                if item.get("metadata",{}).get("format_counts"):st.write("Format counts:",item["metadata"]["format_counts"])
                if item.get("examples"):st.write("Problematic values / examples");st.dataframe(pd.DataFrame(item["examples"]),use_container_width=True,hide_index=True)
        if st.button("Open cleaning workspace",type="primary"):go("Cleaning Workspace");st.rerun()

elif page=="Cleaning Workspace":
    st.title("Cleaning workspace")
    if st.session_state.original is None:st.warning("Upload and analyse a dataset first.")
    elif not st.session_state.analysis_done:st.warning("Run analysis before configuring actions.")
    else:
        issues=st.session_state.issues;decisions=st.session_state.decisions
        reviewed=len(decisions);approved=sum(v.get("action") not in ("Skip","") for v in decisions.values());resolved=sum(e.get("status")=="Applied" for e in st.session_state.history);skipped=sum(v.get("action")=="Skip" for v in decisions.values());remaining=max(0,len(issues)-reviewed)
        for col,label,value in zip(st.columns(6),["Detected","Reviewed","Approved","Resolved","Skipped","Remaining"],[len(issues),reviewed,approved,resolved,skipped,remaining]):
            with col:metric(label,str(value))
        st.progress(1 if not issues else min(reviewed/len(issues),1.0),text="Review progress")
        if st.session_state.cleaned is None:st.info("No data has been changed. Select actions, then explicitly apply them.")
        else:st.warning("Working copy contains approved changes. Original data is preserved.")
        for item in issues:
            with st.expander(f"{item['title']} · {item['severity']} · {item['count']} affected"):
                st.write(item["explanation"])
                if item.get("uncertainty"):st.info(item["uncertainty"])
                if item.get("examples"):st.dataframe(pd.DataFrame(item["examples"]),use_container_width=True,hide_index=True)
                action=st.selectbox("Decision",["Leave unchanged"]+item["actions"],key=f"action_{item['id']}")
                custom=st.text_input("Custom fill value",key=f"custom_{item['id']}") if action=="Enter custom value" else ""
                decisions[item["id"]]={"action":"Skip" if action=="Leave unchanged" else action,"custom":custom}
                if item["rows"] and st.checkbox("Review affected rows",key=f"rows_{item['id']}"):
                    valid=[idx for idx in item["rows"] if idx in st.session_state.original.index];st.dataframe(st.session_state.original.loc[valid].head(100),use_container_width=True)
        if st.button("Apply approved decisions",type="primary",disabled=not any(v.get("action") not in ("Skip","") for v in decisions.values())):
            working=(st.session_state.cleaned if st.session_state.cleaned is not None else st.session_state.original).copy(deep=True)
            st.session_state.undo_stack.append(working.copy(deep=True));log=[]
            for item in issues:
                decision=decisions.get(item["id"],{"action":"Skip","custom":""});action=decision.get("action","Skip")
                if action=="Skip":continue
                try:
                    working,changed=apply_action(working,item,action,decision.get("custom",""))
                    log.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":changed,"status":"Applied"})
                except Exception as exc:log.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":0,"status":f"Failed: {exc}"})
            st.session_state.cleaned=working;st.session_state.history.extend(log);st.rerun()
        if st.session_state.undo_stack and st.button("Undo last batch"):
            st.session_state.cleaned=st.session_state.undo_stack.pop();st.session_state.history.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":"Batch","column":"—","action":"Undo","affected_records":0,"modified_cells":0,"status":"Undone"});st.rerun()
        if st.button("Restart from original"):
            st.session_state.cleaned=None;st.session_state.history=[];st.session_state.undo_stack=[];st.session_state.decisions={};st.rerun()

elif page=="Data Preview":
    st.title("Before and after");original=st.session_state.original;cleaned=active_df()
    if original is None:st.info("Upload a dataset first.")
    else:
        if cleaned is None:cleaned=original
        vals=[("Rows before",len(original)),("Rows after",len(cleaned)),("Columns before",original.shape[1]),("Columns after",cleaned.shape[1]),("Completeness",f"{quality_score(original)} → {quality_score(cleaned)}")]
        for col,(label,value) in zip(st.columns(5),vals):
            with col:metric(label,f"{value:,}" if isinstance(value,int) else value)
        ch=sum(int(e.get("modified_cells",0)) for e in st.session_state.history if e.get("status")=="Applied")
        st.caption(f"Logged modified cells: {ch:,} · Removed rows: {max(0,len(original)-len(cleaned)):,}")
        tabs=st.tabs(["Original","Working copy","Comparison"])
        with tabs[0]:st.dataframe(original.head(500),use_container_width=True,hide_index=True)
        with tabs[1]:st.dataframe(cleaned.head(500),use_container_width=True,hide_index=True)
        with tabs[2]:
            st.dataframe(pd.DataFrame({"Original missing":parsed_copy(original).isna().sum(),"Working missing":parsed_copy(cleaned).isna().sum().reindex(original.columns,fill_value=0),"Original unique":original.nunique(),"Working unique":cleaned.nunique()}),use_container_width=True)
            st.caption("Exact row and cell changes are reflected in the decision log; use original and working-copy tabs to inspect values.")

elif page=="Cleaning History":
    st.title("Cleaning history");st.caption("This audit log is in-session only.")
    if st.session_state.history:st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
    else:st.info("No cleaning operations applied.")
    if st.session_state.undo_stack and st.button("Undo latest batch"):
        st.session_state.cleaned=st.session_state.undo_stack.pop();st.session_state.history.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":"Batch","column":"—","action":"Undo","affected_records":0,"modified_cells":0,"status":"Undone"});st.rerun()

elif page=="Export Data":
    st.title("Export data");frame=active_df()
    if frame is None:st.info("Upload a dataset first.")
    else:
        if st.session_state.cleaned is None:st.info("No data has been changed. Export will be identical to the uploaded CSV bytes where applicable.")
        report=make_report();fmt=st.radio("Format",["CSV","Excel (.xlsx)","PDF"],horizontal=True);stem=(st.session_state.source_name or "dataset").rsplit(".",1)[0]
        try:
            if fmt=="CSV":payload,name,mime=export_csv(st.session_state.original_bytes,st.session_state.original,frame,st.session_state.source_name),f"{stem}_cleaned.csv","text/csv"
            elif fmt.startswith("Excel"):payload,name,mime=excel_bytes(frame),f"{stem}_cleaned.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            else:payload,name,mime=pdf_bytes(frame,report),f"{stem}_cleaned.pdf","application/pdf"
            st.download_button(f"Download {fmt}",payload,name,mime,type="primary")
            if fmt=="PDF":st.caption("PDF includes up to 5,000 rows and at most 12 columns; CSV/Excel preserve the complete table.")
            original=st.session_state.original;common_rows=original.index.intersection(frame.index);common_cols=original.columns.intersection(frame.columns)
            changed=sum(str(original.at[r,c])!=str(frame.at[r,c]) for r in common_rows for c in common_cols)
            st.subheader("Before / after summary");st.dataframe(pd.DataFrame([{"Metric":"Rows before","Value":len(original)},{"Metric":"Rows after","Value":len(frame)},{"Metric":"Columns before","Value":original.shape[1]},{"Metric":"Columns after","Value":frame.shape[1]},{"Metric":"Changed cells (retained rows)","Value":changed},{"Metric":"Rows removed","Value":max(0,len(original)-len(frame))}]),use_container_width=True,hide_index=True)
            st.subheader("Per-decision changes")
            if st.session_state.history:st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
            else:st.info("No decision has been applied.")
            st.subheader("Data quality report");st.json(report,expanded=True);st.download_button("Download report (CSV)",report_csv_bytes(report),f"{stem}_quality_report.csv","text/csv")
        except Exception as exc:st.error(f"Export failed: {exc}")

elif page=="About DataSaathi":
    st.title("About DataSaathi AI");st.markdown('<div class="hero"><div class="hero-kicker">Your Data. Your Decisions. Cleaner Insights.</div><div class="hero-title">Transparent, user-approved data cleaning.</div><div class="hero-copy">Rule-based findings; no generative AI model or external AI API. Review and approve each transformation.</div></div>',unsafe_allow_html=True)
    st.subheader("Privacy");st.write("Files are processed in the active app session and are not intentionally saved by the app or sent to external AI services. Public hosting infrastructure has its own logging and retention policies; do not upload sensitive data to an untrusted deployment.")
    st.subheader("Completeness score");st.write("100 × non-missing cells / all cells, rounded. It measures completeness only, not correctness, validity or business fitness.")
    st.subheader("Detection scope");st.write("Missing-token candidates, blank rows/cells, exact duplicate records, duplicate/conflicting IDs, date formats and impossible dates, numeric/currency patterns, configured range checks, text/case/fuzzy category checks, mojibake, validation formats, constant columns, outliers, and optional order logic. These heuristics require human review.")
