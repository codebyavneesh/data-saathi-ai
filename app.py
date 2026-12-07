from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from datasathi.checks import negative_amount_findings
from datasathi.core import apply_action, profile_dataset, quality_score
from datasathi.io import export_csv, excel_bytes, parsed_copy, pdf_bytes, read_uploaded, report_csv_bytes

st.set_page_config(page_title="DataSaathi AI", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { color-scheme:dark; --bg:#08090d; --panel:#11131a; --panel2:#171923; --line:#292b38; --ink:#f7f5ff; --muted:#a3a2b3; --purple:#a66bff; --cyan:#7be7e3; --pink:#ff70db; }
html,body,[class*="css"]{font-family:'DM Sans',sans-serif} .stApp{background:var(--bg);color:var(--ink)}
[data-testid="stHeader"]{background:rgba(8,9,13,.9)} [data-testid="stSidebar"]{background:#0d0e14;border-right:1px solid #242530}
[data-testid="stSidebar"] *{color:#efedfa!important} [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#aaa9bc!important}
[data-testid="stSidebar"] button{border:1px solid transparent!important;border-radius:11px!important;text-align:left!important;transition:.18s ease}
[data-testid="stSidebar"] button:hover{background:#1b1b28!important;border-color:#393047!important}
.block-container{max-width:1450px;padding-top:1.7rem;padding-bottom:3rem} h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#f7f5ff!important;letter-spacing:-.035em}
h1{font-size:clamp(1.8rem,3vw,2.6rem)!important;font-weight:800!important} h2{font-size:clamp(1.35rem,2vw,1.8rem)!important;font-weight:750!important}
p,li,label{color:#deddeb} [data-testid="stCaptionContainer"]{color:#a3a2b3}
.hero{position:relative;overflow:hidden;background:#0d0d13;border:1px solid #30283e;border-radius:24px;padding:clamp(26px,5vw,58px);margin:4px 0 25px;box-shadow:0 20px 70px rgba(0,0,0,.24)}
.hero:before{content:"";position:absolute;inset:-1px;background:radial-gradient(ellipse at 74% 27%,rgba(166,107,255,.32),transparent 25%),radial-gradient(ellipse at 88% 55%,rgba(123,231,227,.2),transparent 23%),radial-gradient(ellipse at 63% 90%,rgba(255,112,219,.13),transparent 28%);pointer-events:none}
.hero-kicker,.hero-title,.hero-copy{position:relative;z-index:1}.hero-kicker{color:var(--cyan);font-size:11px;letter-spacing:.18em;font-weight:700;text-transform:uppercase}.hero-title{font-family:'Manrope',sans-serif;font-size:clamp(32px,6vw,65px);font-weight:800;line-height:1.02;letter-spacing:-.065em;max-width:790px;color:white;margin:15px 0}.hero-title span{background:linear-gradient(90deg,#c59bff,#ff84df 55%,#8df1e6);-webkit-background-clip:text;background-clip:text;color:transparent}.hero-copy{font-size:clamp(14px,1.5vw,17px);line-height:1.7;color:#c0bfce;max-width:650px}
.metric-card{background:linear-gradient(145deg,#14151d,#101117);border:1px solid #292a36;border-radius:16px;padding:19px;min-height:112px;box-shadow:0 8px 26px rgba(0,0,0,.16);transition:transform .18s,border-color .18s}.metric-card:hover{transform:translateY(-2px);border-color:#7650a5}.metric-label{color:#aaa9bc;font-size:12px;font-weight:600}.metric-value{font-family:'Manrope',sans-serif;color:#f8f6ff;font-size:clamp(24px,2.6vw,34px);font-weight:800;margin-top:8px;overflow-wrap:anywhere}.small-note{color:#89889a;font-size:11px;margin-top:4px}
[data-testid="stExpander"],[data-testid="stForm"],div[data-testid="stFileUploader"]{background:#11131a;border:1px solid #292b38;border-radius:14px;overflow:hidden} div[data-testid="stFileUploader"]{border-style:dashed;padding:12px}
[data-testid="stDataFrame"]{border:1px solid #292b38;border-radius:12px;overflow:hidden} [data-testid="stAlert"]{border-radius:12px;background:#151620}
.stButton>button[kind="primary"],.stDownloadButton>button{background:linear-gradient(100deg,#8b50ed,#bd55db)!important;border:0!important;color:#fff!important;font-weight:700!important;border-radius:10px!important;min-height:42px;box-shadow:0 5px 18px rgba(155,84,232,.2);transition:.17s ease}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button:hover{filter:brightness(1.12);transform:translateY(-1px)} .stButton>button:not([kind="primary"]){border-radius:10px!important;border-color:#383744!important;background:#15151d!important;color:#eee!important}
[data-testid="stTabs"] button{font-weight:700;color:#b9b7c8} [data-testid="stTabs"] button[aria-selected="true"]{color:#c59bff!important} hr{border-color:#292b38}
.issue-summary{background:#12131b;border:1px solid #292b38;border-radius:13px;padding:14px 16px;margin:8px 0}.issue-summary strong{color:#fff}.issue-chip{display:inline-block;border:1px solid #604289;background:#241a32;border-radius:999px;padding:3px 9px;color:#d4b8ff;font-size:11px;font-weight:700}
@media(max-width:760px){.block-container{padding:.9rem .8rem 2rem}.hero{border-radius:17px;padding:24px 19px}.metric-card{min-height:91px;padding:13px}.metric-value{font-size:23px}[data-testid="stHorizontalBlock"]{gap:.55rem}.stButton>button,.stDownloadButton>button{width:100%}[data-testid="stDataFrame"]{max-width:100%;overflow-x:auto}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important;animation:none!important;scroll-behavior:auto!important}}
</style>
""", unsafe_allow_html=True)

NAV=["Dashboard","Upload Dataset","Data Analysis","Cleaning Workspace","Data Preview","Cleaning History","Export Data","About DataSaathi"]
DEFAULTS={"page":"Dashboard","original":None,"cleaned":None,"original_bytes":None,"issues":[],"decisions":{},"history":[],"undo_stack":[],"source_name":None,"sheet_name":None,"analysis_done":False,"profile_config":{"max_age":100,"min_quantity":1,"max_price":1000000,"cross_column_checks":False}}
for key,value in DEFAULTS.items():
    if key not in st.session_state: st.session_state[key]=value


def go(page:str)->None: st.session_state.page=page

def metric(label:str,value:str,note:str="")->None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="small-note">{note}</div></div>',unsafe_allow_html=True)

def active_df()->pd.DataFrame|None:
    return st.session_state.cleaned if st.session_state.cleaned is not None else st.session_state.original

def analyze(frame:pd.DataFrame)->list[dict[str,Any]]:
    findings=profile_dataset(frame,st.session_state.profile_config)
    findings.extend(negative_amount_findings(frame))
    return findings

def make_report()->dict[str,Any]:
    original,cleaned=st.session_state.original,active_df()
    if original is None or cleaned is None:return {}
    history=st.session_state.history
    severity={name:sum(i["severity"]==name for i in st.session_state.issues) for name in ["Critical","High","Medium","Low","Informational"]}
    return {"Dataset overview":{"File":st.session_state.source_name or "Uploaded dataset","Rows before":len(original),"Rows after":len(cleaned),"Columns before":original.shape[1],"Columns after":cleaned.shape[1]},"Completeness score":{"Initial":f"{quality_score(original)}/100","Current":f"{quality_score(cleaned)}/100","Meaning":"Missing-cell completeness only; not correctness."},"Findings":{"Detected":len(st.session_state.issues),**{f"{k} severity":v for k,v in severity.items()}},"Decisions":{"Applied":sum(e.get("status")=="Applied" for e in history),"Remaining":max(0,len(st.session_state.issues)-len(st.session_state.decisions))},"Changes":{"Operations":len(history),"Rows removed":max(0,len(original)-len(cleaned)),"Logged cell changes":sum(int(e.get("modified_cells",0)) for e in history)}}

def reset_current()->None:
    for key,value in DEFAULTS.items():st.session_state[key]=value
    st.session_state.page="Upload Dataset"

with st.sidebar:
    st.markdown("## ✦ DataSaathi")
    st.caption("YOUR DATA · YOUR DECISIONS")
    st.divider()
    for item in NAV:
        if st.button(("✦  " if st.session_state.page==item else "   ")+item,key=f"nav_{item}",use_container_width=True):go(item)
    st.divider()
    if st.session_state.original is not None:
        st.caption(f"Workspace · {st.session_state.source_name}")
        if st.button("＋  New dataset",use_container_width=True):reset_current();st.rerun()
    st.caption("In-session processing · No external AI API")

page=st.session_state.page
if page=="Dashboard":
    st.markdown('<div class="hero"><div class="hero-kicker">Data quality workspace</div><div class="hero-title">Make messy data<br><span>make sense.</span></div><div class="hero-copy">Find problems by column. Review real examples. Choose exactly what changes—and keep the original safe.</div></div>',unsafe_allow_html=True)
    if st.session_state.original is None:
        st.info("Your workspace is ready. Upload a dataset to see its real quality findings—no sample or fabricated metrics.")
        if st.button("Upload a dataset",type="primary"):go("Upload Dataset");st.rerun()
    else:
        data=active_df();columns=st.columns(4)
        with columns[0]:metric("Rows",f"{len(data):,}")
        with columns[1]:metric("Issues found",f"{len(st.session_state.issues):,}")
        with columns[2]:metric("Decisions applied",str(sum(x.get("status")=="Applied" for x in st.session_state.history)))
        with columns[3]:metric("Completeness",f"{quality_score(data)}%","Not a correctness score")
        st.subheader("Current dataset")
        st.write(f"**{st.session_state.source_name}** · {len(data):,} rows · {len(data.columns):,} columns")
        if st.session_state.issues:
            st.dataframe(pd.DataFrame([{"Problem":x["title"],"Column":x.get("column") or "—","Affected rows":x["count"],"Severity":x["severity"]} for x in st.session_state.issues]),use_container_width=True,hide_index=True)
        if st.button("Review detected issues",type="primary"):go("Data Analysis");st.rerun()

elif page=="Upload Dataset":
    st.title("Upload your data")
    st.write("Drop a CSV or Excel file below. Your data stays raw until you explicitly approve a cleaning action.")
    uploaded=st.file_uploader("Choose a dataset",type=["csv","xlsx","xls"],help="Files up to 50 MB. Processed in session memory.")
    if uploaded:
        st.caption(f"**{uploaded.name}** · {uploaded.size/(1024*1024):.2f} MB")
        if uploaded.size>50*1024*1024:st.error("File exceeds the 50 MB upload limit.")
        else:
            sheet=None
            if uploaded.name.lower().endswith((".xlsx",".xls")):
                try:
                    book=pd.ExcelFile(uploaded);sheet=st.selectbox("Worksheet",book.sheet_names)
                except Exception as exc:st.error(f"Workbook could not be opened: {exc}")
            if st.button("Load and preview",type="primary"):
                try:
                    frame=read_uploaded(uploaded,sheet)
                    if not len(frame.columns):raise ValueError("No columns found in this file.")
                    st.session_state.original=frame.copy(deep=True);st.session_state.cleaned=None;st.session_state.original_bytes=uploaded.getvalue();st.session_state.issues=[];st.session_state.decisions={};st.session_state.history=[];st.session_state.undo_stack=[];st.session_state.source_name=uploaded.name;st.session_state.sheet_name=sheet;st.session_state.analysis_done=False
                    st.success("File loaded. Source values have not been modified.")
                except Exception as exc:st.error(f"Upload failed: {exc}")
    if st.session_state.original is not None:
        frame=st.session_state.original
        st.subheader("Source preview");st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns")
        st.dataframe(frame.head(100),use_container_width=True,hide_index=True)
        if st.button("Analyse dataset",type="primary"):
            st.session_state.issues=analyze(frame);st.session_state.analysis_done=True;st.session_state.cleaned=None;st.session_state.decisions={};st.session_state.history=[];go("Data Analysis");st.rerun()

elif page=="Data Analysis":
    st.title("Dataset findings")
    original=st.session_state.original
    if original is None:st.info("Upload a dataset to begin.")
    elif not st.session_state.analysis_done:
        st.info("Analysis has not run yet.")
        if st.button("Analyse now",type="primary"):st.session_state.issues=analyze(original);st.session_state.analysis_done=True;st.rerun()
    else:
        issues=st.session_state.issues
        c1,c2,c3=st.columns(3)
        with c1:metric("Problems detected",str(len(issues)),"Every row is a real finding")
        with c2:metric("Affected columns",str(len({i.get("column") for i in issues if i.get("column")})))
        with c3:metric("Rows in dataset",f"{len(original):,}")
        if st.session_state.cleaned is None:st.info("No data has been changed. Analysis only reports potential problems.")
        else:st.warning("Approved changes are in the working copy; the uploaded original is unchanged.")
        if not issues:st.success("No configured checks found issues. This does not prove that the dataset is error-free.")
        else:
            st.subheader("Problem summary by column")
            summary=pd.DataFrame([{"Problem":i["title"],"Column":i.get("column") or "Whole row","Affected rows":i["count"],"Share of rows":f"{i['percent']:.1f}%","Severity":i["severity"],"Example":str(i.get("examples",[])[:2])} for i in issues])
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.subheader("Review each finding")
            for item in issues:
                with st.expander(f"{item['title']}  ·  {item.get('column') or 'whole row'}  ·  {item['count']} affected  ·  {item['severity']}",expanded=item.get("kind")=="negative_amount"):
                    st.markdown(f"**Column:** `{item.get('column') or 'Whole row'}`  ·  **Affected rows:** {item['count']:,} ({item['percent']:.1f}%)")
                    st.write(item["explanation"])
                    if item.get("uncertainty"):st.warning(item["uncertainty"])
                    if item.get("metadata",{}).get("format_counts"):st.write("Detected date formats:",item["metadata"]["format_counts"])
                    if item.get("examples"):st.caption("Actual affected values and row examples");st.dataframe(pd.DataFrame(item["examples"]),use_container_width=True,hide_index=True)
                    if item.get("actions"):st.caption("If approved: "+" or ".join(item["actions"]))
        if st.button("Choose cleaning decisions",type="primary"):go("Cleaning Workspace");st.rerun()

elif page=="Cleaning Workspace":
    st.title("Cleaning workspace")
    if st.session_state.original is None:st.info("Upload and analyse a dataset first.")
    elif not st.session_state.analysis_done:st.info("Run analysis first.")
    else:
        issues=st.session_state.issues;decisions=st.session_state.decisions
        reviewed=len(decisions);approved=sum(v.get("action") not in ("Skip","") for v in decisions.values())
        cols=st.columns(4)
        for col,label,value in zip(cols,["Detected","Reviewed","Approved","Remaining"],[len(issues),reviewed,approved,max(0,len(issues)-reviewed)]):
            with col:metric(label,str(value))
        st.progress(1 if not issues else min(reviewed/len(issues),1),text="Review progress")
        if st.session_state.cleaned is None:st.info("No data has been changed. Choose actions below, then apply them explicitly.")
        for item in issues:
            with st.expander(f"{item['title']} · {item.get('column') or 'whole row'} · {item['count']} rows"):
                st.write(item["explanation"])
                if item.get("uncertainty"):st.warning(item["uncertainty"])
                if item.get("examples"):st.dataframe(pd.DataFrame(item["examples"]),use_container_width=True,hide_index=True)
                action=st.selectbox("Decision",["Leave unchanged"]+item["actions"],key=f"decision_{item['id']}")
                custom=st.text_input("Custom value",key=f"custom_{item['id']}") if action=="Enter custom value" else ""
                decisions[item["id"]]={"action":"Skip" if action=="Leave unchanged" else action,"custom":custom}
        if st.button("Apply approved decisions",type="primary",disabled=not any(v.get("action") not in ("Skip","") for v in decisions.values())):
            working=(st.session_state.cleaned if st.session_state.cleaned is not None else st.session_state.original).copy(deep=True)
            st.session_state.undo_stack.append(working.copy(deep=True));logs=[]
            for item in issues:
                decision=decisions.get(item["id"],{});action=decision.get("action","Skip")
                if action=="Skip":continue
                try:
                    working,changed=apply_action(working,item,action,decision.get("custom",""))
                    logs.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":changed,"status":"Applied"})
                except Exception as exc:logs.append({"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"issue":item["title"],"column":item.get("column") or "—","action":action,"affected_records":item["count"],"modified_cells":0,"status":f"Failed: {exc}"})
            st.session_state.cleaned=working;st.session_state.history.extend(logs);st.rerun()
        if st.session_state.undo_stack and st.button("Undo last batch"):
            st.session_state.cleaned=st.session_state.undo_stack.pop();st.session_state.history.append({"time":datetime.now().isoformat(timespec="seconds"),"issue":"Batch","column":"—","action":"Undo","affected_records":0,"modified_cells":0,"status":"Undone"});st.rerun()
        if st.button("Restart from original"):
            st.session_state.cleaned=None;st.session_state.history=[];st.session_state.undo_stack=[];st.session_state.decisions={};st.rerun()

elif page=="Data Preview":
    st.title("Before and after")
    original=st.session_state.original;cleaned=active_df()
    if original is None:st.info("Upload a dataset first.")
    else:
        if cleaned is None:cleaned=original
        vals=[("Rows before",len(original)),("Rows after",len(cleaned)),("Columns before",original.shape[1]),("Columns after",cleaned.shape[1]),("Completeness",f"{quality_score(original)}% → {quality_score(cleaned)}%")]
        for col,(label,value) in zip(st.columns(5),vals):
            with col:metric(label,f"{value:,}" if isinstance(value,int) else value)
        tabs=st.tabs(["Original","Cleaned / current","Missing values"])
        with tabs[0]:st.dataframe(original.head(500),use_container_width=True,hide_index=True)
        with tabs[1]:st.dataframe(cleaned.head(500),use_container_width=True,hide_index=True)
        with tabs[2]:st.dataframe(pd.DataFrame({"Original missing":parsed_copy(original).isna().sum(),"Current missing":parsed_copy(cleaned).isna().sum().reindex(original.columns,fill_value=0)}),use_container_width=True)

elif page=="Cleaning History":
    st.title("Cleaning history")
    if st.session_state.history:st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
    else:st.info("No cleaning decisions have been applied in this session.")
    if st.session_state.undo_stack and st.button("Undo last batch"):
        st.session_state.cleaned=st.session_state.undo_stack.pop();st.rerun()

elif page=="Export Data":
    st.title("Export cleaned data")
    frame=active_df()
    if frame is None:st.info("Upload a dataset first.")
    else:
        original=st.session_state.original
        if st.session_state.cleaned is None:st.info("No data has been changed. CSV output remains byte-identical to the uploaded CSV when possible.")
        report=make_report();fmt=st.radio("Choose format",["CSV","Excel (.xlsx)","PDF"],horizontal=True);stem=(st.session_state.source_name or "dataset").rsplit(".",1)[0]
        try:
            if fmt=="CSV":payload,name,mime=export_csv(st.session_state.original_bytes,original,frame,st.session_state.source_name),f"{stem}_cleaned.csv","text/csv"
            elif fmt.startswith("Excel"):payload,name,mime=excel_bytes(frame),f"{stem}_cleaned.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            else:payload,name,mime=pdf_bytes(frame,report),f"{stem}_cleaned.pdf","application/pdf"
            st.download_button(f"Download {fmt}",payload,name,mime,type="primary")
            changed=sum(str(original.at[r,c])!=str(frame.at[r,c]) for r in original.index.intersection(frame.index) for c in original.columns.intersection(frame.columns))
            st.subheader("Export summary");st.dataframe(pd.DataFrame([{"Metric":"Rows before","Value":len(original)},{"Metric":"Rows after","Value":len(frame)},{"Metric":"Columns before","Value":original.shape[1]},{"Metric":"Columns after","Value":frame.shape[1]},{"Metric":"Changed cells","Value":changed},{"Metric":"Rows removed","Value":max(0,len(original)-len(frame))}]),use_container_width=True,hide_index=True)
            if st.session_state.history:st.subheader("Changes by decision");st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)
            st.subheader("Quality report");st.json(report);st.download_button("Download report (CSV)",report_csv_bytes(report),f"{stem}_report.csv","text/csv")
        except Exception as exc:st.error(f"Export failed: {exc}")

elif page=="About DataSaathi":
    st.markdown('<div class="hero"><div class="hero-kicker">About DataSaathi</div><div class="hero-title">Clarity for your data.<br><span>Control for you.</span></div><div class="hero-copy">Rule-based findings, human decisions. No generative AI model or external AI API is connected.</div></div>',unsafe_allow_html=True)
    st.subheader("Privacy");st.write("Files are processed in the active app session and are not intentionally saved or sent to external AI services. Public host logging and retention are governed by your hosting provider. Avoid uploading confidential data to untrusted deployments.")
    st.subheader("Quality score");st.write("Completeness only: 100 × non-missing cells / all cells. It does not measure validity or correctness.")
    st.subheader("Detection approach");st.write("Automated findings are potential issues, not conclusions. Amounts below zero can be valid (refunds, debt, account balances); each finding shows its column, affected rows, examples, and a user-controlled action.")
