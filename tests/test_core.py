from io import BytesIO

import pandas as pd
import pytest

from datasathi.core import apply_action,profile_dataset,quality_score
from datasathi.io import csv_bytes,excel_bytes,export_csv,parsed_copy,read_uploaded

class Upload:
    def __init__(self,name,data):self.name=name;self.data=data
    def getvalue(self):return self.data

def raw_read(data):return pd.read_csv(BytesIO(data),dtype=str,keep_default_na=False,na_filter=False,skip_blank_lines=False)
def changes(before,after):
    return {(r,c) for r in before.index.intersection(after.index) for c in before.columns.intersection(after.columns) if str(before.at[r,c])!=str(after.at[r,c])}

def test_profile_is_read_only_and_detects_basics():
    df=pd.DataFrame({"name":[" Ava ","Bob","Bob"],"age":["20","","30"]});before=df.copy(deep=True)
    kinds={x["kind"] for x in profile_dataset(df)}
    assert {"missing","duplicates","whitespace"}.issubset(kinds);pd.testing.assert_frame_equal(df,before)

def test_no_decision_csv_is_exact_original_bytes():
    raw=b"id,amount,note\r\n0,4625,N/A\r\n,,\r\n2,1,?\r\n"
    original=read_uploaded(Upload("orders.csv",raw))
    assert original.iloc[0].tolist()==["0","4625","N/A"]
    assert export_csv(raw,original,original.copy(),"orders.csv")==raw

def test_only_approved_empty_row_is_removed_and_other_values_stay_identical():
    raw=b"id,amount,note\r\n0,4625,N/A\r\n,,\r\n2,1,?\r\n"
    original=read_uploaded(Upload("orders.csv",raw));finding=next(x for x in profile_dataset(original) if x["kind"]=="empty_rows")
    cleaned,_=apply_action(original,finding,"Remove affected rows");output=export_csv(raw,original,cleaned,"orders.csv");expected=original.drop(index=finding["rows"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw_read(output),expected);assert len(raw_read(output))==len(original)-1

def test_each_action_changes_only_its_finding_cells():
    df=pd.DataFrame({"text":[" A ","keep"],"amount":["1",""]})
    out,_=apply_action(df,{"kind":"whitespace","rows":[0],"column":"text"},"Trim spaces");assert changes(df,out)=={(0,"text")}
    out,_=apply_action(df,{"kind":"missing","rows":[1],"column":"amount"},"Enter custom value","5");assert changes(df,out)=={(1,"amount")}
    out,_=apply_action(df,{"kind":"missing_token","rows":[0],"column":"text","metadata":{"token":"a"}},"Convert token to blank");assert changes(df,out)==set()
    token_df=pd.DataFrame({"value":["NA","keep"]});out,_=apply_action(token_df,{"kind":"missing_token","rows":[0],"column":"value","metadata":{"token":"na"}},"Convert token to blank");assert changes(token_df,out)=={(0,"value")}

def test_blank_row_is_one_finding_and_missing_columns_exclude_it():
    df=pd.DataFrame({"a":["","1"],"b":["","2"]});issues=profile_dataset(df)
    assert sum(i["kind"]=="empty_rows" for i in issues)==1
    assert not any(i["kind"]=="missing" for i in issues)

def test_date_formats_and_impossible_dates_are_counted():
    df=pd.DataFrame({"order_date":["2026-02-01","02/03/2026","31-Feb-26","March 04, 2026","13-01-2026"]})
    issues=profile_dataset(df);mixed=next(i for i in issues if i["kind"]=="date_formats");invalid=next(i for i in issues if i["kind"]=="invalid_dates")
    assert sum(mixed["metadata"]["format_counts"].values())==4;assert len(invalid["rows"])==1

def test_configured_age_quantity_price_ranges():
    df=pd.DataFrame({"age":["0","101","25"],"quantity":["0","-2","4"],"unit_price":["10","9999999","20"]})
    issues=profile_dataset(df,{"max_age":90,"min_quantity":1,"max_price":1000})
    assert len(next(i for i in issues if i["id"]=="numeric-range-0")["rows"])==2
    assert len(next(i for i in issues if i["id"]=="numeric-range-1")["rows"])==2
    assert len(next(i for i in issues if i["id"]=="numeric-range-2")["rows"])==1

def test_conflicting_duplicate_ids_are_review_only():
    df=pd.DataFrame({"order_id":["1","1"],"amount":["10","11"]});issues=profile_dataset(df)
    conflict=next(i for i in issues if i["kind"]=="conflicting_id");assert "Remove affected rows" not in conflict["actions"]

def test_category_noise_restrictions_and_minority_case_counts():
    df=pd.DataFrame({"Category":["Electronics"]*8+["ELECTRONICS"]*2,"email":["alice@example.com","alcie@example.com"]*5})
    issues=profile_dataset(df);case=next(i for i in issues if i["kind"]=="case")
    assert case["count"]==2;assert not any(i["kind"]=="similar_categories" and i["column"]=="email" for i in issues)

def test_quality_score_is_completeness_only():
    assert quality_score(pd.DataFrame({"a":["1","NA"],"b":["3","4"]}))==75
    assert quality_score(pd.DataFrame())==0

def test_csv_upload_excel_export_roundtrip():
    frame=read_uploaded(Upload("test.csv",b"name,value\nA,1\n"));assert frame.to_dict("records")==[{"name":"A","value":"1"}]
    xlsx=excel_bytes(frame);loaded=pd.read_excel(BytesIO(xlsx),dtype=str,keep_default_na=False);assert loaded.equals(frame)

def test_empty_upload_rejected():
    with pytest.raises(ValueError,match="empty"):read_uploaded(Upload("empty.csv",b""))
