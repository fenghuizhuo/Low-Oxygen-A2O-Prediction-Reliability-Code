# -*- coding: utf-8 -*-
"""A²/O 修订实验 01：原始数据审计、物理清洗及工况分析。

直接运行：python 01_data_audit.py
依赖：pip install numpy pandas openpyxl xlsxwriter matplotlib statsmodels
默认读取新项目根目录的 数据总表.xlsx / Sheet1，输出：
    outputs/01_data_audit/A2O_数据审计与工况分析结果.xlsx
    outputs/01_data_audit/audit_manifest.json
    outputs/01_data_audit/figures/*.png（600 DPI，白色背景）
不生成 TXT，不插补，不删除记录，不训练模型，不使用旧项目结果。
可选参数：--input、--output-dir、--sheet、--no-figures、--use-stage-id。
--use-stage-id 仅在实验日志证实 Stage_ID 可靠时使用；默认按五参数识别区段。
02 脚本须先核对 manifest 的 SUCCESS、工作簿 SHA256，再读取 04_物理清洗数据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sys
import tempfile
from datetime import datetime, date, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

# 在读取数据、创建输出目录及导入分析模块之前检查当前解释器的依赖。
REQUIRED_PACKAGES = ("numpy", "pandas", "openpyxl", "xlsxwriter", "statsmodels", "matplotlib")


def check_dependencies():
    versions, failures = {}, []
    for package in REQUIRED_PACKAGES:
        try:
            versions[package] = version(package)
            import_module(package)
        except Exception as exc:
            failures.append((package, f"{type(exc).__name__}: {exc}"))
    if failures:
        details = "\n".join(f"  {package}: {error}" for package, error in failures)
        names = " ".join(package for package, _ in failures)
        raise RuntimeError(
            f"当前 Python 环境的依赖缺失或无法导入：\n{details}\n"
            f"当前解释器：{sys.executable}\n"
            f'请在对应环境中检查或安装：\n"{sys.executable}" -m pip install {names}'
        )
    versions["Python"] = platform.python_version()
    return versions


STARTUP_VERSIONS = None
if __name__ == "__main__":
    try:
        STARTUP_VERSIONS = check_dependencies()
    except RuntimeError as exc:
        print(f"ERROR | {exc}", file=sys.stderr)
        sys.exit(1)

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel
from statsmodels.tsa.stattools import pacf

VERSION = "A2O_01_data_audit_v1.0.1"
PROJECT_ROOT = Path(r"D:\tools\pythonxiangmu\A2Ochushuiyuce")
INPUT_FILE = PROJECT_ROOT / "数据总表.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "01_data_audit"
WORKBOOK_NAME = "A2O_数据审计与工况分析结果.xlsx"
MANIFEST_NAME = "audit_manifest.json"
CLEAN_SHEET = "04_物理清洗数据"
ID, DATE = "样本序号", "Date"
INF = ["Inf.TP", "Inf.COD", "Inf.NH4+-N", "Inf.TN"]
EFF = ["eff.TP", "eff.TN", "eff.NH4+-N", "eff.COD"]
OP = ["Aerobic_DO", "HRT", "Anaerobic_Feed_Fraction", "Anaerobic_Volume_Fraction", "Anoxic_Volume_Fraction"]
RAW_INPUTS = ["Aerobic_DO", "Anaerobic_Feed_Fraction", *INF, "HRT", "Anaerobic_Volume_Fraction", "Anoxic_Volume_Fraction"]
VARIABLES = RAW_INPUTS + EFF
REQUIRED = [ID, DATE, *VARIABLES]
# (下界, 上界, 下界是否包含)。None 表示无上界。
BOUNDS = {"Aerobic_DO": (0, 5, True), "Inf.TP": (0, 10, False), "eff.TP": (0, 5, False),
          "Inf.COD": (0, 300, False), "eff.COD": (0, 60, False),
          "Inf.NH4+-N": (0, 100, False), "eff.NH4+-N": (0, 10, False),
          "Inf.TN": (0, 100, False), "eff.TN": (0, 20, False), "HRT": (0, None, False),
          **{c: (0, 1, True) for c in OP[2:]}}
LIMITS = {"eff.TP": .5, "eff.TN": 15., "eff.NH4+-N": 5., "eff.COD": 50.}
VOLUME = 57.6
LOW_DO = 2.0
ROUND_DIGITS = 8
IQR_MULTIPLIER = 3.0
MAX_LAG = 30
MIN_CORR_PAIRS = 3
TRANSITION_WINDOWS = (3, 7, 14)
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "缺失", "未测"}
RISK_COLS = {v: f"{v}_Exceedance" for v in EFF}
FIGURE_FORMAT = "png"
FIGURE_DPI = 600
FIGURE_BACKGROUND = "white"
FIGURES = ("water_quality_timeseries.png", "operation_timeseries.png", "missingness.png",
           "water_quality_boxplots.png", "pearson_correlation.png", "spearman_correlation.png",
           "effluent_acf_pacf.png", "operation_blocks.png", "tp_exceedance.png")
LOG = logging.getLogger("A2O.audit")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_missing(value):
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in MISSING_TOKENS
    try:
        return bool(pd.isna(value))
    except (ValueError, TypeError):
        return False


def numeric(value):
    if is_missing(value) or isinstance(value, (bool, np.bool_, datetime, date)):
        return np.nan
    try:
        v = float(value)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def parse_date(value, epoch):
    if is_missing(value) or isinstance(value, (bool, np.bool_)):
        return pd.NaT
    try:
        if isinstance(value, (int, float, np.number)):
            value = from_excel(float(value), epoch)
        elif isinstance(value, str):
            value = value.strip()
            # 纯数字 Excel 日期序列号；YYYYMMDD 单独解析。
            if value.isdigit() and len(value) == 8:
                value = datetime.strptime(value, "%Y%m%d")
            elif value.replace(".", "", 1).isdigit():
                value = from_excel(float(value), epoch)
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None or ts != ts.normalize():
            return pd.NaT  # 日尺度数据不得默默截断时间或转换时区
        return ts
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def read_source(path, sheet):
    """保留单元格原始类型和额外字段；不读取公式缓存代替真实观测。"""
    wb = load_workbook(path, read_only=True, data_only=False)
    try:
        if sheet not in wb.sheetnames:
            raise ValueError(f"缺少工作表 {sheet}；实际为 {wb.sheetnames}")
        rows = wb[sheet].iter_rows(values_only=True)
        headers = list(next(rows, ()))
        while headers and headers[-1] is None:
            headers.pop()
        headers = [str(h).strip() if h is not None else "" for h in headers]
        if not headers or any(not h for h in headers) or len(set(headers)) != len(headers):
            raise ValueError("表头为空或重复，请核对原始表。")
        missing = set(REQUIRED) - set(headers)
        if missing:
            raise ValueError(f"缺少必要字段：{sorted(missing)}")
        records = []
        for row in rows:
            if any(not is_missing(v) for v in row[len(headers):]):
                raise ValueError("存在未命名的额外数据列，请核对表头。")
            records.append(list(row[:len(headers)]))
        # 仅移除末尾 Excel 空白格式行；中间整行空白视为身份错误。
        while records and all(is_missing(v) for v in records[-1]):
            records.pop()
        if not records:
            raise ValueError("原始表没有记录。")
        raw = pd.DataFrame(records, columns=headers, dtype=object)
        epoch = wb.epoch
    finally:
        wb.close()
    ids = raw[ID].map(numeric)
    dates = raw[DATE].map(lambda x: parse_date(x, epoch))
    if ids.isna().any() or (ids <= 0).any() or (ids % 1 != 0).any() or (ids > 2**53-1).any():
        raise ValueError("样本序号存在缺失、非正整数或非法值。")
    if dates.isna().any():
        raise ValueError(f"Date 无法解析或含非零时刻，涉及原始 Excel 行：{(np.flatnonzero(dates.isna())+2).tolist()}")
    if ids.duplicated().any() or dates.duplicated().any():
        raise ValueError("存在重复样本序号或日期，停止发布正式结果。")
    order = np.argsort(dates.to_numpy(), kind="stable")
    ids = ids.iloc[order].astype('int64').reset_index(drop=True)
    dates = pd.to_datetime(dates.iloc[order]).reset_index(drop=True)
    if not ids.is_monotonic_increasing:
        raise ValueError("样本序号与时间顺序冲突，请核查。")
    base = raw.iloc[order].reset_index(drop=True).copy()
    base[ID], base[DATE] = ids, dates
    # 额外原始字段必须保留，但不得与自动生成的字段冲突。
    generated = {"Source_Excel_Row", "Operation_Valid", "Nitrogen_Consistency_Flag", "Low_DO_Flag",
                 "Operation_Block_ID", "Operation_Combination_ID", "Operation_Change_Known", "Operation_Block_Start_Reason",
                 "Days_Since_Operation_Change", "Days_In_Operation_Block", "Q_L_h", "Q_L_d", "Aerobic_Volume_Fraction",
                 "Anoxic_Feed_Fraction", *RISK_COLS.values(), *[f"Transition_{k}d" for k in TRANSITION_WINDOWS],
                 *[f"{c}_IQR_Flag" for c in INF], "Any_IQR_Flag", "Any_Fixed_Boundary_Flag", "Any_Format_Error"}
    clash = generated.intersection(headers)
    if clash:
        raise ValueError(f"原始额外字段与自动字段重名：{sorted(clash)}")
    base["Source_Excel_Row"] = order + 2
    return raw, base


def clean_and_audit(base):
    raw_num = pd.DataFrame({c: base[c].map(numeric).astype(float) for c in VARIABLES})
    original_missing = pd.DataFrame({c: base[c].map(is_missing) for c in VARIABLES})
    format_error = raw_num.isna() & ~original_missing
    fixed = pd.DataFrame(False, index=base.index, columns=VARIABLES)
    clean = base.copy()
    for c in VARIABLES:
        lo, hi, inclusive = BOUNDS[c]
        s = raw_num[c]
        bad = (s < lo if inclusive else s <= lo) | ((s > hi) if hi is not None else False)
        fixed[c] = bad.fillna(False)
        clean[c] = s.mask(fixed[c])
    iqr_flags = pd.DataFrame(False, index=base.index, columns=VARIABLES)
    iqr_rows = []
    for c in INF:
        s = clean[c].dropna()
        q1, q3 = s.quantile([.25, .75]) if len(s) else (np.nan, np.nan)
        width = q3-q1
        lo, hi = q1-IQR_MULTIPLIER*width, q3+IQR_MULTIPLIER*width
        iqr_flags[c] = (clean[c] < lo) | (clean[c] > hi)
        iqr_rows.append({"Variable": c, "N_valid": len(s), "Q1": q1, "Q3": q3, "IQR": width,
                         "Lower": lo, "Upper": hi, "Flagged_N": int(iqr_flags[c].sum()), "Action": "仅标记，不置空"})
        clean[f"{c}_IQR_Flag"] = iqr_flags[c].astype(int)
    clean["Any_IQR_Flag"] = iqr_flags.any(axis=1).astype(int)
    clean["Any_Fixed_Boundary_Flag"] = fixed.any(axis=1).astype(int)
    clean["Any_Format_Error"] = format_error.any(axis=1).astype(int)
    # 联合约束无法定位到某一个体积分数；保留两项数值，整条记录标为不具备建模资格。
    a, b = OP[-2:]
    joint_bad = clean[a].notna() & clean[b].notna() & (clean[a]+clean[b] >= 1)
    op_valid = clean[OP].notna().all(axis=1) & ~joint_bad
    clean["Operation_Valid"] = op_valid.astype(int)
    issues = []
    nitrogen_bad = pd.Series(False, index=base.index)
    for prefix in ("Inf", "eff"):
        x, y = f"{prefix}.NH4+-N", f"{prefix}.TN"
        mask = clean[x].notna() & clean[y].notna() & (clean[x] > clean[y])
        nitrogen_bad |= mask
        for i in base.index[mask]:
            issues.append({ID: base.at[i,ID], DATE: base.at[i,DATE], "Variable": f"{x} / {y}", "Issue": "NH4+-N > TN", "Action": "保留并核查实验日志", "Original_Value": f"{clean.at[i,x]} / {clean.at[i,y]}"})
    clean["Nitrogen_Consistency_Flag"] = nitrogen_bad.astype(int)
    for i in base.index[joint_bad]:
        issues.append({ID:base.at[i,ID],DATE:base.at[i,DATE],"Variable":f"{a} + {b}","Issue":"两区容积分数之和≥1","Action":"保留原数值，禁止当前记录建模","Original_Value":f"{clean.at[i,a]} + {clean.at[i,b]}"})
    for i in base.index[~op_valid]:
        issues.append({ID:base.at[i,ID],DATE:base.at[i,DATE],"Variable":"Operation_Valid","Issue":"运行或结构变量缺失/无效","Action":"当前样本不具备建模资格；有效出水观测保留","Original_Value":None})
    rows = []
    for i in base.index:
        for c in VARIABLES:
            orig, fmt, phy, iq = (bool(t.at[i,c]) for t in (original_missing, format_error, fixed, iqr_flags))
            reason = "原始缺失" if orig else "数值格式/非有限值" if fmt else "固定边界超限" if phy else "3×IQR统计极端值（保留）" if iq else "有效"
            row = {ID:base.at[i,ID], DATE:base.at[i,DATE], "Source_Excel_Row":base.at[i,"Source_Excel_Row"],
                   "Variable":c,"Original_Value":base.at[i,c],"Clean_Value":clean.at[i,c],"Reason":reason,
                   "Original_Missing":int(orig),"Format_Error":int(fmt),"Fixed_Boundary_Flag":int(phy),"IQR_Flag":int(iq),
                   "New_Missing":int(not orig and pd.isna(clean.at[i,c]))}
            rows.append(row)
            if fmt or phy:
                issues.append({ID:row[ID], DATE:row[DATE], "Variable":c, "Issue":reason, "Action":"对应单元格置空", "Original_Value":row["Original_Value"]})
    clean["Q_L_h"] = VOLUME/clean["HRT"]
    clean["Q_L_d"] = clean["Q_L_h"]*24
    clean["Aerobic_Volume_Fraction"] = (1-clean[a]-clean[b]).mask(joint_bad)
    clean["Anoxic_Feed_Fraction"] = 1-clean["Anaerobic_Feed_Fraction"]
    if not np.isfinite(clean[["Q_L_h","Q_L_d"]].dropna().to_numpy()).all():
        raise ValueError("HRT 流量换算出现非有限值，请核查单位及原始记录。")
    clean["Low_DO_Flag"] = clean["Aerobic_DO"].le(LOW_DO).where(clean["Aerobic_DO"].notna()).astype("Int64")
    for c, threshold in LIMITS.items():
        clean[RISK_COLS[c]] = clean[c].gt(threshold).where(clean[c].notna()).astype("Int64")
    return clean, raw_num, original_missing, format_error, fixed, iqr_flags, pd.DataFrame(rows), pd.DataFrame(issues,columns=[ID,DATE,"Variable","Issue","Action","Original_Value"]), pd.DataFrame(iqr_rows)


def unit(c):
    return "h" if c == "HRT" else "fraction" if c in OP[2:] else "mg/L"


def descriptive(df):
    rows = []
    for c in VARIABLES:
        s = df[c].dropna(); q = s.quantile([.05,.25,.5,.75,.95]) if len(s) else pd.Series(np.nan,index=[.05,.25,.5,.75,.95])
        rows.append({"Variable":c,"Unit":unit(c),"N_total":len(df),"N_valid":len(s),"N_missing":len(df)-len(s),"Missing_rate_pct":100*(1-len(s)/len(df)),
                     "Min":s.min(),"P5":q[.05],"Q1":q[.25],"Median":q[.5],"Mean":s.mean(),"Q3":q[.75],"P95":q[.95],"Max":s.max(),"SD":s.std(ddof=1),"IQR":q[.75]-q[.25]})
    return pd.DataFrame(rows)


def calendar_frame(clean):
    idx = pd.date_range(clean[DATE].min(),clean[DATE].max(),freq="D")
    if len(idx)>100000:
        raise ValueError("日历跨度异常，请核对日期。")
    return clean.set_index(DATE)[VARIABLES].reindex(idx)


def runs(mask):
    """返回布尔序列中连续 True 的闭区间位置。"""
    x = np.r_[False,np.asarray(mask,dtype=bool),False].astype(int)
    edges = np.diff(x)
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1))


def missing_analysis(clean, raw_missing, fmt, fixed, calendar):
    summaries, gaps = [], []
    for c in VARIABLES:
        missing = clean[c].isna(); periods = runs(calendar[c].isna())
        summaries.append({"Variable":c,"N_total":len(clean),"Original_Missing_N":int(raw_missing[c].sum()),
                          "Format_Error_N":int(fmt[c].sum()),"Fixed_Boundary_N":int(fixed[c].sum()),
                          "New_Missing_N":int((missing & ~raw_missing[c]).sum()),"Clean_Missing_N":int(missing.sum()),
                          "Clean_Valid_N":int((~missing).sum()),"Missing_rate_pct":100*missing.mean(),
                          "Calendar_Missing_Run_N":len(periods),"Longest_Calendar_Missing_days":max((e-s+1 for s,e in periods),default=0)})
        for s,e in periods:
            ix=calendar.index[s:e+1]
            recorded=clean[DATE].isin(ix)
            gaps.append({"Variable":c,"Start":ix[0],"End":ix[-1],"Calendar_Days":len(ix),"Recorded_Missing_N":int((recorded & missing).sum()),"Absent_Date_N":len(ix)-int(recorded.sum())})
    pattern_rows=[]
    for label, mask in [("四项进水全缺失",clean[INF].isna().all(axis=1)),("任一进水缺失",clean[INF].isna().any(axis=1)),("四项出水全缺失",clean[EFF].isna().all(axis=1)),("进出水均至少一项缺失",clean[INF].isna().any(axis=1)&clean[EFF].isna().any(axis=1)),("进出水八项全缺失",clean[INF+EFF].isna().all(axis=1))]:
        pattern_rows.append({"Pattern":label,"N":int(mask.sum()),"Rate_pct":100*mask.mean()})
    for c in INF:
        target=c.replace('Inf.','eff.')
        pattern_rows.append({"Pattern":f"{c} 与 {target} 同时缺失","N":int((clean[c].isna()&clean[target].isna()).sum()),"Rate_pct":100*(clean[c].isna()&clean[target].isna()).mean()})
    return pd.DataFrame(summaries), pd.DataFrame(gaps,columns=["Variable","Start","End","Calendar_Days","Recorded_Missing_N","Absent_Date_N"]),pd.DataFrame(pattern_rows)


def reference_stats(df):
    result=[]
    for c,lim in LIMITS.items():
        s=df[c].dropna(); n=len(s); yes=int(s.le(lim).sum()); no=n-yes
        result.append({"Target":c,"Reference_mg_L":lim,"N_total":len(df),"N_valid":n,"N_missing":len(df)-n,"Within_N":yes,"Exceed_N":no,
                       "Within_pct":100*yes/n if n else np.nan,"Exceed_pct":100*no/n if n else np.nan,"Min":s.min(),"Mean":s.mean(),"Median":s.median(),"Max":s.max()})
    return pd.DataFrame(result)


def monthly_tp(clean):
    rows=[]
    for month,df in clean.groupby(clean[DATE].dt.to_period('M'),sort=True):
        r=reference_stats(df).iloc[0].to_dict(); r["Month"]=str(month); rows.append(r)
    out=pd.DataFrame(rows)
    return out[["Month"]+[c for c in out if c!="Month"]]


def correlations(clean):
    x=clean[VARIABLES]; valid=x.notna().astype(int)
    return x.corr(method="pearson",min_periods=MIN_CORR_PAIRS),x.corr(method="spearman",min_periods=MIN_CORR_PAIRS),valid.T@valid


def temporal_analysis(calendar):
    acf_rows,pacf_rows,intervals=[],[],[]
    for c in EFF:
        s=calendar[c]
        for k in range(1,MAX_LAG+1):
            pairs=pd.concat([s,s.shift(k)],axis=1).dropna()
            x,y=pairs.iloc[:,0],pairs.iloc[:,1]
            corr=x.corr(y) if len(pairs)>=MIN_CORR_PAIRS and x.nunique()>1 and y.nunique()>1 else np.nan
            acf_rows.append({"Target":c,"Lag_days":k,"ACF_pairwise_Pearson":corr,"N_pairs":len(pairs),"Status":"OK" if pd.notna(corr) else "NE"})
        seg=runs(s.notna()); longest=max(seg,key=lambda t:t[1]-t[0],default=None)
        for num,(a,b) in enumerate(seg,1):
            n=b-a+1; primary=(a,b)==longest; series=s.iloc[a:b+1]; maxlag=min(MAX_LAG,max(0,n//2-1)); selected=primary or n>=2*(MAX_LAG+1)
            method="none"; status="未选为PACF区间"
            if selected and maxlag>=1 and series.nunique()>1:
                try:
                    vals=pacf(series.to_numpy(),nlags=maxlag,method="ywm")
                    status="OK" if np.isfinite(vals).all() else "部分不可评估"; method="Yule-Walker (MLE)"
                except (ValueError,np.linalg.LinAlgError) as exc:
                    vals=np.full(maxlag+1,np.nan); status=f"NE: {exc}"
            else:
                vals=np.full(maxlag+1,np.nan); status="NE: 样本不足或常数" if selected else status
            if selected:
                for k in range(1,MAX_LAG+1):
                    val=vals[k] if k<len(vals) and np.isfinite(vals[k]) else np.nan
                    pacf_rows.append({"Target":c,"Interval_ID":num,"Primary":int(primary),"Start":s.index[a],"End":s.index[b],"N":n,"Lag_days":k,"PACF":val,"Status":"OK" if pd.notna(val) else "NE"})
            intervals.append({"Target":c,"Interval_ID":num,"Start":s.index[a],"End":s.index[b],"N":n,"Primary":int(primary),"PACF_Selected":int(selected),"Max_Lag":maxlag if selected else 0,"Method":method,"Status":status})
        if not seg:
            for k in range(1,MAX_LAG+1):
                pacf_rows.append({"Target":c,"Interval_ID":None,"Primary":1,"Start":None,"End":None,"N":0,"Lag_days":k,"PACF":np.nan,"Status":"NE"})
    return pd.DataFrame(acf_rows),pd.DataFrame(pacf_rows),pd.DataFrame(intervals,columns=["Target","Interval_ID","Start","End","N","Primary","PACF_Selected","Max_Lag","Method","Status"])


def operation_analysis(clean, use_stage_id=False):
    """连续工况与去重组合分开；首段、断点及无效工况不假定已知调整日。"""
    d=clean.copy()
    if use_stage_id and ("Stage_ID" not in d or d["Stage_ID"].map(is_missing).any()):
        raise ValueError("--use-stage-id 要求原始 Stage_ID 完整且已由实验日志核实。")
    keys=[tuple(round(float(row[c]),ROUND_DIGITS) for c in OP) if row["Operation_Valid"] else None for _,row in d.iterrows()]
    combo_map={}; blocks=[]; combinations=[]; knowns=[]; reasons=[]; since=[]; block_days=[]
    prev_key=None; prev_date=None; prev_stage=None; block_n=0; start=None; known=False; reason=""; last_change=None
    for i,key in enumerate(keys):
        t=d.at[i,DATE]; stage=d.at[i,"Stage_ID"] if use_stage_id else None
        gap=prev_date is not None and (t-prev_date).days!=1
        valid_change=i>0 and not gap and key is not None and prev_key is not None and key!=prev_key
        stage_change=use_stage_id and i>0 and stage!=prev_stage
        if i==0 or gap or key!=prev_key or stage_change:
            block_n+=1; start=t; known=bool(valid_change)
            reason=("首条记录，调整日期未知" if i==0 else "日期断点" if gap else "工况无效" if key is None else "前序工况无效，调整日期未知" if prev_key is None else "五参数发生变化" if valid_change else "Stage_ID变化，参数未变化")
            if known: last_change=t
            elif gap or key is None or prev_key is None or i==0: last_change=None
            elif stage_change: known=last_change is not None
        if key is not None and key not in combo_map: combo_map[key]=f"OP{len(combo_map)+1:03d}"
        blocks.append(f"B{block_n:03d}"); combinations.append(combo_map.get(key,pd.NA)); knowns.append(int(known and key is not None)); reasons.append(reason)
        since.append((t-last_change).days if known and last_change is not None and key is not None else pd.NA)
        block_days.append((t-start).days+1); prev_key,prev_date,prev_stage=key,t,stage
    d["Operation_Block_ID"]=blocks; d["Operation_Combination_ID"]=combinations
    d["Operation_Block_Start_Reason"]=reasons; d["Operation_Change_Known"]=knowns
    d["Days_Since_Operation_Change"]=pd.array(since,dtype="Int64"); d["Days_In_Operation_Block"]=block_days
    for k in TRANSITION_WINDOWS: d[f"Transition_{k}d"]=d["Days_Since_Operation_Change"].lt(k).astype("Int64")
    def summarize(g,key,value):
        r={key:value,"Start":g[DATE].min(),"End":g[DATE].max(),"N_records":len(g),"Operation_Valid_N":int(g.Operation_Valid.sum()),"Low_DO_N":int(g.Low_DO_Flag.eq(1).sum()),"Higher_DO_N":int(g.Low_DO_Flag.eq(0).sum())}
        if key=="Operation_Block_ID":
            r.update(Calendar_Days=(r["End"]-r["Start"]).days+1,Start_Reason=g.Operation_Block_Start_Reason.iloc[0],Operation_Combination_ID=g.Operation_Combination_ID.iloc[0])
        else: r["Block_N"]=g.Operation_Block_ID.nunique()
        if "Stage_ID" in g:r["Stage_ID_values"]=" | ".join(map(str,g.Stage_ID.dropna().unique()))
        for c in OP:
            v=g[c].dropna().round(ROUND_DIGITS);r[c]=v.iloc[0] if len(v) and v.nunique()==1 and g[c].notna().all() else np.nan
        for k in TRANSITION_WINDOWS:
            f=g[f"Transition_{k}d"];r[f"Transition_{k}d_N"]=int(f.eq(1).sum());r[f"Continued_{k}d_N"]=int(f.eq(0).sum());r[f"Unknown_{k}d_N"]=int(f.isna().sum())
        for c in INF+EFF:
            s=g[c].dropna()
            for stat,value in [("N_valid",len(s)),("Min",s.min()),("Mean",s.mean()),("Median",s.median()),("Max",s.max()),("SD",s.std(ddof=1))]:r[f"{c}_{stat}"]=value
            if c in LIMITS:r[f"{c}_Exceed_N"]=int(s.gt(LIMITS[c]).sum());r[f"{c}_Exceed_pct"]=100*s.gt(LIMITS[c]).mean() if len(s) else np.nan
        return r
    bt=pd.DataFrame([summarize(g,"Operation_Block_ID",v) for v,g in d.groupby("Operation_Block_ID",sort=False)])
    ct=pd.DataFrame([summarize(g,"Operation_Combination_ID",v) for v,g in d.groupby("Operation_Combination_ID",sort=False,dropna=True)])
    if ct.empty:ct=pd.DataFrame(columns=["Operation_Combination_ID","N_records","Block_N",*OP])
    levels=[];low=[]
    for c in OP:
        for val,n in d[c].round(ROUND_DIGITS).value_counts(dropna=False).sort_index().items():levels.append({"Variable":c,"Level":val,"Unit":unit(c),"N_records":int(n),"Pct_all_records":100*n/len(d),"Status":"Missing" if pd.isna(val) else "Observed"})
    for label,mask in [("DO <= 2.0 mg/L",d.Low_DO_Flag.eq(1)),("DO > 2.0 mg/L",d.Low_DO_Flag.eq(0)),("DO missing/invalid",d.Low_DO_Flag.isna())]:
        g=d.loc[mask.fillna(False)]
        for _,r in reference_stats(g).iterrows():low.append({"DO_Group":label,"N_records":len(g),"Pct_all_records":100*len(g)/len(d),"Operation_Valid_N":int(g.Operation_Valid.sum()),**r.to_dict()})
    return d,bt,ct,pd.DataFrame(levels),pd.DataFrame(low)


def dictionary(raw,clean):
    names={ID:"原始样本序号",DATE:"日历日期","Stage_ID":"实验日志阶段（若存在）","Aerobic_DO":"好氧区溶解氧","HRT":"总水力停留时间","Anaerobic_Feed_Fraction":"厌氧区进水比例","Anaerobic_Volume_Fraction":"厌氧区容积分数","Anoxic_Volume_Fraction":"缺氧区容积分数","Q_L_h":"名义小时流量","Q_L_d":"名义日流量","Aerobic_Volume_Fraction":"1−厌氧−缺氧容积分数","Anoxic_Feed_Fraction":"1−厌氧进水比例","Operation_Valid":"1=运行及结构参数有效；0=当前样本不得建模","Low_DO_Flag":"1=DO≤2；0=DO>2；空=DO无效或缺失","Operation_Block_ID":"连续工况编号","Operation_Combination_ID":"五参数去重组合编号；无效工况为空","Operation_Change_Known":"1=已知参数变化日期；0=未知","Days_Since_Operation_Change":"调整日为0，之后按日历累计；未知为空","Days_In_Operation_Block":"区段内第几日（从1开始）","Operation_Block_Start_Reason":"区段开始原因","Source_Excel_Row":"原始Excel行号（仅追踪）","Nitrogen_Consistency_Flag":"1=氨氮大于总氮；仅标记","Any_IQR_Flag":"任一进水3×IQR标记；仅描述","Any_Format_Error":"任一分析变量格式无效","Any_Fixed_Boundary_Flag":"任一分析变量固定边界异常"}
    rows=[]
    for c in clean.columns:
        if c in INF: role="原始输入-进水";desc="进水实测浓度"
        elif c in EFF: role="回归目标";desc="出水实测浓度"
        elif c in OP: role="原始输入-运行" if c in OP[:3] else "原始输入-结构";desc=names[c]
        elif c in RISK_COLS.values(): role="分类标签/描述";desc="1=实测超过参考限值；0=未超过；空=未测"
        else: role="追踪/辅助/审计（禁止作为原始模型输入）";desc=names.get(c,"原始额外字段" if c in raw else "审计标记；1=是，0=否，未知为空")
        if c.startswith("Transition_"):desc="1=已知参数调整后前指定日历天数；0=持续运行；空=调整日期未知"
        u=unit(c) if c in VARIABLES else {"Q_L_h":"L/h","Q_L_d":"L/d","Aerobic_Volume_Fraction":"fraction","Anoxic_Feed_Fraction":"fraction","Days_Since_Operation_Change":"d","Days_In_Operation_Block":"d"}.get(c,"")
        rows.append({"Field":c,"Definition":desc,"Unit":u,"Role":role,"Original_Field":int(c in raw),"Model_Raw_Input":int(c in RAW_INPUTS)})
    return pd.DataFrame(rows)


def verify(raw,clean,raw_num,original_missing,fmt,fixed,iqr,audit,missing,ref,blocks,combos,pear,spear,pair_n,acf,pacf_df,calendar,source_hash_before,source_hash_after):
    checks=[]
    def add(name,ok,detail):checks.append({"Check":name,"Status":"PASS" if bool(ok) else "FAIL","Detail":str(detail)})
    add("原始文件未变化",source_hash_before==source_hash_after,source_hash_after)
    add("记录不删除",len(raw)==len(clean),len(clean))
    add("样本身份唯一",clean[ID].is_unique and clean[DATE].is_unique,"样本序号及日期")
    add("时间严格递增",clean[DATE].is_monotonic_increasing and clean[ID].is_monotonic_increasing,"排序后")
    add("清洗仅处理格式及固定边界",np.array_equal(clean[VARIABLES].to_numpy(float),raw_num.mask(fixed).to_numpy(float),equal_nan=True),"IQR不置空；无插补")
    add("原始缺失保留",bool((~original_missing|clean[VARIABLES].isna()).all().all()),"全部13变量")
    add("IQR仅标记进水",not iqr[[c for c in VARIABLES if c not in INF]].any().any(),int(iqr.to_numpy().sum()))
    add("逐单元格审计完整",len(audit)==len(clean)*len(VARIABLES) and not audit.duplicated([ID,"Variable"]).any(),len(audit))
    add("新增缺失数对账",int(missing.New_Missing_N.sum())==int(fmt.to_numpy().sum()+fixed.to_numpy().sum())==int(audit.New_Missing.sum()),int(missing.New_Missing_N.sum()))
    add("缺失数量对账",int(missing.Clean_Missing_N.sum())==int(clean[VARIABLES].isna().to_numpy().sum()),int(missing.Clean_Missing_N.sum()))
    add("四项参考标签与原值一致",all(clean[RISK_COLS[c]].equals(clean[c].gt(lim).where(clean[c].notna()).astype("Int64")) for c,lim in LIMITS.items()),"缺测不记为0")
    add("参考限值计数对账",bool(((ref.Within_N+ref.Exceed_N)==ref.N_valid).all()),ref.N_valid.tolist())
    add("工况区段覆盖全部记录",int(blocks.N_records.sum())==len(clean),len(blocks))
    add("有效组合计数对账",int(combos.N_records.sum())==int(clean.Operation_Valid.sum()),len(combos))
    add("工况联合物理条件",bool((clean.loc[clean.Operation_Valid.eq(1),OP[-2:]].sum(axis=1)<1).all()),int(clean.Operation_Valid.sum()))
    add("无效工况不分配有效组合",clean.loc[clean.Operation_Valid.eq(0),"Operation_Combination_ID"].isna().all(),"无效工况保留有效出水")
    add("低DO标签正确",clean.Low_DO_Flag.equals(clean.Aerobic_DO.le(LOW_DO).where(clean.Aerobic_DO.notna()).astype("Int64")),int(clean.Low_DO_Flag.eq(1).sum()))
    for k in TRANSITION_WINDOWS:
        f=clean[f"Transition_{k}d"];add(f"{k}d过渡标记正确",f.equals(clean.Days_Since_Operation_Change.lt(k).astype("Int64")) and f.isna().equals(clean.Operation_Change_Known.eq(0)),f"过渡={f.eq(1).sum()},持续={f.eq(0).sum()},未知={f.isna().sum()}")
    add("相关矩阵维度",all(t.shape==(13,13) for t in (pear,spear,pair_n)),"13×13")
    add("相关矩阵对称",all(np.allclose(t.to_numpy(float),t.to_numpy(float).T,equal_nan=True) for t in (pear,spear,pair_n)),"Pearson/Spearman/配对数")
    add("共同观测数对角线",np.array_equal(np.diag(pair_n),clean[VARIABLES].notna().sum().to_numpy()),"按变量自身有效数")
    add("ACF固定日历滞后",len(acf)==len(EFF)*MAX_LAG and all(int(r.N_pairs)==int((calendar[r.Target].notna()&calendar[r.Target].shift(int(r.Lag_days)).notna()).sum()) for r in acf.itertuples()),len(acf))
    add("PACF主区间每目标30阶记录",len(pacf_df.loc[pacf_df.Primary.eq(1)])==len(EFF)*MAX_LAG,"不足阶标记NE")
    add("Q换算",np.allclose(clean.Q_L_h,VOLUME/clean.HRT,equal_nan=True) and np.allclose(clean.Q_L_d,clean.Q_L_h*24,equal_nan=True),"Q不作为模型输入")
    result=pd.DataFrame(checks)
    if result.Status.eq("FAIL").any():raise RuntimeError("结果核查失败："+result.loc[result.Status.eq("FAIL"),"Check"].str.cat(sep="；"))
    return result


def draw_figures(clean,calendar,pear,spear,acf,pacf_df,blocks,monthly,directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    directory.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        try:
            fig.tight_layout()
            fig.savefig(directory/name, format=FIGURE_FORMAT, dpi=FIGURE_DPI,
                        facecolor=FIGURE_BACKGROUND, edgecolor=FIGURE_BACKGROUND,
                        transparent=False, bbox_inches="tight")
        finally:
            plt.close(fig)
    def timeaxis(ax):
        loc=mdates.AutoDateLocator(minticks=4,maxticks=8);ax.xaxis.set_major_locator(loc);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc));ax.grid(alpha=.18)
    fig,axs=plt.subplots(4,2,figsize=(12,8),sharex=True)
    for ax,c in zip(axs.flat,["Inf.TP","eff.TP","Inf.TN","eff.TN","Inf.NH4+-N","eff.NH4+-N","Inf.COD","eff.COD"]):
        ax.plot(calendar.index,calendar[c],lw=.8);ax.set_title(c);ax.set_ylabel("mg/L");timeaxis(ax)
        if c in LIMITS:ax.axhline(LIMITS[c],ls="--",lw=.8,color="#a55e45",label="Reference");ax.legend(fontsize=7)
    save(fig,FIGURES[0])
    fig,axs=plt.subplots(5,1,figsize=(11,8),sharex=True)
    for ax,c in zip(axs,OP):
        ax.plot(calendar.index,calendar[c],drawstyle="steps-post",lw=1);ax.set_ylabel(unit(c));ax.set_title(c);timeaxis(ax)
        if c=="Aerobic_DO":ax.axhline(LOW_DO,ls="--",color="#a55e45",lw=.8)
    save(fig,FIGURES[1])
    fig,ax=plt.subplots(figsize=(12,5));arr=calendar[VARIABLES].isna().T.to_numpy(int);ax.imshow(arr,aspect="auto",interpolation="nearest",cmap="Greys",vmin=0,vmax=1)
    ax.set_yticks(range(len(VARIABLES)),VARIABLES);ticks=np.unique(np.linspace(0,len(calendar)-1,min(7,len(calendar)),dtype=int));ax.set_xticks(ticks,[calendar.index[i].strftime("%Y-%m-%d") for i in ticks],rotation=20);ax.set_title("Missing observations (black)");save(fig,FIGURES[2])
    fig,axs=plt.subplots(2,4,figsize=(12,6))
    for ax,c in zip(axs.flat,INF+EFF):
        s=clean[c].dropna();ax.set_title(c);ax.set_ylabel("mg/L")
        if len(s):ax.boxplot(s.to_numpy(),showfliers=True)
        else:ax.text(.5,.5,"NE",ha="center",transform=ax.transAxes)
        ax.set_xticks([])
    save(fig,FIGURES[3])
    for table,name,label in [(pear,FIGURES[4],"Pearson"),(spear,FIGURES[5],"Spearman")]:
        fig,ax=plt.subplots(figsize=(10,9));mat=table.to_numpy(float);im=ax.imshow(mat,vmin=-1,vmax=1,cmap="RdBu_r");ax.set_xticks(range(13),table.columns,rotation=55,ha="right");ax.set_yticks(range(13),table.index)
        for i in range(13):
            for j in range(13):
                v=mat[i,j];ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "NE",ha="center",va="center",fontsize=7,color="white" if abs(v)>.70 else "black")
        fig.colorbar(im,ax=ax,shrink=.7);ax.set_title(label+" correlation (pairwise valid observations)");save(fig,name)
    fig,axs=plt.subplots(4,2,figsize=(11,8),sharex=True)
    for i,c in enumerate(EFF):
        for ax,frame,col,title in [(axs[i,0],acf.loc[acf.Target.eq(c)],"ACF_pairwise_Pearson","calendar-lag correlation"),(axs[i,1],pacf_df.loc[pacf_df.Target.eq(c)&pacf_df.Primary.eq(1)],"PACF","PACF (longest continuous interval)")]:
            ax.axhline(0,color="black",lw=.6);ax.vlines(frame.Lag_days,0,frame[col],lw=1);ax.scatter(frame.Lag_days,frame[col],s=8);ax.set_ylim(-1.05,1.05);ax.set_title(f"{c}: {title}");ax.set_xlabel("Lag (days)")
    save(fig,FIGURES[6])
    fig,ax=plt.subplots(figsize=(12,3));colors=plt.get_cmap("tab20")
    for i,r in blocks.iterrows():
        a=mdates.date2num(r.Start);n=int(r.Calendar_Days);ax.barh(0,n,left=a,height=.5,color=colors(i%20),edgecolor="white",linewidth=.5)
        if n>=20:ax.text(a+n/2,0,r.Operation_Block_ID,ha="center",va="center",fontsize=7)
    ax.set_yticks([]);ax.xaxis_date();timeaxis(ax);ax.set_title("Continuous operating-condition blocks");save(fig,FIGURES[7])
    fig,axs=plt.subplots(2,1,figsize=(11,6));ax=axs[0];ax.plot(calendar.index,calendar["eff.TP"],lw=.8);ax.axhline(.5,ls="--",color="#a55e45");ax.set_ylabel("Effluent TP (mg/L)");timeaxis(ax)
    ax=axs[1];x=np.arange(len(monthly));ax.bar(x,monthly.Within_N,label="Within reference");ax.bar(x,monthly.Exceed_N,bottom=monthly.Within_N,label="Exceeds reference");ax.set_xticks(x,monthly.Month,rotation=60,ha="right");ax.set_ylabel("Observed records");ax.legend();save(fig,FIGURES[8])


def config_dict(args):
    return {"Script_Version":VERSION,"Input_Sheet":args.sheet,"Raw_Input_Columns":RAW_INPUTS,"Targets":EFF,"Fixed_Bounds":BOUNDS,"Reference_Limits_mg_L":LIMITS,"Reactor_Volume_L":VOLUME,"Low_DO_Max_mg_L":LOW_DO,"Operation_Key_Round_Digits":ROUND_DIGITS,"Use_Confirmed_Stage_ID":args.use_stage_id,"IQR_Multiplier":IQR_MULTIPLIER,"IQR_Action":"flag_only","IQR_Quantile_Interpolation":"linear","Max_Calendar_Lag_Days":MAX_LAG,"Min_Correlation_Pairs":MIN_CORR_PAIRS,"PACF_Method":"ywm; longest continuous interval and other intervals >=62 days; lag capped below n/2","Transition_Windows_days":TRANSITION_WINDOWS,"Missing_Tokens":sorted(MISSING_TOKENS),"Target_Imputation":False,"Influent_Imputation":False,"Drop_Records":False,"Figures_Enabled":not args.no_figures,"Figure_Format":FIGURE_FORMAT,"Figure_DPI":FIGURE_DPI,"Figure_Background":FIGURE_BACKGROUND,"Risk_Labels":RISK_COLS,"First_Block_Change_Known":False,"Reference_Note":"工程参考浓度，不等于法规日均排放判定；氨氮统一采用5 mg/L"}


def write_workbook(path,tables):
    with pd.ExcelWriter(path,engine="xlsxwriter",datetime_format="yyyy-mm-dd",date_format="yyyy-mm-dd",engine_kwargs={"options":{"strings_to_formulas":False,"strings_to_urls":False}}) as writer:
        book=writer.book;head=book.add_format({"bold":True,"bg_color":"#DCE7F1","font_color":"#20384F","text_wrap":True,"valign":"vcenter","border":1});number=book.add_format({"num_format":"0.######"})
        for name,df in tables:
            df.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes(1,1);ws.set_row(0,30)
            for j,c in enumerate(df.columns):
                ws.write(0,j,str(c),head);sample=df[c].dropna().astype(str).head(100);width=min(48,max(13,max([len(str(c))]+[len(v) for v in sample])+2))
                if pd.api.types.is_datetime64_any_dtype(df[c]):width=max(14,width)
                ws.set_column(j,j,width,number if pd.api.types.is_float_dtype(df[c]) else None)
            if len(df.columns):ws.autofilter(0,0,len(df),len(df.columns)-1)


def matrix_table(m):return m.rename_axis("Variable").reset_index()


def run(args):
    versions = STARTUP_VERSIONS if STARTUP_VERSIONS is not None else check_dependencies()
    source=Path(args.input).expanduser().resolve();output=Path(args.output_dir).expanduser().resolve()
    if not source.is_file():raise FileNotFoundError(f"原始数据文件不存在：{source}")
    if source in {output/WORKBOOK_NAME,output/MANIFEST_NAME}:raise ValueError("禁止覆盖原始数据文件。")
    output.mkdir(parents=True,exist_ok=True);source_hash=sha256_file(source);config=config_dict(args)
    fingerprint=hashlib.sha256(json.dumps(config,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    LOG.info("[1/8] 读取及身份核查：%s",source);raw,base=read_source(source,args.sheet)
    LOG.info("[2/8] 固定物理边界清洗和IQR审计");clean,raw_num,original_missing,fmt,fixed,iqr,audit,issues,iqr_table=clean_and_audit(base);calendar=calendar_frame(clean)
    LOG.info("[3/8] 缺失、描述性统计、参考限值");missing,gaps,patterns=missing_analysis(clean,original_missing,fmt,fixed,calendar);raw_stats,clean_stats=descriptive(raw_num),descriptive(clean);ref=reference_stats(clean);monthly=monthly_tp(clean)
    LOG.info("[4/8] Pearson/Spearman 与日历ACF/PACF");pear,spear,pair_n=correlations(clean);acf,pacf_df,intervals=temporal_analysis(calendar)
    LOG.info("[5/8] 工况区段、低DO、过渡期");clean,blocks,combos,levels,low=operation_analysis(clean,args.use_stage_id)
    gap_dates=calendar.index.difference(pd.DatetimeIndex(clean[DATE]));date_gaps=pd.DataFrame({"Absent_Date":gap_dates})
    sequence_gaps=clean.loc[clean[ID].diff().gt(1),[ID,DATE]].copy();sequence_gaps["Previous_ID"]=clean[ID].shift().loc[sequence_gaps.index].astype(int);sequence_gaps["Missing_ID_Count"]=sequence_gaps[ID]-sequence_gaps.Previous_ID-1
    LOG.info("[6/8] 结果核查");checks=verify(raw,clean,raw_num,original_missing,fmt,fixed,iqr,audit,missing,ref,blocks,combos,pear,spear,pair_n,acf,pacf_df,calendar,source_hash,sha256_file(source))
    settings={**config,"Input_File":str(source),"Input_SHA256":source_hash,"Output_Directory":str(output),"Config_Fingerprint":fingerprint,"Script_SHA256":sha256_file(Path(__file__)),"N_records":len(clean),"N_raw_columns":len(raw.columns),"Date_Start":str(clean[DATE].min().date()),"Date_End":str(clean[DATE].max().date()),"Calendar_Days":len(calendar),"Absent_Date_N":len(gap_dates),"Original_Row_Order_Changed":bool(not base.Source_Excel_Row.is_monotonic_increasing),"Dependency_Versions":versions,"Operation_Block_N":len(blocks),"Operation_Combination_N":len(combos),"Warnings":"单位依据研究记录，程序不能独立验证仪器校准或检测可获得时间。Stage_ID默认不自动认定为已确认实验阶段。"}
    settings_df=pd.DataFrame([{"Setting":k,"Value":json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple,bool)) else v} for k,v in settings.items()])
    tables=[("01_运行设置",settings_df),("02_变量字典",dictionary(raw,clean)),("03_原始数据",raw),(CLEAN_SHEET,clean),("05_逐单元格审计",audit),("06_异常与一致性核查",issues),("07_IQR统计审计",iqr_table),("08_缺失情况汇总",missing),("09_连续缺失区段",gaps),("10_原始描述性统计",raw_stats),("11_清洗后描述性统计",clean_stats),("12_参考限值统计",ref),("13_月度TP统计",monthly),("14_Pearson相关矩阵",matrix_table(pear)),("15_Spearman相关矩阵",matrix_table(spear)),("16_相关有效样本数",matrix_table(pair_n)),("17_ACF结果",acf),("18_PACF结果",pacf_df),("19_连续观测区段",intervals),("20_运行水平频次",levels),("21_连续工况区段",blocks),("22_历史运行组合",combos),("23_低DO工况统计",low),("24_方法与结果核查",checks),("25_缺失模式",patterns),("26_缺失日期",date_gaps),("27_样本序号断点",sequence_gaps)]
    LOG.info("[7/8] 写入合并工作簿及图件")
    with tempfile.TemporaryDirectory(prefix=".audit_tmp_",dir=output) as tmp:
        stage=Path(tmp);book_path=stage/WORKBOOK_NAME;write_workbook(book_path,tables)
        readback=pd.read_excel(book_path,sheet_name=CLEAN_SHEET,engine="openpyxl")
        if list(readback.columns)!=list(clean.columns) or len(readback)!=len(clean) or not np.array_equal(readback[ID].to_numpy(),clean[ID].to_numpy()) or not pd.to_datetime(readback[DATE]).equals(clean[DATE]):raise RuntimeError("Excel写出读回核查失败（表头/样本身份）。")
        for c in VARIABLES+list(RISK_COLS.values())+["Operation_Valid","Low_DO_Flag","Days_Since_Operation_Change"]+[f"Transition_{k}d" for k in TRANSITION_WINDOWS]:
            if not np.allclose(pd.to_numeric(readback[c],errors="coerce").to_numpy(dtype=float,na_value=np.nan),pd.to_numeric(clean[c],errors="coerce").to_numpy(dtype=float,na_value=np.nan),rtol=1e-12,atol=1e-12,equal_nan=True):raise RuntimeError(f"Excel写出读回核查失败：{c}")
        for c in ("Operation_Block_ID","Operation_Combination_ID"):
            if not readback[c].fillna("").astype(str).equals(clean[c].fillna("").astype(str)):raise RuntimeError(f"Excel写出读回核查失败：{c}")
        if not args.no_figures:draw_figures(clean,calendar,pear,spear,acf,pacf_df,blocks,monthly,stage/"figures")
        if sha256_file(source)!=source_hash:raise RuntimeError("运行期间原始文件发生变化，拒绝发布。")
        workbook_hash=sha256_file(book_path)
        manifest={"Run_Status":"SUCCESS","Script_Version":VERSION,"Script_SHA256":settings["Script_SHA256"],"Run_UTC":datetime.now(timezone.utc).isoformat(),"Raw_Data_File":str(source),"Raw_Data_SHA256":source_hash,"Input_Sheet":args.sheet,"Config_Fingerprint":fingerprint,"Config":config,"Output_Workbook":str(output/WORKBOOK_NAME),"Workbook_SHA256":workbook_hash,"Clean_Data_SHA256":workbook_hash,"Clean_Data_Hash_Scope":"整个Excel文件字节，非单个sheet","Clean_Data_Sheet":CLEAN_SHEET,"Sample_Count":len(clean),"Date_Range":[settings["Date_Start"],settings["Date_End"]],"Calendar_Days":len(calendar),"Absent_Date_N":len(gap_dates),"Feature_Definitions":{"raw_inputs":RAW_INPUTS,"targets":EFF,"tracking":[ID,DATE,"Stage_ID","Operation_Block_ID","Operation_Combination_ID"]},"Operation_Valid_Count":int(clean.Operation_Valid.sum()),"Operation_Block_Count":len(blocks),"Operation_Combination_Count":len(combos),"Missing_Counts":{c:int(clean[c].isna().sum()) for c in VARIABLES},"Reference_Counts":ref[["Target","N_valid","Within_N","Exceed_N"]].to_dict("records"),"Dependency_Versions":versions,"Check_Count":len(checks),"Readback_Verified":True,"Figures":[{"file":f"figures/{f}","SHA256":sha256_file(stage/"figures"/f)} for f in FIGURES] if not args.no_figures else []}
        (stage/MANIFEST_NAME).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        LOG.info("[8/8] 发布正式结果（manifest最后提交）")
        # 不读取或删除历史输出；发布期间以非SUCCESS清单标记尚未完成的提交。
        # 即使提交中断，也不会留下指向部分新文件的SUCCESS清单。
        pending = stage / "manifest_pending.json"
        pending.write_text(json.dumps({"Run_Status":"PUBLISHING","Script_Version":VERSION,
                                       "Run_UTC":datetime.now(timezone.utc).isoformat()},
                                      ensure_ascii=False,indent=2),encoding="utf-8")
        os.replace(pending,output/MANIFEST_NAME)
        os.replace(book_path,output/WORKBOOK_NAME)
        if not args.no_figures:
            (output/"figures").mkdir(exist_ok=True)
            for f in FIGURES:os.replace(stage/"figures"/f,output/"figures"/f)
        os.replace(stage/MANIFEST_NAME,output/MANIFEST_NAME)
    LOG.info("完成：%d条记录，%d个连续工况区段，%d种有效工况；%d项核查通过。",len(clean),len(blocks),len(combos),len(checks));LOG.info("Excel：%s",output/WORKBOOK_NAME);LOG.info("清单：%s",output/MANIFEST_NAME);LOG.info("出水参考统计：\n%s",ref[["Target","N_valid","Within_N","Exceed_N"]].to_string(index=False))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",type=Path,default=INPUT_FILE,help="原始数据Excel路径");parser.add_argument("--output-dir",type=Path,default=OUTPUT_DIR,help="01阶段输出目录");parser.add_argument("--sheet",default="Sheet1",help="原始工作表");parser.add_argument("--no-figures",action="store_true",help="只输出Excel和JSON");parser.add_argument("--use-stage-id",action="store_true",help="已核实Stage_ID后，将其作为额外区段划分条件")
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",datefmt="%H:%M:%S",stream=sys.stdout)
    try:run(args)
    except Exception:
        LOG.exception("运行失败；本次未完成正式结果发布。请检查上述错误后从原始数据重新运行，不使用历史输出。")
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
