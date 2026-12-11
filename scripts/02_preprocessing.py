# -*- coding: utf-8 -*-
"""A²/O 修订实验 02：动态样本、开发期插补比较及统一预处理接口。

直接运行：python 02_preprocessing.py
依赖：numpy pandas openpyxl xlsxwriter matplotlib scikit-learn
默认输入：outputs/01_data_audit/（已验收的 Excel + audit_manifest.json）
默认输出：outputs/02_preprocessing/（一个 Excel、一个 JSON、figures/*.png）
每次从 01 正式基础表重新计算；不读取本阶段旧结果，不自动删除旧文件。
不插补出水，不输出全期统一插补/标准化训练矩阵，不训练预测模型。
开发期遮蔽实验为回顾性恢复比较，不等于实时预测评价。

供后续脚本导入的公共接口（导入不会运行主程序）：
  load_prepared_data(output_dir=OUTPUT_DIR) -> (tables_by_target, manifest)
  get_feature_columns(target, feature_group) -> list[str]
  make_time_windows(calendar_days, train_end=None) -> list[dict]
  get_baseline_predictions(frame, target) -> DataFrame
  fit_split_preprocessor(train, target, feature_group, strategy=...) -> dict
  transform_split_data(frame, state, training=False) -> dict
  prepare_split(train, validation, target, feature_group, strategy=...) -> dict
  construct_mechanism_features(frame) -> DataFrame (返回复制表)
state 为普通字典，含 scaler、训练中位数、列顺序和训练身份，便于 joblib 保存。
transform_split_data 返回 X（标准化 DataFrame）、X_unscaled、audit、imputation_summary。
对训练集必须 training=True；推理、验证、PDP 扰动均使用默认 training=False。
prepare_split 额外核查训练末日早于验证首日，返回 X_train/X_valid、y_train/y_valid、
未标准化矩阵、预处理 state、逐样本插补记录及汇总；不拟合预测模型。
以日期作为历史测量可获得性代理；无实验室结果出具时间，不能证明真实提前预警。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

REQUIRED_PACKAGES = {"numpy": "numpy", "pandas": "pandas", "openpyxl": "openpyxl",
                     "xlsxwriter": "xlsxwriter", "matplotlib": "matplotlib", "scikit-learn": "sklearn"}


def check_dependencies():
    versions, errors = {}, []
    for package, module in REQUIRED_PACKAGES.items():
        try:
            versions[package] = version(package)
            import_module(module)
        except Exception as exc:
            errors.append((package, str(exc)))
    if errors:
        names = " ".join(x[0] for x in errors)
        raise RuntimeError("依赖缺失或无法导入：\n" + "\n".join(f"{p}: {e}" for p, e in errors)
                           + f'\n当前解释器：{sys.executable}\n请检查："{sys.executable}" -m pip install {names}')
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
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from openpyxl import load_workbook

VERSION = "A2O_02_preprocessing_v1.0.0"
INTERFACE_VERSION = "A2O_preprocessing_interface_v1"
PROJECT_ROOT = Path(r"D:\tools\pythonxiangmu\A2Ochushuiyuce")
INPUT_DIR = PROJECT_ROOT / "outputs" / "01_data_audit"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "02_preprocessing"
INPUT_WORKBOOK = "A2O_数据审计与工况分析结果.xlsx"
INPUT_MANIFEST = "audit_manifest.json"
INPUT_SHEET = "04_物理清洗数据"
WORKBOOK_NAME = "A2O_动态数据与特征构建结果.xlsx"
MANIFEST_NAME = "preprocessing_manifest.json"
ID, DATE, DAY = "样本序号", "Date", "Calendar_Day"
INF = ["Inf.TP", "Inf.COD", "Inf.NH4+-N", "Inf.TN"]
TARGETS = ["eff.TP", "eff.TN", "eff.NH4+-N", "eff.COD"]
EFF = TARGETS
TARGET_SHORT = dict(zip(TARGETS, ["TP", "TN", "NH4", "COD"]))
DYNAMIC_SHEETS = dict(zip(TARGETS, ["04_TP动态基础表", "05_TN动态基础表", "06_NH4动态基础表", "07_COD动态基础表"]))
RAW_INPUTS = ["Aerobic_DO", "Anaerobic_Feed_Fraction", *INF, "HRT", "Anaerobic_Volume_Fraction", "Anoxic_Volume_Fraction"]
OP = [c for c in RAW_INPUTS if c not in INF]
MECH = ["Anaerobic_HRT", "Anoxic_HRT", "Aerobic_HRT", "C_N_ratio", "N_P_ratio",
        "COD_volumetric_load", "TN_volumetric_load", "NH4_N_volumetric_load", "TP_volumetric_load"]
FEATURE_GROUPS = ["F0", "F1", "F2", "F3", "H-only"]
GROUP_SIZES = dict(zip(FEATURE_GROUPS, [9, 18, 12, 21, 3]))
LIMITS = dict(zip(TARGETS, [0.5, 15.0, 5.0, 50.0]))
EPS = 1e-6
NEAR_ZERO_VAR = 1e-12  # 仅描述性标记，不删列
MAX_GAP = 7
MASTER_SEED = 20260620
REPEATS = 30
MASK_FRACTION = .10
BLOCK_MIN, BLOCK_MAX = 3, 7
KNN_K = 5
SCENARIOS = ["Random_Cell", "Contiguous_Block", "Whole_Row"]
METHODS = ["Mean", "KNN", "Linear"]
MAIN_STRATEGY = "linear_median"
SENSITIVITY_STRATEGY = "median_only"
FIGURE_DPI = 600
FIGURES = ["dynamic_sample_retention.png", "history_age_distribution.png", "imputation_comparison.png",
           "imputation_distribution.png", "feature_correlation_pearson.png", "feature_correlation_spearman.png"]
LOG = logging.getLogger("A2O.preprocessing")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def same_numeric(a, b, tol=1e-12):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=tol, equal_nan=True)


def history_columns(target):
    require(target in TARGETS, f"未知目标：{target}")
    return [f"{target}_lag1", f"{target}_lag2", f"{target}_roll3"]


def get_feature_columns(target, feature_group):
    h = history_columns(target)
    groups = {"F0": RAW_INPUTS, "F1": RAW_INPUTS + MECH, "F2": RAW_INPUTS + h,
              "F3": RAW_INPUTS + MECH + h, "H-only": h,
              # 专供 10 单变量 Logistic 基线，不计入五个主特征组或120个结构组合。
              "Inf.TP-only": ["Inf.TP"]}
    require(feature_group in groups, f"未知特征组：{feature_group}")
    require(feature_group != "Inf.TP-only" or target == "eff.TP", "Inf.TP-only 仅用于 TP 分类基线")
    return list(groups[feature_group])


def validate_identity(frame):
    require(ID in frame and DATE in frame, "缺少样本身份字段")
    ids = pd.to_numeric(frame[ID], errors="raise").to_numpy(dtype=float)
    require(np.isfinite(ids).all() and (ids == np.floor(ids)).all() and (ids > 0).all(), "样本序号必须为正整数")
    dates = pd.to_datetime(frame[DATE], errors="raise")
    require(dates.notna().all() and dates.eq(dates.dt.normalize()).all(), "日期缺失或不是日尺度日期")
    require(not frame[ID].duplicated().any() and not dates.duplicated().any(), "样本序号或日期重复")
    require(dates.is_monotonic_increasing and pd.Series(ids).is_monotonic_increasing, "样本序号/日期未按同一时间顺序排列")


def valid_operation(frame):
    p = frame[OP].to_numpy(dtype=float)
    d, feed, h, ana, anox = [frame[c].to_numpy(dtype=float) for c in OP]
    return np.isfinite(p).all(axis=1) & (d >= 0) & (d <= 5) & (h > 0) & (feed >= 0) & (feed <= 1) & (ana >= 0) & (ana <= 1) & (anox >= 0) & (anox <= 1) & ((ana + anox) < 1)


def load_audited_data(input_dir=INPUT_DIR):
    input_dir = Path(input_dir).resolve()
    book, mf = input_dir / INPUT_WORKBOOK, input_dir / INPUT_MANIFEST
    require(book.is_file() and mf.is_file(), f"01正式结果不完整：{input_dir}")
    mh = sha256_file(mf)
    m = json.loads(mf.read_text(encoding="utf-8"))
    bh = sha256_file(book)
    require(m.get("Run_Status") == "SUCCESS" and m.get("Readback_Verified") is True, "01尚未成功发布或未通过读回核查")
    require(m.get("Workbook_SHA256") == bh == m.get("Clean_Data_SHA256"), "01工作簿SHA256不匹配")
    require(m.get("Clean_Data_Sheet") == INPUT_SHEET, "01清洗表接口不匹配")
    require(fingerprint(m["Config"]) == m["Config_Fingerprint"], "01配置指纹不匹配")
    require(m["Feature_Definitions"]["raw_inputs"] == RAW_INPUTS and m["Feature_Definitions"]["targets"] == TARGETS, "01特征/目标定义与02不兼容")
    require(m["Config"]["Reference_Limits_mg_L"] == LIMITS, "01参考限值与02不兼容")
    require(not m["Config"]["Target_Imputation"] and not m["Config"]["Influent_Imputation"] and not m["Config"]["Drop_Records"], "01不应插补或删除记录")
    d = pd.read_excel(book, sheet_name=INPUT_SHEET, engine="openpyxl")
    required = [ID, DATE, *RAW_INPUTS, *TARGETS, "Operation_Valid", "Operation_Block_ID", "Operation_Combination_ID",
                "Operation_Change_Known", "Days_Since_Operation_Change", "Days_In_Operation_Block", "Low_DO_Flag",
                *[f"Transition_{n}d" for n in [3, 7, 14]], *[f"{t}_Exceedance" for t in TARGETS]]
    require(not (set(required) - set(d.columns)), f"01基础表缺少字段：{set(required)-set(d.columns)}")
    require(len(d) == m["Sample_Count"] and len(d) > 0, "01样本数量不一致")
    d[DATE] = pd.to_datetime(d[DATE], errors="raise")
    validate_identity(d)
    d[ID] = d[ID].astype(int)
    for c in RAW_INPUTS + TARGETS:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(float)
        require(not np.isinf(d[c]).any(), f"01数据含无限值：{c}")
        require(int(d[c].isna().sum()) == m["Missing_Counts"][c], f"01缺失数不匹配：{c}")
    require(d.Operation_Valid.isin([0, 1]).all(), "运行有效性标记不是0/1")
    require(np.array_equal(d.Operation_Valid.to_numpy(dtype=bool), valid_operation(d)), "运行有效性标记与实际参数不一致")
    require(int(d.Operation_Valid.sum()) == m["Operation_Valid_Count"], "运行有效记录数不匹配")
    require(d.Operation_Block_ID.nunique() == m["Operation_Block_Count"] and d.Operation_Combination_ID.nunique() == m["Operation_Combination_Count"], "工况编号计数不匹配")
    for t in TARGETS:
        expected = np.where(d[t].notna(), (d[t] > LIMITS[t]).astype(float), np.nan)
        require(same_numeric(d[f"{t}_Exceedance"], expected), f"01实测风险标签不一致：{t}")
    date_range = [str(d[DATE].iloc[0].date()), str(d[DATE].iloc[-1].date())]
    require(date_range == m["Date_Range"], "01日期范围不匹配")
    d[DAY] = (d[DATE] - d[DATE].iloc[0]).dt.days + 1
    require(int(d[DAY].max()) == m["Calendar_Days"] and int(d[DAY].max())-len(d) == m["Absent_Date_N"], "01日历轴长度不匹配")
    require(sha256_file(book) == bh and sha256_file(mf) == mh, "读取期间01结果变化")
    return d, m, {"workbook": book, "manifest": mf, "workbook_sha256": bh, "manifest_sha256": mh}


# ======================== 样本与历史来源 ========================
def build_target_history(base, target):
    """在完整日历记录上构造历史；先移位，再更新当前有效目标。"""
    require(target in TARGETS, f"未知目标：{target}")
    validate_identity(base)
    d = base.copy().reset_index(drop=True)
    y = d[target].to_numpy(dtype=float)
    ids, dates = d[ID].to_numpy(), d[DATE].to_numpy(dtype="datetime64[ns]")
    prior = []
    source_pos = np.full((len(d), 3), -1, dtype=int)
    for i, yi in enumerate(y):
        for j, p in enumerate(reversed(prior[-3:])):
            source_pos[i, j] = p
        if np.isfinite(yi):
            prior.append(i)
    for j in range(3):
        p = source_pos[:, j]
        available = p >= 0
        safe = np.maximum(p, 0)
        k = j + 1
        d[f"Lag{k}_Source_ID"] = np.where(available, ids[safe], np.nan)
        d[f"Lag{k}_Source_Date"] = pd.to_datetime(np.where(available, dates[safe], np.datetime64("NaT", "ns")))
        d[f"Lag{k}_Age_Days"] = (d[DATE] - d[f"Lag{k}_Source_Date"]).dt.days
        d[f"Lag{k}_Source_Value"] = np.where(available, y[safe], np.nan)
    h = history_columns(target)
    d[h[0]] = d["Lag1_Source_Value"]
    d[h[1]] = d["Lag2_Source_Value"]
    d[h[2]] = d[[f"Lag{k}_Source_Value" for k in [1, 2, 3]]].mean(axis=1, skipna=False)
    d["History_Complete"] = (source_pos >= 0).all(axis=1).astype(int)
    return d


def build_dynamic_table(base, target):
    d = build_target_history(base, target)
    y_ok = d[target].notna()
    h_ok = d.History_Complete.eq(1)
    o_ok = d.Operation_Valid.eq(1)
    # 排除原因采用互斥优先级，避免重复计数。
    reason = np.select([~y_ok, ~h_ok, ~o_ok], ["Target_Missing", "History_Incomplete", "Operation_Invalid"], default="Retained")
    d["Sample_Eligible"] = (y_ok & h_ok & o_ok).astype(int)
    d["Eligibility_Reason"] = reason
    retained = d.loc[d.Sample_Eligible.eq(1)].copy().reset_index(drop=True)
    cols = [ID, DATE, DAY, "Operation_Valid", "Operation_Block_ID", target, "History_Complete", "Sample_Eligible", "Eligibility_Reason"]
    q = d[cols].copy().rename(columns={target: "Observed"})
    q.insert(0, "Target", target)
    q["Target_Valid"] = y_ok.astype(int)
    q["Influent_Missing_N"] = d[INF].isna().sum(axis=1)
    source_cols = [ID, DATE, DAY, "Sample_Eligible", "Eligibility_Reason", "History_Complete", *history_columns(target)]
    source_cols += [f"Lag{k}_{suffix}" for k in [1, 2, 3] for suffix in ["Source_ID", "Source_Date", "Source_Value", "Age_Days"]]
    history = d[source_cols].copy().rename(columns=dict(zip(history_columns(target), ["lag1", "lag2", "roll3"])))
    history.insert(0, "Target", target)
    return retained, q, history


def get_baseline_predictions(frame, target):
    h = history_columns(target)
    return pd.DataFrame({ID: frame[ID].to_numpy(), DATE: frame[DATE].to_numpy(),
                         "Lag1_Predicted": frame[h[0]].to_numpy(), "Roll3_Predicted": frame[h[2]].to_numpy()}, index=frame.index)


def make_time_windows(calendar_days, train_end=None):
    """使用原始日历位置，整数运算避免浮点 floor 误差。
    train_end=None -> 五个外层；指定 train_end -> 该训练前缀内三个内层。
    """
    n = int(calendar_days)
    if train_end is None:
        # 对本研究696日序列，明确列出的五折日历边界优先于近似比例描述。
        # 0.8*696向下取整为556，与方案列出的557不同；这里锁定557。
        cuts = [348, 417, 487, 557, 626, 696] if n == 696 else [n*k//10 for k in range(5, 11)]
    else:
        l = int(train_end)
        require(0 < l <= n, "内层训练前缀超出原始日历范围")
        cuts = [l//2, 2*l//3, 5*l//6, l]
    require(cuts[0] >= 1 and all(a < b for a, b in zip(cuts, cuts[1:])), "时间窗口过短")
    return [{"Fold": i+1, "Train_Start": 1, "Train_End": a, "Test_Start": a+1, "Test_End": b}
            for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]


def window_frames(frame, window):
    return (frame.loc[frame[DAY].between(window["Train_Start"], window["Train_End"])].copy().reset_index(drop=True),
            frame.loc[frame[DAY].between(window["Test_Start"], window["Test_End"])].copy().reset_index(drop=True))


# ======================== 公共预处理接口 ========================
def construct_mechanism_features(frame):
    d = frame.copy()
    h = d["HRT"]
    ana, anox = d["Anaerobic_Volume_Fraction"], d["Anoxic_Volume_Fraction"]
    d["Anaerobic_HRT"] = h*ana
    d["Anoxic_HRT"] = h*anox
    d["Aerobic_HRT"] = h*(1-ana-anox)
    d["C_N_ratio"] = d["Inf.COD"]/(d["Inf.TN"]+EPS)
    d["N_P_ratio"] = d["Inf.TN"]/(d["Inf.TP"]+EPS)
    for c, name in zip(["Inf.COD", "Inf.TN", "Inf.NH4+-N", "Inf.TP"], MECH[5:]):
        d[name] = d[c]/(h+EPS)
    return d


def linear_imputation(values, positions, fallback=None, strategy=MAIN_STRATEGY):
    """只用本次传入的原始有效端点。一次计算，不以新插补值作为端点。"""
    a = np.asarray(values, dtype=float).copy()
    p = np.asarray(positions, dtype=float)
    require(a.ndim == 1 and p.shape == a.shape and np.isfinite(p).all() and (np.diff(p)>0).all(), "线性插值位置必须严格递增")
    require(not np.isinf(a).any(), "插值输入含无穷值")
    require(strategy in [MAIN_STRATEGY, SENSITIVITY_STRATEGY], "未知插补策略")
    valid = np.flatnonzero(np.isfinite(a))
    require(len(valid)>0, "训练变量完全无有效观测，不能插补")
    med = float(np.median(a[valid])) if fallback is None else float(fallback)
    require(np.isfinite(med), "训练中位数无效")
    labels = np.full(len(a), "Observed", dtype=object)
    left_id, right_id = np.full(len(a), np.nan), np.full(len(a), np.nan)
    for i in np.flatnonzero(np.isnan(a)):
        j = np.searchsorted(valid, i)
        if strategy == MAIN_STRATEGY and 0 < j < len(valid):
            l, r = valid[j-1], valid[j]
            if p[r]-p[l]-1 <= MAX_GAP:
                a[i] = a[l] + (p[i]-p[l])/(p[r]-p[l])*(a[r]-a[l])
                labels[i] = "Linear"
                left_id[i], right_id[i] = p[l], p[r]
                continue
        a[i] = med
        labels[i] = "Median_Fallback" if strategy == MAIN_STRATEGY else "Median_Only"
    return a, labels, left_id, right_id


def required_influents(feature_group):
    if feature_group == "H-only":
        return []
    if feature_group == "Inf.TP-only":
        return ["Inf.TP"]
    return list(INF)


def _construct_features(frame, state, training=False):
    target, group = state["target"], state["feature_group"]
    d = frame.copy().reset_index(drop=True)
    needed = required_influents(group)
    require(len(d)>0, "无可用样本")
    require(not (set([ID, DATE, *needed]) - set(d.columns)), "缺少预处理输入字段")
    if group not in ["H-only", "Inf.TP-only"]:
        require(valid_operation(d).all(), "模型输入含无效运行参数")
    if training:
        validate_identity(d)
        require(d[ID].tolist() == state["train_ids"] and [str(x.date()) for x in pd.to_datetime(d[DATE])] == state["train_dates"], "训练预处理只能用于原拟合训练身份")
        require(fingerprint([[None if pd.isna(v) else float(v) for v in d[c]] for c in needed]) == state["train_influent_fingerprint"], "训练进水观测与拟合时不一致")
    audit, sums = [], []
    for c in needed:
        raw = pd.to_numeric(d[c], errors="raise").to_numpy(dtype=float)
        require(not np.isinf(raw).any(), f"进水含无穷值：{c}")
        median = state["medians"][c]
        missing = np.isnan(raw)
        if training:
            a, label, left, right = linear_imputation(raw, d[ID], median, state["strategy"])
        else:
            a = np.where(missing, median, raw)
            label = np.where(missing, "Training_Median", "Observed")
            left = right = np.full(len(a), np.nan)
        d[c] = a
        for i in np.flatnonzero(missing):
            audit.append({ID: d[ID].iloc[i], DATE: d[DATE].iloc[i], "Variable": c, "Imputed_Value": a[i],
                          "Method": label[i], "Left_Source_ID": left[i], "Right_Source_ID": right[i],
                          "Training_Median": median, "Role": "Train" if training else "Transform"})
        sums.append({"Variable": c, "Role": "Train" if training else "Transform", "N": len(d),
                     "Raw_Missing_N": int(missing.sum()), "Linear_N": int((label=="Linear").sum()),
                     "Median_Fallback_N": int((label=="Median_Fallback").sum()), "Median_Only_N": int((label=="Median_Only").sum()),
                     "Training_Median_N": int((label=="Training_Median").sum()), "Training_Median": median})
    if group in ["F1", "F3"]:
        d = construct_mechanism_features(d)
        require(same_numeric(d[MECH[:3]].sum(axis=1), d.HRT), "分区HRT不守恒")
    cols = state["feature_columns"]
    require(set(cols).issubset(d.columns), "缺少模型白名单特征")
    x = d[cols].astype(float)
    require(np.isfinite(x.to_numpy()).all(), f"{target}/{group} 特征含缺失或非有限值")
    audit_cols = [ID, DATE, "Variable", "Imputed_Value", "Method", "Left_Source_ID", "Right_Source_ID", "Training_Median", "Role"]
    sum_cols = ["Variable", "Role", "N", "Raw_Missing_N", "Linear_N", "Median_Fallback_N", "Median_Only_N", "Training_Median_N", "Training_Median"]
    flags = pd.DataFrame({ID: d[ID], DATE: d[DATE], "Imputation_Flag": d[ID].isin([a[ID] for a in audit]).astype(int)})
    return x, pd.DataFrame(audit, columns=audit_cols), pd.DataFrame(sums, columns=sum_cols), flags


def fit_split_preprocessor(train, target, feature_group, strategy=MAIN_STRATEGY):
    """仅接受训练数据。无有效进水观测时显式失败，H-only不读取进水。"""
    require(strategy in [MAIN_STRATEGY, SENSITIVITY_STRATEGY], "未知正式预处理策略")
    require(len(train)>0, "训练集为空")
    validate_identity(train)
    require(target in train and np.isfinite(train[target].to_numpy(dtype=float)).all(), "训练目标含缺失/非有限值")
    cols = get_feature_columns(target, feature_group)
    medians = {}
    needed = required_influents(feature_group)
    for c in needed:
        a = pd.to_numeric(train[c], errors="raise").to_numpy(dtype=float)
        require(not np.isinf(a).any() and np.isfinite(a).any(), f"{target}/{feature_group}: 训练变量 {c} 无有效值或含无穷值")
        medians[c] = float(np.nanmedian(a))
    state = {"interface_version": INTERFACE_VERSION, "target": target, "feature_group": feature_group,
             "feature_columns": cols, "strategy": strategy, "medians": medians,
             "train_ids": train[ID].tolist(), "train_dates": [str(x.date()) for x in pd.to_datetime(train[DATE])],
             "train_influent_fingerprint": fingerprint([[None if pd.isna(v) else float(v) for v in train[c]] for c in needed]),
             "train_start": str(pd.Timestamp(train[DATE].iloc[0]).date()), "train_end": str(pd.Timestamp(train[DATE].iloc[-1]).date())}
    x, _, _, _ = _construct_features(train, state, training=True)
    state["scaler"] = StandardScaler().fit(x)
    state["constant_columns"] = [c for c, v in zip(cols, state["scaler"].var_) if v == 0]
    state["near_zero_variance_columns"] = [c for c, v in zip(cols, state["scaler"].var_) if v <= NEAR_ZERO_VAR]
    require(np.isfinite(state["scaler"].mean_).all() and np.isfinite(state["scaler"].scale_).all() and (state["scaler"].scale_>0).all(), "Scaler参数无效")
    return state


def transform_split_data(frame, state, training=False):
    """验证/推理/响应场景只采用训练中位数，不重新拟合；不强制要求推理目标列。"""
    require(state["interface_version"] == INTERFACE_VERSION, "预处理接口版本不兼容")
    require(state["feature_columns"] == get_feature_columns(state["target"], state["feature_group"]), "模型特征顺序不匹配")
    x, audit, summary, flags = _construct_features(frame, state, training=training)
    z = pd.DataFrame(state["scaler"].transform(x), columns=x.columns, index=x.index)
    require(np.isfinite(z.to_numpy()).all(), "标准化后含非有限值")
    return {"X": z, "X_unscaled": x, "audit": audit, "imputation_summary": summary, "imputation_flags": flags}


def prepare_split(train, validation, target, feature_group, strategy=MAIN_STRATEGY):
    require(len(train)>0 and len(validation)>0, "训练/验证样本为空")
    validate_identity(train)
    validate_identity(validation)
    require(pd.Timestamp(train[DATE].max()) < pd.Timestamp(validation[DATE].min()) and train[ID].max()<validation[ID].min(), "训练/验证时间重叠或顺序错误")
    require(np.isfinite(validation[target].to_numpy(dtype=float)).all(), "验证目标含缺失/非有限值")
    state = fit_split_preprocessor(train, target, feature_group, strategy)
    tr = transform_split_data(train, state, training=True)
    va = transform_split_data(validation, state)
    return {"X_train": tr["X"], "X_valid": va["X"], "y_train": train[target].to_numpy(dtype=float),
            "y_valid": validation[target].to_numpy(dtype=float), "X_train_unscaled": tr["X_unscaled"],
            "X_valid_unscaled": va["X_unscaled"], "feature_columns": state["feature_columns"], "state": state,
            "train_ids": train[ID].tolist(), "valid_ids": validation[ID].tolist(), "train_dates": train[DATE].tolist(), "valid_dates": validation[DATE].tolist(),
            "train_audit": tr["audit"], "valid_audit": va["audit"], "imputation_summary": pd.concat([tr["imputation_summary"], va["imputation_summary"]], ignore_index=True),
            "train_flags": tr["imputation_flags"], "valid_flags": va["imputation_flags"]}


# ======================== 开发期遮蔽与恢复 ========================
def mask_seed(target, scenario, repeat):
    # SeedSequence 的输入均为固定整数，独立于运行顺序、Python hash 及进程数。
    return int(np.random.SeedSequence([MASTER_SEED, TARGETS.index(target), SCENARIOS.index(scenario), repeat]).generate_state(1)[0])


def desired_mask_count(n):
    return max(1, int(np.floor(n*MASK_FRACTION+0.5))) if n else 0


def generate_mask(frame, scenario, seed):
    """块长度为动态基础表连续行数，允许行间跨原始缺测日；保存实际日历跨度。"""
    require(scenario in SCENARIOS, "未知遮蔽情景")
    rng = np.random.default_rng(seed)
    observed = frame[INF].notna().to_numpy()
    mask = np.zeros_like(observed, dtype=bool)
    block_ids = np.zeros_like(observed, dtype=int)
    targets = [desired_mask_count(int(observed[:, j].sum())) for j in range(4)]
    if scenario == "Whole_Row":
        valid = np.flatnonzero(observed.all(axis=1))
        n = desired_mask_count(len(valid))
        require(n>0, "整行遮蔽没有完整行")
        chosen = rng.choice(valid, size=n, replace=False)
        mask[chosen, :] = True
        targets = [n]*4
    elif scenario == "Random_Cell":
        for j, n in enumerate(targets):
            require(n>0, "随机遮蔽没有有效观测")
            mask[rng.choice(np.flatnonzero(observed[:, j]), size=n, replace=False), j] = True
    else:
        for j, n in enumerate(targets):
            require(n>=BLOCK_MIN, "块状遮蔽样本量不足")
            counter, remaining = 0, n
            while remaining >= BLOCK_MIN:
                lengths = [k for k in range(BLOCK_MIN, min(BLOCK_MAX, remaining)+1) if remaining-k==0 or remaining-k>=BLOCK_MIN]
                if not lengths:
                    lengths = list(range(BLOCK_MIN, min(BLOCK_MAX, remaining)+1))
                options = []
                for k in lengths:
                    # 不允许相邻遮蔽块粘连为 >7 行，块内均须原始可观测。
                    free = observed[:, j] & ~mask[:, j]
                    starts = np.flatnonzero(np.convolve(free.astype(int), np.ones(k, dtype=int), mode="valid")==k) if len(free)>=k else []
                    for start in starts:
                        end = start+k
                        if (start>0 and mask[start-1,j]) or (end<len(free) and mask[end,j]):
                            continue
                        options.append((int(start), k))
                if not options:
                    break
                start, k = options[int(rng.integers(len(options)))]
                counter += 1
                mask[start:start+k, j] = True
                block_ids[start:start+k, j] = counter
                remaining -= k
            require(mask[:,j].any(), f"{INF[j]} 无可用连续遮蔽块")
    require((~mask | observed).all(), "遮蔽原始缺失值")
    require((observed & ~mask).sum(axis=0).min()>0, "遮蔽后无可用观测")
    return mask, block_ids, targets


def mean_imputation(masked):
    a = np.array(masked, dtype=float, copy=True)
    missing = np.isnan(a)
    means = np.nanmean(a, axis=0)
    require(np.isfinite(means).all(), "均值插补变量无可用值")
    return np.where(missing, means, a), np.where(missing, "Mean", "Observed")


def knn_imputation(masked):
    a = np.array(masked, dtype=float, copy=True)
    missing = np.isnan(a)
    means = np.nanmean(a, axis=0)
    require(np.isfinite(means).all(), "KNN插补变量无可用值")
    scaler = StandardScaler().fit(a)
    z = scaler.transform(a)
    out = scaler.inverse_transform(KNNImputer(n_neighbors=KNN_K, weights="distance", metric="nan_euclidean").fit_transform(z))
    labels = np.full(a.shape, "Observed", dtype=object)
    # KNNImputer 在无共同可观测维度时本身回退均值；这里显式识别并记录。
    observed = ~missing
    for i, j in np.argwhere(missing):
        donors = observed[:, j]
        has_overlap = (observed[donors] & observed[i]).any(axis=1).any()
        if has_overlap and np.isfinite(out[i,j]):
            labels[i,j] = "KNN"
        else:
            out[i,j] = means[j]
            labels[i,j] = "Mean_Fallback"
    out[observed] = a[observed]  # 不改变原始有效观测
    return out, labels


def descriptive_values(a):
    x = np.asarray(a, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {k: np.nan for k in ["Min", "P5", "Q1", "Median", "Mean", "Q3", "P95", "Max", "SD", "IQR", "Variance"]}
    p5, q1, med, q3, p95 = np.quantile(x, [.05, .25, .5, .75, .95])
    return {"Min": float(x.min()), "P5": p5, "Q1": q1, "Median": med, "Mean": float(x.mean()), "Q3": q3, "P95": p95,
            "Max": float(x.max()), "SD": float(x.std(ddof=1)) if len(x)>1 else np.nan, "IQR": q3-q1,
            "Variance": float(x.var(ddof=1)) if len(x)>1 else np.nan}


def evaluate_imputation(dynamic, dev_end):
    config_rows, mask_rows, recovery, errors, distributions = [], [], [], [], []
    for target, full in dynamic.items():
        frame = full.loc[full[DAY]<=dev_end].reset_index(drop=True)
        require(len(frame)>0, f"初始开发期无样本：{target}")
        original = frame[INF].to_numpy(dtype=float)
        original_valid = np.isfinite(original)
        before = [descriptive_values(original[:, j]) for j in range(4)]
        scales = np.array([s["P95"]-s["P5"] for s in before])
        ids = frame[ID].to_numpy()
        dates = frame[DATE].to_numpy()
        for scenario in SCENARIOS:
            for repeat in range(1, REPEATS+1):
                seed = mask_seed(target, scenario, repeat)
                experiment = f"{TARGET_SHORT[target]}_{scenario}_{repeat:02d}"
                mask, block_ids, requested = generate_mask(frame, scenario, seed)
                masked = original.copy()
                masked[mask] = np.nan
                masked_missing = np.isnan(masked)
                coords = np.argwhere(mask)
                block_info = {}
                for j in range(4):
                    for bid in np.unique(block_ids[:,j]):
                        if bid>0:
                            ix = np.flatnonzero(block_ids[:,j]==bid)
                            block_info[j,bid] = (len(ix), int(ids[ix[0]]), int(ids[ix[-1]]), dates[ix[0]], dates[ix[-1]], int((pd.Timestamp(dates[ix[-1]])-pd.Timestamp(dates[ix[0]])).days)+1)
                counts = mask.sum(axis=0)
                complete_rows = int(original_valid.all(axis=1).sum())
                for j, c in enumerate(INF):
                    denom = complete_rows if scenario=="Whole_Row" else int(original_valid[:,j].sum())
                    config_rows.append({"Experiment_ID": experiment, "Target": target, "Scenario": scenario, "Repeat": repeat, "Seed": seed, "Variable": c,
                                        "Development_N": len(frame), "Development_End_Day": dev_end, "Original_Valid_N": int(original_valid[:,j].sum()),
                                        "Original_Missing_N": int((~original_valid[:,j]).sum()), "Mask_Denominator_N": denom,
                                        "Requested_Mask_N": requested[j], "Actual_Mask_N": int(counts[j]), "Mask_Shortfall_N": int(requested[j]-counts[j]),
                                        "Actual_Mask_Fraction": float(counts[j]/denom), "Scale_P95_P5": scales[j], "Block_N": int(block_ids[:,j].max())})
                for i,j in coords:
                    bid = int(block_ids[i,j]); bi = block_info.get((j,bid), (np.nan, np.nan, np.nan, pd.NaT, pd.NaT, np.nan))
                    mask_rows.append((experiment,target,scenario,repeat,int(ids[i]),dates[i],INF[j],float(original[i,j]),bid if bid else np.nan,*bi))
                for method in METHODS:
                    left = np.full(original.shape,np.nan); right = left.copy()
                    if method == "Mean":
                        filled, labels = mean_imputation(masked)
                    elif method == "KNN":
                        filled, labels = knn_imputation(masked)
                    else:
                        filled = masked.copy(); labels = np.full(masked.shape,"Observed",dtype=object)
                        for j in range(4):
                            filled[:,j], labels[:,j], left[:,j], right[:,j] = linear_imputation(masked[:,j], ids)
                    require(filled.shape == original.shape and np.isfinite(filled).all(), f"恢复失败：{experiment}/{method}")
                    require(np.array_equal(filled[~masked_missing], masked[~masked_missing]), "插补改变未遮蔽有效值")
                    for i,j in coords:
                        actual, pred = float(original[i,j]), float(filled[i,j]); err = pred-actual
                        recovery.append((experiment,target,scenario,repeat,method,int(ids[i]),dates[i],INF[j],actual,pred,err,abs(err),err*err,labels[i,j],left[i,j],right[i,j]))
                    for j,c in enumerate(INF):
                        e = filled[mask[:,j],j]-original[mask[:,j],j]
                        n = len(e)
                        rmse = float(np.sqrt(np.mean(e*e))); mae = float(np.abs(e).mean())
                        valid_scale = np.isfinite(scales[j]) and scales[j]>0
                        original_missing = ~original_valid[:,j]
                        fallback = np.isin(labels[:,j], ["Median_Fallback", "Mean_Fallback"])
                        errors.append({"Experiment_ID":experiment,"Target":target,"Scenario":scenario,"Repeat":repeat,"Method":method,"Variable":c,
                                       "Mask_N":n,"Recovered_N":int(np.isfinite(e).sum()),"RMSE":rmse,"MAE":mae,
                                       "Scale_P95_P5":scales[j],"NRMSE":rmse/scales[j] if valid_scale else np.nan,"NMAE":mae/scales[j] if valid_scale else np.nan,
                                       "Artificial_Fallback_N":int((mask[:,j]&fallback).sum()),"Original_Fallback_N":int((original_missing&fallback).sum()),
                                       "Artificial_Linear_N":int((mask[:,j]&(labels[:,j]=="Linear")).sum()),
                                       "Original_Linear_N":int((original_missing&(labels[:,j]=="Linear")).sum()),
                                       "Original_Missing_Recovered_N":int((original_missing&np.isfinite(filled[:,j])).sum()),"Status":"OK" if valid_scale else "Normalization_NA"})
                        post = descriptive_values(filled[:,j])
                        masked_stats = descriptive_values(masked[:,j])
                        row = {"Experiment_ID":experiment,"Target":target,"Scenario":scenario,"Repeat":repeat,"Method":method,"Variable":c,
                               "Original_Valid_N":int(original_valid[:,j].sum()),"Masked_Valid_N":int((~masked_missing[:,j]).sum()),"Filled_N":len(frame)}
                        for k in ["Mean","SD","IQR"]:
                            row.update({f"Original_{k}":before[j][k],f"Masked_{k}":masked_stats[k],f"Filled_{k}":post[k],f"Filled_minus_Original_{k}":post[k]-before[j][k]})
                        distributions.append(row)
            LOG.info("遮蔽比较完成：%s / %s（%d次）", target,scenario,REPEATS)
    mask_cols = ["Experiment_ID","Target","Scenario","Repeat",ID,DATE,"Variable","Observed","Block_ID","Block_Length_Rows","Block_Start_ID","Block_End_ID","Block_Start_Date","Block_End_Date","Block_Calendar_Span_Days"]
    rec_cols = ["Experiment_ID","Target","Scenario","Repeat","Method",ID,DATE,"Variable","Observed","Recovered","Error","Absolute_Error","Squared_Error","Fill_Method","Left_Source_ID","Right_Source_ID"]
    e = pd.DataFrame(errors)
    keys = ["Experiment_ID","Target","Scenario","Repeat","Method"]
    rep = e.groupby(keys,sort=False).agg(Variable_N=("Variable","size"), Evaluable_N=("NRMSE","count"), Mean_NRMSE=("NRMSE","mean"), Mean_NMAE=("NMAE","mean"), Mask_N=("Mask_N","sum"), Recovered_N=("Recovered_N","sum")).reset_index()
    rep.loc[rep.Evaluable_N!=4,["Mean_NRMSE","Mean_NMAE"]] = np.nan
    rep["Composite_Error"] = (rep.Mean_NRMSE+rep.Mean_NMAE)/2
    rep["Status"] = np.where(rep.Evaluable_N.eq(4),"OK","Normalization_NA")
    summaries=[]
    for method in METHODS:
        q=rep.loc[rep.Method.eq(method)]
        scopes=[("Overall","ALL","ALL",q)]
        scopes += [("By_Target",t,"ALL",q.loc[q.Target.eq(t)]) for t in TARGETS]
        scopes += [("By_Scenario","ALL",s,q.loc[q.Scenario.eq(s)]) for s in SCENARIOS]
        scopes += [("By_Target_Scenario",t,s,q.loc[q.Target.eq(t)&q.Scenario.eq(s)]) for t in TARGETS for s in SCENARIOS]
        for scope,t,s,r in scopes:
            # 完整均衡设计下，各重复/目标/场景等权；若存在NA，严格不以部分结果排名。
            complete = r.Composite_Error.notna().all() and len(r)>0
            x=r.Composite_Error.dropna()
            summaries.append({"Scope":scope,"Target":t,"Scenario":s,"Method":method,"Repeat_N":len(r),"Evaluable_N":len(x),
                              "Mean_NRMSE":r.Mean_NRMSE.mean() if complete else np.nan,"Mean_NMAE":r.Mean_NMAE.mean() if complete else np.nan,
                              "Mean_Composite":x.mean() if complete else np.nan,"Median_Composite":x.median() if complete else np.nan,
                              "SD_Composite":x.std(ddof=1) if complete else np.nan,"P2_5":x.quantile(.025) if complete else np.nan,
                              "P97_5":x.quantile(.975) if complete else np.nan})
    summ = pd.DataFrame(summaries)
    summ["Rank"] = summ.groupby(["Scope","Target","Scenario"])["Mean_Composite"].rank(method="min",na_option="keep")
    return pd.DataFrame(config_rows), pd.DataFrame(mask_rows,columns=mask_cols), pd.DataFrame(recovery,columns=rec_cols), e, rep, summ, pd.DataFrame(distributions)

# ======================== 描述性统计与验证预检查 ========================
def summarize_samples(base, dynamic, qualifications):
    rows, ages, missing = [], [], []
    for t, d in dynamic.items():
        q = qualifications.loc[qualifications.Target.eq(t)]
        reasons = q.Eligibility_Reason.value_counts()
        rows.append({"Target":t,"Raw_N":len(base),"Target_Valid_N":int(base[t].notna().sum()),
                     "Target_Missing_N":int(reasons.get("Target_Missing",0)),"History_Incomplete_N":int(reasons.get("History_Incomplete",0)),
                     "Operation_Invalid_Excluded_N":int(reasons.get("Operation_Invalid",0)),"Dynamic_N":len(d),"Retention_Rate":len(d)/len(base),
                     "First_Date":d[DATE].min(),"Last_Date":d[DATE].max(),"First_ID":d[ID].min(),"Last_ID":d[ID].max(),
                     "Within_Reference_N":int(d[t].le(LIMITS[t]).sum()),"Exceedance_N":int(d[t].gt(LIMITS[t]).sum()),
                     "Common_Feature_Groups":"F0,F1,F2,F3,H-only,lag1,roll3"})
        for k in [1,2,3]:
            col=f"Lag{k}_Age_Days";a=d[col]
            for age,n in a.value_counts().sort_index().items():
                ages.append({"Target":t,"Lag":k,"Age_Days":int(age),"N":int(n),"Fraction":n/len(d),
                             "Min_Age":a.min(),"Max_Age":a.max(),"Median_Age":a.median(),"Mean_Age":a.mean(),"Older_Than_Nominal_N":int(a.gt(k).sum())})
        for scope, f in [("All_Dynamic",d),("Initial_Development",d.loc[d[DAY]<=int(base[DAY].max())//2]),
                         ("Outer_Test_Union",d.loc[d[DAY]>int(base[DAY].max())//2])]:
            for c in INF:
                missing.append({"Target":t,"Scope":scope,"Variable":c,"N":len(f),"Missing_N":int(f[c].isna().sum()),
                                "Valid_N":int(f[c].notna().sum()),"Missing_Rate":f[c].isna().mean(),
                                "Any_Influent_Missing_Row_N":int(f[INF].isna().any(axis=1).sum()),"All_Influent_Missing_Row_N":int(f[INF].isna().all(axis=1).sum())})
    return pd.DataFrame(rows),pd.DataFrame(ages),pd.DataFrame(missing)


def feature_dictionary():
    rows=[]
    formulas = ["HRT * Anaerobic_Volume_Fraction","HRT * Anoxic_Volume_Fraction","HRT * (1 - Anaerobic_Volume_Fraction - Anoxic_Volume_Fraction)",
                "Inf.COD / (Inf.TN + 1e-6)","Inf.TN / (Inf.TP + 1e-6)","Inf.COD / (HRT + 1e-6)","Inf.TN / (HRT + 1e-6)","Inf.NH4+-N / (HRT + 1e-6)","Inf.TP / (HRT + 1e-6)"]
    units = ["h"]*3+["dimensionless"]*2+["mg/(L*h)"]*4
    for c in RAW_INPUTS:
        role="Influent" if c in INF else "Structure" if "Volume_Fraction" in c else "Operation"
        unit="mg/L" if c in INF or c=="Aerobic_DO" else "h" if c=="HRT" else "fraction"
        rows.append({"Target":"ALL","Feature":c,"Category":role,"Formula_or_Definition":"01清洗后的原始观测", "Unit":unit,"Input_Eligible":1,"Note":"进水折内插补；运行/结构不插补"})
    for c,f,u in zip(MECH,formulas,units):
        rows.append({"Target":"ALL","Feature":c,"Category":"Mechanism","Formula_or_Definition":f,"Unit":u,"Input_Eligible":1,"Note":"正式建模在折内插补后重算；名义分区HRT"})
    for t in TARGETS:
        for c,definition in zip(history_columns(t),["最近1次有效实测出水","最近2次有效实测出水","最近3次有效实测出水均值"]):
            rows.append({"Target":t,"Feature":c,"Category":"History","Formula_or_Definition":definition,"Unit":"mg/L","Input_Eligible":1,"Note":"仅目标自身先前有效观测，非固定日历滞后"})
        rows.append({"Target":t,"Feature":t,"Category":"Target","Formula_or_Definition":"当前有效实测出水","Unit":"mg/L","Input_Eligible":0,"Note":"仅目标标签，禁止输入"})
    for c in [ID,DATE,DAY,"Stage_ID","Operation_Block_ID","Operation_Combination_ID","Q_L_h","Q_L_d","Aerobic_Volume_Fraction","Anoxic_Feed_Fraction","Lag1_Source_ID","Lag2_Source_ID","Lag3_Source_ID","Lag3_Source_Value","Low_DO_Flag","eff.TP_Exceedance"]:
        rows.append({"Target":"ALL","Feature":c,"Category":"Tracking_or_Auxiliary","Formula_or_Definition":"追踪/质量审计/工程辅助或风险标签","Unit":"see audit","Input_Eligible":0,"Note":"不在模型特征白名单内"})
    groups=[]
    for t in TARGETS:
        for g in FEATURE_GROUPS + (["Inf.TP-only"] if t=="eff.TP" else []):
            cs=get_feature_columns(t,g)
            for j,c in enumerate(cs,1):
                groups.append({"Target":t,"Feature_Group":g,"Feature_Order":j,"Feature":c,"Feature_N":len(cs),
                               "Main_Regression_Group":int(g in FEATURE_GROUPS),"Category":"Raw" if c in RAW_INPUTS else "Mechanism" if c in MECH else "History"})
    return pd.DataFrame(rows),pd.DataFrame(groups)


def feature_statistics(dynamic):
    stats, correlations, matrices = [], [], {}
    for t,d in dynamic.items():
        x = construct_mechanism_features(d)
        cols = RAW_INPUTS+MECH+history_columns(t)+[t]
        x=x[cols].astype(float)
        require(not np.isinf(x.to_numpy()).any(), "描述性机理特征存在无穷值")
        require(same_numeric(x[MECH[:3]].sum(axis=1),x.HRT), "描述性分区HRT不守恒")
        for c in cols:
            s=descriptive_values(x[c]); v=s["Variance"]
            stats.append({"Target":t,"Variable":c,"Scope":"Full_Dynamic_Unimputed_Descriptive_Only","N":len(x),"Valid_N":int(x[c].notna().sum()),
                          "Missing_N":int(x[c].isna().sum()),"Unique_N":int(x[c].nunique()),**s,"Constant_Flag":int(np.isfinite(v) and v==0),
                          "Near_Zero_Variance_Flag":int(np.isfinite(v) and v<=NEAR_ZERO_VAR)})
        present=x.notna().astype(np.int64);n=present.T@present
        for method in ["pearson","spearman"]:
            mat=x.corr(method=method,min_periods=3);matrices[t,method]=mat
            for a in cols:
                for b in cols:
                    correlations.append({"Target":t,"Correlation_Type":method,"Variable_1":a,"Variable_2":b,"Coefficient":mat.loc[a,b],"Pair_N":int(n.loc[a,b]),"Scope":"Full_Dynamic_Unimputed_Descriptive_Only"})
    return pd.DataFrame(stats),pd.DataFrame(correlations),matrices


def time_precheck(base,dynamic):
    n=int(base[DAY].max());origin=pd.Timestamp(base[DATE].iloc[0]);rows=[]
    outer=make_time_windows(n)
    plans=[]
    for w in outer:
        plans.append(("Outer",w["Fold"],0,w))
        for inner in make_time_windows(n,w["Train_End"]):
            plans.append(("Inner",w["Fold"],inner["Fold"],inner))
    for t,d in dynamic.items():
        for scope,o,i,w in plans:
            train,test=window_frames(d,w)
            row={"Target":t,"Window_Type":scope,"Outer_Fold":o,"Inner_Fold":i}
            for role,f,lo,hi in [("Train",train,w["Train_Start"],w["Train_End"]),("Test",test,w["Test_Start"],w["Test_End"])]:
                row.update({f"{role}_Start_Day":lo,f"{role}_End_Day":hi,f"{role}_Start_Date":origin+pd.Timedelta(days=lo-1),f"{role}_End_Date":origin+pd.Timedelta(days=hi-1),
                            f"{role}_N":len(f),f"{role}_First_Observed_Date":f[DATE].min(),f"{role}_Last_Observed_Date":f[DATE].max(),
                            f"{role}_Target_Variance":f[t].var(ddof=1),f"{role}_Within_N":int(f[t].le(LIMITS[t]).sum()),f"{role}_Exceed_N":int(f[t].gt(LIMITS[t]).sum()),
                            f"{role}_Influent_Missing_Cell_N":int(f[INF].isna().sum().sum()),f"{role}_Influent_Missing_Row_N":int(f[INF].isna().any(axis=1).sum())})
            row["Regression_Status"]="OK" if len(train)>=2 and len(test)>=1 else "Insufficient_Samples"
            row["R2_Evaluable"]=int(len(test)>1 and test[t].var(ddof=0)>0)
            row["All_Train_Influent_Available"]=int(train[INF].notna().any(axis=0).all())
            row["TP_Classification_Train_Two_Classes"]=int(row["Train_Within_N"]>0 and row["Train_Exceed_N"]>0) if t=="eff.TP" else np.nan
            row["TP_Classification_Test_Two_Classes"]=int(row["Test_Within_N"]>0 and row["Test_Exceed_N"]>0) if t=="eff.TP" else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ======================== 独立核查 ========================
def verify_results(base,dynamic,qualification,history,samples,mask_config,mask_detail,recovery,errors,reps,summ,groups,time_table):
    checks=[]
    def check(name,condition,detail=""):
        passed=bool(condition);checks.append({"Check":name,"Status":"PASS" if passed else "FAIL","Detail":str(detail)})
        if not passed:raise RuntimeError(f"结果核查失败：{name}；{detail}")
    check("01样本身份与原始日历位置",len(base)==base[ID].nunique()==base[DATE].nunique() and base[DAY].is_monotonic_increasing,len(base))
    check("四目标完整样本资格记录",len(qualification)==4*len(base),len(qualification))
    check("四目标完整历史来源记录",len(history)==4*len(base),len(history))
    base_index=base.set_index(ID)
    for t,d in dynamic.items():
        obs=base.loc[base[t].notna()].copy()
        expected=obs.iloc[3:].loc[lambda x:x.Operation_Valid.eq(1)]
        check(f"{t} 独立样本资格",d[ID].tolist()==expected[ID].tolist(),len(d))
        check(f"{t} 原始观测及缺失保持",same_numeric(d[RAW_INPUTS+TARGETS],base_index.loc[d[ID],RAW_INPUTS+TARGETS]))
        q=history.loc[history.Target.eq(t)].reset_index(drop=True)
        observed_ids=obs[ID].to_numpy();current=base[ID].to_numpy();positions=np.searchsorted(observed_ids,current,side="left")
        ok=True
        for k in [1,2,3]:
            idx=positions-k;valid=idx>=0;expect=np.where(valid,observed_ids[np.maximum(idx,0)],np.nan)
            ok &= same_numeric(q[f"Lag{k}_Source_ID"],expect)
            if valid.any():
                sid=expect[valid].astype(int);ref=base_index.loc[sid]
                ok &= same_numeric(q.loc[valid,f"Lag{k}_Source_Value"],ref[t])
                ok &= np.array_equal(q.loc[valid,f"Lag{k}_Source_Date"].to_numpy(dtype="datetime64[ns]"),ref[DATE].to_numpy(dtype="datetime64[ns]"))
                age=(pd.to_datetime(q.loc[valid,DATE]).reset_index(drop=True)-pd.to_datetime(ref[DATE]).reset_index(drop=True)).dt.days
                ok &= same_numeric(q.loc[valid,f"Lag{k}_Age_Days"],age) and bool((age>0).all())
        check(f"{t} 三个历史来源身份日期数值间隔",ok)
        h=history_columns(t)
        check(f"{t} lag/roll3独立复算",same_numeric(d[h[0]],d.Lag1_Source_Value) and same_numeric(d[h[1]],d.Lag2_Source_Value) and same_numeric(d[h[2]],d[[f"Lag{k}_Source_Value" for k in [1,2,3]]].mean(axis=1,skipna=False)))
        check(f"{t} 历史值不缺失且严格早于当前",d["History_Complete"].eq(1).all() and np.isfinite(d[h].to_numpy()).all() and (d.Lag1_Source_ID<d[ID]).all() and (d.Lag2_Source_ID<d.Lag1_Source_ID).all() and (d.Lag3_Source_ID<d.Lag2_Source_ID).all())
        check(f"{t} 实测风险标签",same_numeric(d[f"{t}_Exceedance"],d[t].gt(LIMITS[t]).astype(int)))
        check(f"{t} 五组白名单与共用样本",all(len(get_feature_columns(t,g))==GROUP_SIZES[g] and t not in get_feature_columns(t,g) and ID not in get_feature_columns(t,g) and DATE not in get_feature_columns(t,g) for g in FEATURE_GROUPS))
        check(f"{t} 样本排除原因计数",int(samples.loc[samples.Target.eq(t),["Target_Missing_N","History_Incomplete_N","Operation_Invalid_Excluded_N","Dynamic_N"]].sum(axis=1).iloc[0])==len(base))
    check("360组独立遮蔽实验",mask_config.Experiment_ID.nunique()==4*3*REPEATS and len(mask_config)==4*3*REPEATS*4,mask_config.Experiment_ID.nunique())
    check("每次遮蔽种子唯一",mask_config.groupby("Experiment_ID").Seed.nunique().eq(1).all() and mask_config.groupby("Experiment_ID").Seed.first().nunique()==4*3*REPEATS)
    mask_key=["Experiment_ID",ID,"Variable"]
    check("遮蔽位置唯一且真实观测有效",not mask_detail.duplicated(mask_key).any() and np.isfinite(mask_detail.Observed).all())
    dev_end=int(base[DAY].max())//2
    dev_ids=set(base.loc[base[DAY]<=dev_end,ID]); check("遮蔽不使用外层测试数据",set(mask_detail[ID]).issubset(dev_ids))
    valid_original=True
    for t,d in dynamic.items():
        m=mask_detail.loc[mask_detail.Target.eq(t)]
        lookup=d.set_index(ID)
        valid_original &= set(m[ID]).issubset(lookup.index)
        for c in INF:
            p=m.loc[m.Variable.eq(c)]
            valid_original &= same_numeric(p.Observed,lookup.loc[p[ID],c])
    check("遮蔽值与真实开发观测一致",valid_original)
    actual=mask_detail.groupby(["Experiment_ID","Variable"]).size().rename("Computed")
    mc=mask_config.set_index(["Experiment_ID","Variable"])
    check("遮蔽配置计数可复算",actual.index.is_unique and same_numeric(mc.Actual_Mask_N,actual.reindex(mc.index)))
    check("遮蔽数量约10%",mask_config.Actual_Mask_Fraction.between(.08,.12).all(),f"实际范围 {mask_config.Actual_Mask_Fraction.min():.4f}–{mask_config.Actual_Mask_Fraction.max():.4f}")
    blocks=mask_detail.loc[mask_detail.Scenario.eq("Contiguous_Block")]
    block_ok=True
    for (t,ex,c,bid),b in blocks.groupby(["Target","Experiment_ID","Variable","Block_ID"]):
        ids=dynamic[t][ID].to_numpy();pos=np.searchsorted(ids,np.sort(b[ID].to_numpy()))
        block_ok &= BLOCK_MIN<=len(b)<=BLOCK_MAX and (np.diff(pos)==1).all() and b.Block_Length_Rows.eq(len(b)).all()
        block_ok &= b.Block_Calendar_Span_Days.eq((pd.Timestamp(b[DATE].max())-pd.Timestamp(b[DATE].min())).days+1).all()
    check("连续块长度、位置和日历跨度",block_ok)
    whole=mask_detail.loc[mask_detail.Scenario.eq("Whole_Row")]
    check("整行遮蔽四个进水同时遮蔽",whole.groupby(["Experiment_ID",ID]).Variable.nunique().eq(4).all())
    check("三方法完整恢复同一遮蔽位置",len(recovery)==3*len(mask_detail) and not recovery.duplicated(mask_key+["Method"]).any() and recovery.groupby(mask_key).Method.nunique().eq(3).all())
    common=recovery.merge(mask_detail[mask_key+["Observed"]],on=mask_key,how="left",suffixes=("","_Mask"),validate="many_to_one")
    check("恢复参考值与遮蔽值一致",same_numeric(common.Observed,common.Observed_Mask) and np.isfinite(common.Observed_Mask).all())
    check("全部人工遮蔽恢复有限",np.isfinite(recovery.Recovered).all(),len(recovery))
    check("恢复误差逐条复算",same_numeric(recovery.Error,recovery.Recovered-recovery.Observed) and same_numeric(recovery.Absolute_Error,recovery.Error.abs()) and same_numeric(recovery.Squared_Error,recovery.Error**2))
    keys=["Experiment_ID","Method","Variable"]
    agg=recovery.groupby(keys).agg(N=("Error","size"),MSE=("Squared_Error","mean"),MAE_check=("Absolute_Error","mean"))
    cmp=errors.join(agg,on=keys,validate="one_to_one")
    check("4320条变量误差独立复算",len(errors)==4320 and same_numeric(cmp.Mask_N,cmp.N) and same_numeric(cmp.RMSE,np.sqrt(cmp.MSE)) and same_numeric(cmp.MAE,cmp.MAE_check))
    scale=cmp.Scale_P95_P5.where(cmp.Scale_P95_P5>0)
    check("归一化误差复算",same_numeric(cmp.NRMSE,cmp.RMSE/scale) and same_numeric(cmp.NMAE,cmp.MAE/scale))
    check("1080条重复综合误差",len(reps)==1080 and reps.Variable_N.eq(4).all() and same_numeric(reps.Composite_Error,(reps.Mean_NRMSE+reps.Mean_NMAE)/2))
    overall=summ.loc[summ.Scope.eq("Overall")].set_index("Method")
    check("综合误差等权汇总",all(same_numeric([overall.loc[m,"Mean_Composite"]],[reps.loc[reps.Method.eq(m),"Composite_Error"].mean() if reps.loc[reps.Method.eq(m),"Composite_Error"].notna().all() else np.nan]) for m in METHODS))
    check("五组维数与列顺序表",all(groups.loc[groups.Target.eq(t)&groups.Feature_Group.eq(g)].sort_values("Feature_Order").Feature.tolist()==get_feature_columns(t,g) for t in TARGETS for g in FEATURE_GROUPS))
    check("外层内层统一时间预检查",len(time_table)==4*(5+15) and (time_table.Train_End_Day<time_table.Test_Start_Day).all(),len(time_table))
    check("五外层测试互不重叠覆盖后50%",all(time_table.loc[time_table.Target.eq(t)&time_table.Window_Type.eq("Outer"),"Test_N"].sum()==int(dynamic[t][DAY].gt(dev_end).sum()) for t in TARGETS))
    w=make_time_windows(int(base[DAY].max()))[0]
    for t,d in dynamic.items():
        train,test=window_frames(d,w)
        ok=True
        for g in FEATURE_GROUPS:
            p=prepare_split(train,test,t,g)
            ok &= p["X_train"].shape==(len(train),GROUP_SIZES[g]) and p["X_valid"].shape==(len(test),GROUP_SIZES[g])
            ok &= p["train_ids"]==train[ID].tolist() and p["valid_ids"]==test[ID].tolist()
            ok &= same_numeric(p["state"]["scaler"].mean_,p["X_train_unscaled"].mean(axis=0))
            ok &= same_numeric(p["state"]["scaler"].var_,p["X_train_unscaled"].var(axis=0,ddof=0))
            for c in required_influents(g):
                ok &= same_numeric([p["state"]["medians"][c]],[train[c].median()])
            if g=="H-only":ok &= not p["state"]["medians"] and p["train_audit"].empty and p["valid_audit"].empty
            if g in ["F1","F3"]:
                ok &= same_numeric(p["X_train_unscaled"][MECH],construct_mechanism_features(p["X_train_unscaled"])[MECH])
        check(f"{t} 五组首折接口及训练参数",ok)
        p=prepare_split(train,test,t,"F3")
        altered=test.copy();altered[INF]=altered[INF]*1.25;altered.loc[altered.index[0],INF]=np.nan;altered[t]=altered[t]*2
        q=prepare_split(train,altered,t,"F3")
        state=p["state"];state2=q["state"]
        check(f"{t} 验证扰动信息隔离",same_numeric(p["X_train"],q["X_train"]) and state["medians"]==state2["medians"] and same_numeric(state["scaler"].mean_,state2["scaler"].mean_) and same_numeric(state["scaler"].scale_,state2["scaler"].scale_) and same_numeric(q["X_valid_unscaled"].loc[0,INF],[state["medians"][c] for c in INF]) and q["valid_audit"].Method.eq("Training_Median").all())
    a,l,_,_=linear_imputation([1,np.nan,9],[1,4,9]);b,m,_,_=linear_imputation([1,np.nan,10],[1,4,10]);c,k,_,_=linear_imputation([np.nan,2,8],[1,2,3])
    check("线性插值7/8记录缺口与端点兜底",same_numeric(a,[1,4,9]) and l[1]=="Linear" and same_numeric(b,[1,5.5,10]) and m[1]=="Median_Fallback" and c[0]==5 and k[0]=="Median_Fallback")
    a,l,_,_=linear_imputation([1,np.nan,9],[1,4,9],strategy=SENSITIVITY_STRATEGY)
    check("纯训练中位数敏感性接口",a[1]==5 and l[1]=="Median_Only")
    t="eff.TP";train,test=window_frames(dynamic[t],w);bad=train.copy();bad[INF]=np.nan
    p=prepare_split(bad,test,t,"H-only")
    try:
        fit_split_preprocessor(bad,t,"F0");failed=False
    except ValueError:failed=True
    check("全缺失训练进水：F0失败而H-only可拟合",failed and np.isfinite(p["X_train"]).all().all())
    p=prepare_split(train,test,t,"Inf.TP-only")
    check("单变量分类基线接口",list(p["X_train"].columns)==["Inf.TP"] and list(p["state"]["medians"])==["Inf.TP"])
    try:
        prepare_split(train,train,t,"F0");failed=False
    except ValueError:failed=True
    check("重叠时间折拒绝拟合",failed)
    synthetic=base.iloc[:6].copy();synthetic["Operation_Valid"]=1;synthetic.loc[synthetic.index[2],"Operation_Valid"]=0
    synthetic[t]=np.arange(1,len(synthetic)+1,dtype=float)
    dd,_,_=build_dynamic_table(synthetic,t)
    check("无效运行记录的有效目标仍可作后续历史",dd.iloc[0].Lag1_Source_ID==synthetic.iloc[2][ID] and dd.iloc[0][history_columns(t)[0]]==3)
    return pd.DataFrame(checks)

# ======================== 图件、工作簿及下游读取 ========================
def draw_figures(samples,ages,reps,summary,matrices,directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
    colors=["#47789F","#739B88","#B78D55"]
    def save(fig,name):
        fig.savefig(directory/name,dpi=FIGURE_DPI,format="png",facecolor="white",bbox_inches="tight",pad_inches=.08)
        plt.close(fig)
    labels=[TARGET_SHORT[t] for t in TARGETS]
    fig,ax=plt.subplots(figsize=(8,4.6));bottom=np.zeros(4)
    for c,label,color in [("Dynamic_N","Retained","#47789F"),("Target_Missing_N","Target missing","#B4BAC3"),("History_Incomplete_N","History incomplete","#B78D55"),("Operation_Invalid_Excluded_N","Operation invalid","#A36D65")]:
        values=samples[c].to_numpy();ax.bar(labels,values,bottom=bottom,label=label,color=color)
        for i,v in enumerate(values):
            if v>=15:ax.text(i,bottom[i]+v/2,str(v),ha="center",va="center",color="white" if c=="Dynamic_N" else "black",fontsize=10)
        bottom+=values
    ax.set_ylabel("Records");ax.set_title("Target-specific dynamic sample retention");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,frameon=False);fig.tight_layout();save(fig,FIGURES[0])
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),sharex=True,sharey=True)
    for t,ax in zip(TARGETS,axes.flat):
        r=ages.loc[ages.Target.eq(t)]
        for k,col in zip([1,2,3],colors):
            q=r.loc[r.Lag.eq(k)];ax.bar(q.Age_Days+(k-2)*.23,q.Fraction,width=.22,color=col,label=f"Lag{k} source")
        ax.set_title(TARGET_SHORT[t]);ax.set_xlabel("Calendar age (days)");ax.set_ylabel("Fraction");ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Age of valid historical effluent observations");fig.tight_layout();save(fig,FIGURES[1])
    fig,axes=plt.subplots(1,2,figsize=(10,4.5));r=summary.loc[summary.Scope.eq("Overall")].set_index("Method").loc[METHODS]
    axes[0].bar(METHODS,r.Mean_Composite,color=colors);axes[0].set_ylabel("Composite normalized error");axes[0].set_title("Overall equal-weight mean")
    for i,v in enumerate(r.Mean_Composite):
        if np.isfinite(v):axes[0].text(i,v,f"{v:.4f}",ha="center",va="bottom",fontsize=9)
    r=summary.loc[summary.Scope.eq("By_Scenario")];x=np.arange(len(SCENARIOS))
    for i,m in enumerate(METHODS):
        a=r.loc[r.Method.eq(m)].set_index("Scenario").loc[SCENARIOS];axes[1].bar(x+(i-1)*.24,a.Mean_Composite,.23,label=m,color=colors[i])
    axes[1].set_xticks(x,["Random cell","Block","Whole row"]);axes[1].set_ylabel("Composite normalized error");axes[1].set_title("By masking scenario");axes[1].legend(frameon=False);fig.tight_layout();save(fig,FIGURES[2])
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),sharey=True)
    for t,ax in zip(TARGETS,axes.flat):
        r=reps.loc[reps.Target.eq(t)];data=[r.loc[r.Method.eq(m),"Composite_Error"].dropna().to_numpy() for m in METHODS]
        bp=ax.boxplot(data,patch_artist=True,showfliers=True)
        for p,c in zip(bp["boxes"],colors):p.set_facecolor(c);p.set_alpha(.75)
        ax.set_xticks([1,2,3],METHODS);ax.set_title(TARGET_SHORT[t]);ax.set_ylabel("Composite normalized error")
    fig.suptitle("Development-period masking error distributions (90 repeats per method and target)");fig.tight_layout();save(fig,FIGURES[3])
    for method,name in [("pearson",FIGURES[4]),("spearman",FIGURES[5])]:
        fig,axes=plt.subplots(2,2,figsize=(12.5,11.5));fig.subplots_adjust(left=.10,right=.89,bottom=.10,top=.93,wspace=.34,hspace=.37)
        for t,ax in zip(TARGETS,axes.flat):
            a=matrices[t,method];v=a.to_numpy();im=ax.imshow(v,cmap="coolwarm",vmin=-1,vmax=1,interpolation="nearest",aspect="equal")
            short=["DO","Feed","Inf.TP","Inf.COD","Inf.NH4-N","Inf.TN","HRT","Ana.vol","Anox.vol","Ana.HRT","Anox.HRT","Aer.HRT","C/N","N/P","COD load","TN load","NH4 load","TP load","lag1","lag2","roll3","Eff."+TARGET_SHORT[t]]
            ax.set_xticks(range(22),short,rotation=90,fontsize=6.5);ax.set_yticks(range(22),short,fontsize=6.5);ax.set_title(TARGET_SHORT[t]);ax.tick_params(length=0)
        cax=fig.add_axes([.92,.22,.018,.56]);fig.colorbar(im,cax=cax,label="Correlation coefficient");fig.suptitle(f"{method.capitalize()} correlations: observed-data descriptive analysis",fontsize=13)
        save(fig,name)


def write_workbook(path,tables):
    # 使用 xlsxwriter 的逐行流式写入，控制大量明细的内存占用。
    import xlsxwriter
    with xlsxwriter.Workbook(str(path),{"constant_memory":True,"strings_to_formulas":False,"strings_to_urls":False}) as book:
        head=book.add_format({"bold":True,"bg_color":"#DCE7F1","font_color":"#20384F","text_wrap":True,"valign":"vcenter","border":1})
        datefmt=book.add_format({"num_format":"yyyy-mm-dd"});numfmt=book.add_format({"num_format":"0.000000"})
        for name,df in tables:
            require(len(name)<=31 and len(df)<1048576 and len(df.columns)<=16384,f"超出Excel范围：{name}")
            ws=book.add_worksheet(name);ws.freeze_panes(1,1);ws.set_row(0,30)
            for j,c in enumerate(df.columns):
                ws.write(0,j,str(c),head)
                values=df[c].dropna().head(100).astype(str)
                width=min(48,max(13,len(str(c))+2,max([0]+[len(x)+2 for x in values])))
                ws.set_column(j,j,width,numfmt if pd.api.types.is_float_dtype(df[c]) else None)
            for i,row in enumerate(df.itertuples(index=False,name=None),1):
                for j,v in enumerate(row):
                    if pd.isna(v):continue
                    if isinstance(v,(pd.Timestamp,datetime,np.datetime64)):
                        ws.write_datetime(i,j,pd.Timestamp(v).to_pydatetime(),datefmt)
                    elif isinstance(v,(np.bool_,bool)):
                        ws.write_boolean(i,j,bool(v))
                    elif isinstance(v,(np.integer,int)):
                        ws.write_number(i,j,int(v))
                    elif isinstance(v,(np.floating,float)):
                        require(np.isfinite(v),f"Excel数值非有限：{name}")
                        ws.write_number(i,j,float(v))
                    else:
                        ws.write_string(i,j,str(v))
            if len(df.columns):ws.autofilter(0,0,len(df),len(df.columns)-1)
            LOG.info("写出工作表 %s（%d行）",name,len(df))


def readback_verify(path,tables,dynamic):
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        require(wb.sheetnames==[name for name,_ in tables],"Excel读回工作表清单不匹配")
        for name,df in tables:
            ws=wb[name];header=next(ws.iter_rows(min_row=1,max_row=1,values_only=True))
            require(list(header)==list(df.columns) and ws.max_row==len(df)+1 and ws.max_column==len(df.columns),f"Excel读回尺寸/表头不一致：{name}")
    finally:
        wb.close()
    for t,d in dynamic.items():
        r=pd.read_excel(path,sheet_name=DYNAMIC_SHEETS[t],engine="openpyxl")
        require(list(r.columns)==list(d.columns) and len(r)==len(d),"动态表读回表头不匹配")
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                ok=pd.to_datetime(r[c]).equals(pd.to_datetime(d[c]))
            elif pd.api.types.is_numeric_dtype(d[c]):
                ok=same_numeric(r[c],d[c])
            else:
                ok=r[c].fillna("").astype(str).equals(d[c].fillna("").astype(str))
            require(ok,f"动态表读回值不匹配：{t}/{c}")


def load_prepared_data(output_dir=OUTPUT_DIR):
    """供03及后续正式读取。只读取本轮02发布的SUCCESS工作簿，不使用缓存。"""
    directory=Path(output_dir);mf=directory/MANIFEST_NAME;book=directory/WORKBOOK_NAME
    mh=sha256_file(mf);m=json.loads(mf.read_text(encoding="utf-8"));bh=sha256_file(book)
    require(m.get("Run_Status")=="SUCCESS" and m.get("Readback_Verified") is True,"02结果未正式发布")
    require(m.get("Interface_Version")==INTERFACE_VERSION and m.get("Workbook_SHA256")==bh,"02接口或文件指纹不匹配")
    require(m.get("Script_SHA256")==sha256_file(Path(__file__)),"02代码已改变，请重新生成02结果")
    require(fingerprint(m["Config"])==m["Config_Fingerprint"],"02配置指纹不匹配")
    require(m["Dynamic_Sheets"]==DYNAMIC_SHEETS and m["Feature_Groups"]=={t:{g:get_feature_columns(t,g) for g in FEATURE_GROUPS} for t in TARGETS},"02特征定义不匹配")
    tables={t:pd.read_excel(book,sheet_name=s,engine="openpyxl") for t,s in DYNAMIC_SHEETS.items()}
    for t,d in tables.items():
        validate_identity(d)
        require(len(d)==m["Dynamic_Counts"][t] and d.Sample_Eligible.eq(1).all() and d.Operation_Valid.eq(1).all() and d.History_Complete.eq(1).all(),f"动态基础表资格不匹配：{t}")
        require(np.isfinite(d[[t,*history_columns(t)]].to_numpy(dtype=float)).all(),f"动态基础表目标/历史值无效：{t}")
        require(fingerprint(d[ID].tolist())==m["Sample_ID_Fingerprints"][t],f"动态基础表身份不匹配：{t}")
        require(all(int(d[c].isna().sum())==m["Dynamic_Influent_Missing_Counts"][t][c] for c in INF),f"动态表缺失数不匹配：{t}")
    require(sha256_file(book)==bh and sha256_file(mf)==mh,"读取期间02文件发生变化")
    return tables,m


def run(args):
    versions=STARTUP_VERSIONS if STARTUP_VERSIONS is not None else check_dependencies()
    input_dir=Path(args.input_dir).expanduser().resolve();output=Path(args.output_dir).expanduser().resolve()
    require(input_dir!=output,"02输出目录不能与01输入目录相同")
    LOG.info("[1/8] 读取01正式结果并核查SHA256：%s",input_dir)
    base,parent,lineage=load_audited_data(input_dir)
    calendar_days=int(base[DAY].max());dev_end=calendar_days//2
    LOG.info("[2/8] 构造四目标动态基础表及历史来源")
    dynamic={};qualifications=[];histories=[]
    for t in TARGETS:
        d,q,h=build_dynamic_table(base,t);require(len(d)>0,f"无动态样本：{t}")
        dynamic[t]=d;qualifications.append(q);histories.append(h)
    qualification=pd.concat(qualifications,ignore_index=True);history=pd.concat(histories,ignore_index=True)
    samples,ages,missing=summarize_samples(base,dynamic,qualification)
    LOG.info("动态样本数：%s",{t:len(d) for t,d in dynamic.items()})
    LOG.info("[3/8] 初始开发期（日历1～%d）人工遮蔽与插补恢复比较",dev_end)
    mask_config,mask_detail,recovery,errors,reps,summary,distributions=evaluate_imputation(dynamic,dev_end)
    LOG.info("[4/8] 特征定义及未插补描述性统计/相关性")
    feature_dict,groups=feature_dictionary();feature_stats,correlations,matrices=feature_statistics(dynamic)
    LOG.info("[5/8] 内外层时间验证预检查")
    time_table=time_precheck(base,dynamic)
    LOG.info("[6/8] 独立结果复算及训练内预处理接口自检")
    checks=verify_results(base,dynamic,qualification,history,samples,mask_config,mask_detail,recovery,errors,reps,summary,groups,time_table)
    script_hash=sha256_file(Path(__file__))
    config={"Script_Version":VERSION,"Interface_Version":INTERFACE_VERSION,"Input_Sheet":INPUT_SHEET,"Raw_Inputs":RAW_INPUTS,"Targets":TARGETS,"Reference_Limits_mg_L":LIMITS,
            "Feature_Groups":{t:{g:get_feature_columns(t,g) for g in FEATURE_GROUPS} for t in TARGETS},"Mechanism_EPS":EPS,"Near_Zero_Variance_Threshold":NEAR_ZERO_VAR,
            "Master_Seed":MASTER_SEED,"Seed_Derivation":"SeedSequence([master_seed,target_index,scenario_index,repeat_1_based])",
            "Mask_Repeat_N":REPEATS,"Mask_Fraction":MASK_FRACTION,"Mask_Scenarios":SCENARIOS,"Block_Length_Rows":[BLOCK_MIN,BLOCK_MAX],"Block_Nonadjacent":True,
            "Imputation_Methods":METHODS,"KNN_Neighbors":KNN_K,"KNN_Weights":"distance","KNN_Scale":"masked_data_only StandardScaler","KNN_Fallback":"masked_observed_mean",
            "Linear_Max_Gap_Original_ID_Minus_1":MAX_GAP,"Linear_Fallback":"original_observed_median","Formal_Train_Strategy":MAIN_STRATEGY,"Formal_Transform_Strategy":"training_observed_median_only","Sensitivity_Strategy":SENSITIVITY_STRATEGY,
            "History_Availability":"strictly earlier date; observation available assumption; no laboratory release timestamps","History_Order":"last three valid target observations; no reset at operation changes","History_Age_Max_Filter":None,
            "Calendar_Days":calendar_days,"Initial_Development_End_Day":dev_end,"Outer_Windows":make_time_windows(calendar_days),"Outer_Windows_Rule":"696日采用方案明确固定边界348,417,487,557,626,696；其他日历长度使用floor(N*k/10)","Inner_Windows_Rule":"floor(L/2), floor(2L/3), floor(5L/6), L",
            "Target_Imputation":False,"Full_Data_Training_Matrix_Export":False,"Model_Training":False,"Formal_Feature_Selection_Using_Descriptive_Statistics":False,"Figures_Enabled":not args.no_figures,"Figure_Format":"png","Figure_DPI":FIGURE_DPI,"Figure_Background":"white"}
    settings={**config,"Input_Workbook":str(lineage["workbook"]),"Input_Workbook_SHA256":lineage["workbook_sha256"],"Input_Manifest_SHA256":lineage["manifest_sha256"],
              "Raw_Data_SHA256":parent["Raw_Data_SHA256"],"Audit_Script_Version":parent["Script_Version"],"Audit_Script_SHA256":parent["Script_SHA256"],"Config_Fingerprint":fingerprint(config),"Script_SHA256":script_hash,"Dependency_Versions":versions,
              "Note":"遮蔽实验为开发期回顾性数据恢复比较；不根据其排名自动改动正式插补规则。全期相关性仅描述性。"}
    settings_df=pd.DataFrame([{"Setting":k,"Value":json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple,bool)) else v} for k,v in settings.items()])
    tables=[("01_运行设置",settings_df),("02_样本保留汇总",samples),("03_样本资格明细",qualification),*[(DYNAMIC_SHEETS[t],dynamic[t]) for t in TARGETS],
            ("08_历史来源核查",history),("09_历史间隔统计",ages),("10_动态缺失统计",missing),("11_遮蔽实验配置",mask_config),("12_人工遮蔽明细",mask_detail),
            ("13_插补恢复明细",recovery),("14_插补变量级误差",errors),("15_插补重复综合误差",reps),("16_插补方法汇总",summary),("17_插补分布核查",distributions),
            ("18_特征字典与公式",feature_dict),("19_特征组清单",groups),("20_特征描述性统计",feature_stats),("21_特征相关性明细",correlations),("22_时间验证预检查",time_table),("23_方法与结果核查",checks)]
    output.mkdir(parents=True,exist_ok=True)
    LOG.info("[7/8] 合并Excel及图件输出（临时目录）")
    with tempfile.TemporaryDirectory(prefix=".preprocessing_tmp_",dir=output) as tmp:
        stage=Path(tmp);book=stage/WORKBOOK_NAME
        write_workbook(book,tables);readback_verify(book,tables,dynamic)
        if not args.no_figures:draw_figures(samples,ages,reps,summary,matrices,stage/"figures")
        require(sha256_file(lineage["workbook"])==lineage["workbook_sha256"] and sha256_file(lineage["manifest"])==lineage["manifest_sha256"],"运行期间01结果发生变化")
        require(sha256_file(Path(__file__))==script_hash,"运行期间02代码发生变化")
        manifest={"Run_Status":"SUCCESS","Script_Version":VERSION,"Interface_Version":INTERFACE_VERSION,"Script_SHA256":script_hash,"Run_UTC":datetime.now(timezone.utc).isoformat(),
                  "Config":config,"Config_Fingerprint":fingerprint(config),"Audit_Workbook":str(lineage["workbook"]),"Audit_Workbook_SHA256":lineage["workbook_sha256"],"Audit_Manifest_SHA256":lineage["manifest_sha256"],
                  "Audit_Script_Version":parent["Script_Version"],"Audit_Script_SHA256":parent["Script_SHA256"],"Raw_Data_SHA256":parent["Raw_Data_SHA256"],"Output_Workbook":str(output/WORKBOOK_NAME),"Workbook_SHA256":sha256_file(book),
                  "Sample_Count":len(base),"Date_Range":parent["Date_Range"],"Calendar_Days":calendar_days,"Initial_Development_End_Day":dev_end,"Dynamic_Sheets":DYNAMIC_SHEETS,"Dynamic_Counts":{t:len(d) for t,d in dynamic.items()},
                  "Sample_ID_Fingerprints":{t:fingerprint(d[ID].tolist()) for t,d in dynamic.items()},"Dynamic_Influent_Missing_Counts":{t:{c:int(d[c].isna().sum()) for c in INF} for t,d in dynamic.items()},
                  "Feature_Groups":config["Feature_Groups"],"Outer_Windows":config["Outer_Windows"],"Experiment_Count":int(mask_config.Experiment_ID.nunique()),"Artificial_Masked_Cell_Count":len(mask_detail),"Recovery_Detail_Count":len(recovery),"Variable_Error_Count":len(errors),"Repeat_Composite_Count":len(reps),
                  "Worksheet_Rows":{name:len(df) for name,df in tables},"Check_Count":len(checks),"Readback_Verified":True,"Dependency_Versions":versions,
                  "Figures":[{"file":f"figures/{name}","SHA256":sha256_file(stage/"figures"/name)} for name in FIGURES] if not args.no_figures else []}
        (stage/MANIFEST_NAME).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        # 仅覆盖本次同名正式输出；不读取上次结果，不清除其他文件。
        pending=stage/"pending.json";pending.write_text(json.dumps({"Run_Status":"PUBLISHING","Script_Version":VERSION},ensure_ascii=False),encoding="utf-8")
        LOG.info("[8/8] 发布正式结果（SUCCESS清单最后提交）")
        os.replace(pending,output/MANIFEST_NAME);os.replace(book,output/WORKBOOK_NAME)
        if not args.no_figures:
            (output/"figures").mkdir(exist_ok=True)
            for name in FIGURES:os.replace(stage/"figures"/name,output/"figures"/name)
        os.replace(stage/MANIFEST_NAME,output/MANIFEST_NAME)
    load_prepared_data(output)
    LOG.info("完成：%d项核查通过；%d组遮蔽；%d条恢复明细。",len(checks),manifest["Experiment_Count"],len(recovery))
    LOG.info("开发期插补综合误差（描述性，不改变正式策略）：\n%s",summary.loc[summary.Scope.eq("Overall"),["Method","Mean_Composite","Rank"]].to_string(index=False))
    LOG.info("Excel：%s",output/WORKBOOK_NAME);LOG.info("清单：%s",output/MANIFEST_NAME)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir",type=Path,default=INPUT_DIR,help="01正式结果目录")
    parser.add_argument("--output-dir",type=Path,default=OUTPUT_DIR,help="02结果目录")
    parser.add_argument("--no-figures",action="store_true",help="只输出Excel和JSON")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",datefmt="%H:%M:%S",stream=sys.stdout)
    try:
        run(args)
    except Exception:
        LOG.exception("02运行失败；本次未完成正式结果。请检查原因，不将旧结果当成本次输出。")
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
