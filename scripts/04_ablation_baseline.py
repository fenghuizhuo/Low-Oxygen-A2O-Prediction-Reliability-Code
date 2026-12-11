# -*- coding: utf-8 -*-
"""04: fixed-algorithm ablation and paired calendar moving-block inference.
Python >=3.8. No model fitting, no reuse of previous 04 output.
Run: python 04_ablation_baseline.py [--root PROJECT_ROOT] [--no-figures]
Public functions are import-safe. Statistical inference is conditional on the
already fitted outer-fold predictions, not a refit/bootstrap of the models.
"""
import argparse
import hashlib
import importlib
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

VERSION = 'A2O_04_ablation_baseline_v1.0.1'
INTERFACE_VERSION = 'A2O_ablation_baseline_interface_v1'
ROOT = Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
WORKBOOK = 'A2O_特征消融与基线统计检验结果.xlsx'
MANIFEST = 'ablation_baseline_manifest.json'
TARGETS = ['eff.TP', 'eff.TN', 'eff.NH4+-N', 'eff.COD']
SHORT = dict(zip(TARGETS, ['TP', 'TN', 'NH4+-N', 'COD']))
FIXED = dict(zip(TARGETS, ['SVR', 'SVR', 'ElasticNet', 'ElasticNet']))
GROUPS = ['F0', 'F1', 'F2', 'F3', 'H-only']
METHODS = GROUPS + ['lag1', 'roll3', 'Best_ML', 'Best_Historical_Baseline', 'Selected_Predictor']
ROLES = ['Best_ML', 'Best_Historical_Baseline', 'Selected_Predictor']
ALL_ROLES = ['Best_ML', 'Best_Raw_ML', 'Best_H_only_ML', 'Best_Historical_Baseline', 'Selected_Predictor'] + ['Best_' + g for g in GROUPS]
BLOCKS = (7, 14, 28)
MAIN_BLOCK = 14
REPEATS = 2000
MASTER_SEED = 20260620
ALPHA = .05
TIE = 1e-10
DPI = 600
KEY = ['Outer_Fold', 'Sample_ID', 'Date', 'Calendar_Day']
# Ordered coefficients, positive = lower error after addition/alternative.
CONTRASTS = {
    'Delta_M0': ('Mechanism', {'F0': 1, 'F1': -1}),
    'Delta_M1': ('Mechanism', {'F2': 1, 'F3': -1}),
    'Delta_H0': ('History', {'F0': 1, 'F2': -1}),
    'Delta_H1': ('History', {'F1': 1, 'F3': -1}),
    'I': ('Nonadditive', {'F1': 1, 'F2': 1, 'F0': -1, 'F3': -1}),
    'Delta_Raw': ('H-only', {'H-only': 1, 'F2': -1}),
    'Delta_Hist_Lag1': ('H-only', {'lag1': 1, 'H-only': -1}),
    'Delta_Hist_Roll3': ('H-only', {'roll3': 1, 'H-only': -1}),
    'ML_vs_lag1': ('Primary_baseline', {'lag1': 1, 'Best_ML': -1}),
    'ML_vs_roll3': ('Primary_baseline', {'roll3': 1, 'Best_ML': -1}),
}
PRIMARY = ('ML_vs_lag1', 'ML_vs_roll3')
AUX = {
    'ML_vs_inner_baseline': ('Strategy_descriptive', {'Best_Historical_Baseline': 1, 'Best_ML': -1}),
    'Selected_vs_inner_baseline': ('Strategy_descriptive', {'Best_Historical_Baseline': 1, 'Selected_Predictor': -1}),
}
LOG = logging.getLogger('A2O04')
# Lazy dependency import, so a missing package is identified before calculation.
np = pd = None

def check_dependencies():
    global np, pd
    packages = ('numpy', 'pandas', 'openpyxl', 'xlsxwriter', 'matplotlib', 'statsmodels')
    versions = {'Python': platform.python_version()}
    errors = []
    for name in packages:
        try:
            mod = importlib.import_module(name)
            versions[name] = version(name)
            if name == 'numpy': np = mod
            if name == 'pandas': pd = mod
        except Exception as exc:
            errors.append('{}: {}'.format(name, exc))
    if errors:
        raise RuntimeError('依赖缺失或导入失败：\n' + '\n'.join(errors) + '\n当前解释器: ' + sys.executable + '\n安装: "' + sys.executable + '" -m pip install ' + ' '.join(packages))
    return versions

def ensure_numpy():
    global np
    if np is None:
        np = importlib.import_module('numpy')

def require(ok, msg):
    if not bool(ok):
        raise ValueError(msg)

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def jsonstr(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def fingerprint(obj):
    return hashlib.sha256(jsonstr(obj).encode('utf-8')).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(str(tmp), str(path))

def close(a, b, atol=1e-10, rtol=1e-10):
    ensure_numpy()
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=atol, rtol=rtol, equal_nan=True))

class Audit:
    def __init__(self):
        self.rows = []
    def check(self, name, ok, detail=''):
        self.rows.append({'Check': name, 'Status': 'PASS' if bool(ok) else 'FAIL', 'Detail': str(detail)})
        require(ok, name + ': ' + str(detail))

SHEETS03 = [
    '03_时间划分清单', '13_结构最优配置', '14_历史基线内层评价', '15_预测器终选记录',
    '16_外层预测明细', '18_外层基线预测', '19_外层角色映射', '20_外层分折指标',
    '21_外层总体指标', '26_方法与结果核查', '27_外层角色预测',
]

def load_nested_results(root, audit):
    """Read only necessary workbook sheets. No Parquet/joblib or previous 04 outputs."""
    root = Path(root)
    a = root / 'outputs' / '01_data_audit'
    p = root / 'outputs' / '02_preprocessing'
    n = root / 'outputs' / '03_nested_validation'
    paths = {
        'Script_SHA256': root / 'scripts' / '03_nested_validation.py',
        'Preprocessing_Script_SHA256': root / 'scripts' / '02_preprocessing.py',
        'Preprocessing_Workbook_SHA256': p / 'A2O_动态数据与特征构建结果.xlsx',
        'Preprocessing_Manifest_SHA256': p / 'preprocessing_manifest.json',
        'Audit_Workbook_SHA256': a / 'A2O_数据审计与工况分析结果.xlsx',
        'Audit_Manifest_SHA256': a / 'audit_manifest.json',
        'Raw_Data_SHA256': root / '数据总表.xlsx',
        'Nested_Workbook_SHA256': n / 'A2O_嵌套时间验证结果.xlsx',
        'Nested_Manifest_SHA256': n / 'nested_validation_manifest.json',
        'Audit_Script_SHA256': root / 'scripts' / '01_data_audit.py',
    }
    m = read_json(paths['Nested_Manifest_SHA256'])
    pm = read_json(paths['Preprocessing_Manifest_SHA256'])
    am = read_json(paths['Audit_Manifest_SHA256'])
    for label, manifest in [('01', am), ('02', pm), ('03', m)]:
        audit.check(label + ' SUCCESS and readback', manifest.get('Run_Status') == 'SUCCESS' and manifest.get('Readback_Verified') is True)
        audit.check(label + ' config fingerprint', fingerprint(manifest['Config']) == manifest['Config_Fingerprint'])
    audit.check('03 formal interface', m.get('Interface_Version') == 'A2O_nested_validation_interface_v1' and m['Config']['Mode'] == 'FORMAL' and m['Config']['Formal_Outer_Test_Used_For_Selection'] is False)
    audit.check('02 interface', pm.get('Interface_Version') == 'A2O_preprocessing_interface_v1')
    hashes = {k: sha256_file(v) for k, v in paths.items()}
    for k, v in m['Fingerprints'].items():
        if k in hashes:
            audit.check('03 lineage ' + k, hashes[k] == v, hashes[k])
    audit.check('03 workbook hash', hashes['Nested_Workbook_SHA256'] == m['Workbook_SHA256'])
    for k in ('Audit_Workbook_SHA256', 'Audit_Manifest_SHA256', 'Audit_Script_SHA256', 'Raw_Data_SHA256'):
        audit.check('02 lineage ' + k, hashes[k] == pm[k])
    audit.check('02 own hashes', hashes['Preprocessing_Workbook_SHA256'] == pm['Workbook_SHA256'] and hashes['Preprocessing_Script_SHA256'] == pm['Script_SHA256'])
    audit.check('01 own hashes', hashes['Audit_Workbook_SHA256'] == am['Workbook_SHA256'] and hashes['Audit_Script_SHA256'] == am['Script_SHA256'] and hashes['Raw_Data_SHA256'] == am['Raw_Data_SHA256'])
    c = m['Config']
    audit.check('formal targets and fixed algorithms', c['Targets'] == TARGETS and c['Fixed_Algorithm_Ablation'] == FIXED)
    audit.check('feature groups and time windows match 02', c['Feature_Groups'] == pm['Feature_Groups'] and c['Outer_Windows'] == pm['Outer_Windows'] and c['Calendar_Days'] == pm['Calendar_Days'])
    audit.check('03 full structure and predictions', m['Structure_Selection_Count'] == 600 and m['Outer_Main_Prediction_Count'] == 40800 and m['Outer_Baseline_Prediction_Count'] == 2720 and m['Outer_Role_Prediction_Count'] == 13600 and m['Outer_Test_Counts'] == {t:340 for t in TARGETS})
    windows = c['Outer_Windows']
    audit.check('prespecified outer boundaries', [(w['Train_End'], w['Test_End']) for w in windows] == [(348,417),(417,487),(487,557),(557,626),(626,696)] and all(w['Test_Start'] == w['Train_End']+1 and w['Train_Start']==1 and w['Fold']==i for i,w in enumerate(windows,1)))
    audit.check('03 time fingerprint', fingerprint({'Outer':windows,'Inner':c['Inner_Windows']}) == m['Fingerprints']['Time_Window_Fingerprint'])
    with pd.ExcelFile(paths['Nested_Workbook_SHA256'], engine='openpyxl') as x:
        audit.check('03 workbook sheet set', set(x.sheet_names) == set(m['Worksheet_Rows']))
        data = {s: pd.read_excel(x, sheet_name=s) for s in SHEETS03}
    for s, d in data.items():
        audit.check('03 rows ' + s, len(d) == m['Worksheet_Rows'][s], len(d))
    chk = data[SHEETS03[9]]
    audit.check('03 original audits', len(chk)==m['Check_Count'] and chk.Status.eq('PASS').all(), len(chk))
    with pd.ExcelFile(paths['Preprocessing_Workbook_SHA256'], engine='openpyxl') as x:
        dynamic = {t: pd.read_excel(x, sheet_name=pm['Dynamic_Sheets'][t]) for t in TARGETS}
    return data, dynamic, m, pm, hashes, {k:str(v) for k,v in paths.items()}

def calculate_metrics(y, p):
    ensure_numpy()
    y, p = np.asarray(y,float), np.asarray(p,float)
    require(y.ndim==p.ndim==1 and len(y)==len(p)>0 and np.isfinite(y).all() and np.isfinite(p).all(), 'metrics: incomplete or nonfinite')
    e = p-y
    sse, sae = float(np.dot(e,e)), float(np.abs(e).sum())
    sst = float(np.dot(y-y.mean(),y-y.mean()))
    return {'N':len(y),'RMSE':float(np.sqrt(sse/len(y))), 'MAE':sae/len(y), 'R2':1-sse/sst if sst>0 else np.nan,
            'Bias':float(e.mean()),'Residual_P5':float(np.quantile(e,.05)), 'Residual_P50':float(np.quantile(e,.5)), 'Residual_P95':float(np.quantile(e,.95)), 'SSE':sse, 'SAE':sae,'Negative_Prediction_N':int((p<0).sum())}

def compare_metrics(actual, row):
    return all(close(v, row[k]) for k,v in actual.items())

def canonical_sample_keys(frame):
    """Exact sample identity, independent of platform integer/date storage dtype.

    Reject missing, fractional or invalid IDs before casting; never round IDs,
    truncate timestamps, drop records or accept a tolerance for sample keys.
    """
    out = frame[KEY].copy().reset_index(drop=True)
    for col in ('Outer_Fold', 'Sample_ID', 'Calendar_Day'):
        numeric = pd.to_numeric(out[col], errors='raise')
        require(not pd.api.types.is_bool_dtype(numeric.dtype), 'invalid boolean identity: '+col)
        a = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        require(np.isfinite(a).all() and (a >= 1).all() and (a <= 2**53-1).all()
                and (a == np.floor(a)).all(), 'missing or non-integer identity: '+col)
        out[col] = a.astype(np.int64)
    dates = pd.to_datetime(out['Date'], errors='raise')
    require(dates.notna().all() and dates.dt.tz is None, 'missing or timezone-aware identity date')
    out['Date'] = dates.astype('datetime64[ns]')
    require(not out.duplicated(KEY).any(), 'duplicate sample identity')
    return out


def sample_identity_matches(actual, expected):
    """Compare exact key values; retain mismatch diagnostics in the audit."""
    a, b = canonical_sample_keys(actual), canonical_sample_keys(expected)
    if len(a) != len(b):
        return False, 'actual_n={} expected_n={}'.format(len(a),len(b))
    different = (a != b).any(axis=1)
    if different.any():
        i = int(np.flatnonzero(different.to_numpy())[0])
        return False, 'mismatch_n={} first_row={} actual={} expected={}'.format(
            int(different.sum()),i+1,a.iloc[i].to_dict(),b.iloc[i].to_dict())
    return True, 'N={}; exact values matched after dtype normalization'.format(len(a))


def build_paired_calendar_table(data, dynamic, m, pm, audit):
    windows = m['Config']['Outer_Windows']
    start = pd.Timestamp(pm['Date_Range'][0])
    days = np.arange(windows[0]['Test_Start'], windows[-1]['Test_End']+1,dtype=np.int64)
    folds = np.concatenate([np.full(w['Test_End']-w['Test_Start']+1,w['Fold'],dtype=np.int64) for w in windows])
    calendar = pd.DataFrame({'Calendar_Day':days,'Date':start+pd.to_timedelta(days-1,unit='D'),'Outer_Fold':folds})
    win, configs, inner, selected, structure, base, mapping, foldm, pooled, _, roles = [data[s].copy() for s in SHEETS03]
    for d in (structure,base,roles):
        d['Date']=pd.to_datetime(d['Date'])
        audit.check('prediction status '+str(d.Model_Role.iloc[0]), d.Fit_Status.eq('SUCCESS').all() and np.isfinite(d[['Observed','Predicted']].to_numpy(float)).all() and close(d.Residual,d.Predicted-d.Observed))
    for d, keys, label in [(configs,['Target','Outer_Fold','Feature_Group','Algorithm'],'structure config'),(mapping,['Target','Outer_Fold','Model_Role'],'role mapping'),(selected,['Target','Outer_Fold','Model_Role'],'role selection')]:
        audit.check(label+' unique', not d.duplicated(keys).any())
    audit.check('role mapping selection', mapping.merge(selected,on=['Target','Outer_Fold','Model_Role'],suffixes=('_m','_s'),validate='one_to_one').eval('Model_ID_m == Model_ID_s').all() and len(mapping)==len(selected)==200)
    all_calendar, qrows, fixed_configs, metrics, group_metrics = [], [], [], [], []
    for t in TARGETS:
        d = dynamic[t].copy(); d.Date=pd.to_datetime(d.Date)
        audit.check(t+' dynamic identity', len(d)==pm['Dynamic_Counts'][t] and not d['样本序号'].duplicated().any() and not d.Date.duplicated().any() and (d.Date==start+pd.to_timedelta(d.Calendar_Day-1,unit='D')).all())
        dd=d.loc[d.Calendar_Day.isin(days)].rename(columns={'样本序号':'Sample_ID',t:'Observed'}).merge(calendar,on=['Calendar_Day','Date'],validate='one_to_one').sort_values('Calendar_Day')
        audit.check(t+' expected test identity', len(dd)==340 and np.isfinite(dd.Observed).all())
        # Full calendar; do not invent measured values at missing dates.
        keep=KEY+['Observed',t+'_lag1',t+'_roll3']
        for col in ['Operation_Block_ID','Operation_Combination_ID','Lag1_Age_Days','Low_DO_Flag']:
            if col in dd: keep.append(col)
        full=calendar.merge(dd[keep],on=['Calendar_Day','Date','Outer_Fold'],how='left',validate='one_to_one')
        full.insert(0,'Target',t)
        full['Common_Valid']=full.Observed.notna()
        expected=dd[KEY].reset_index(drop=True)
        audit.check(t+' calendar gap count',len(full)==348 and int(full.Common_Valid.sum())==340)
        for w in windows:
            f=w['Fold']; wr=win.loc[(win.Target==t)&(win.Outer_Fold==f)&(win.Inner_Fold==0)]
            # 03 outer rows may use a missing/zero inner fold marker; accept only the outer range.
            if len(wr)!=1: wr=win.loc[(win.Target==t)&(win.Outer_Fold==f)&(win.Train_End_Day==w['Train_End'])&(win.Test_Start_Day==w['Test_Start'])&(win.Test_End_Day==w['Test_End'])]
            n=int((dd.Outer_Fold==f).sum())
            audit.check(t+' outer window '+str(f),len(wr)==1 and int(wr.iloc[0].Test_N)==n and int(wr.iloc[0].Train_End_Day)==w['Train_End'] and int(wr.iloc[0].Test_Start_Day)==w['Test_Start'] and int(wr.iloc[0].Test_End_Day)==w['Test_End'])
            qrows.append({'Target':t,'Outer_Fold':f,'Start_Day':w['Test_Start'],'End_Day':w['Test_End'],'Calendar_N':w['Test_End']-w['Test_Start']+1,'Paired_N':n,'Missing_N':w['Test_End']-w['Test_Start']+1-n,'Missing_Days_JSON':jsonstr(full.loc[(full.Outer_Fold==f)&~full.Common_Valid,'Calendar_Day'].astype(int).tolist())})
        st=structure.loc[structure.Target==t]; bs=base.loc[base.Target==t]; rr=roles.loc[roles.Target==t]
        cc=configs.loc[configs.Target==t]; mm=mapping.loc[mapping.Target==t]; ss=selected.loc[selected.Target==t]; ii=inner.loc[inner.Target==t]
        audit.check(t+' all structure count',len(st)==340*30 and len(cc)==150)
        audit.check(t+' all role count',len(rr)==340*10 and len(mm)==50 and len(bs)==340*2)
        original=pd.concat([st,bs],ignore_index=True)
        # Verify role identities and values against original prediction data.
        source=original.set_index(['Model_ID']+KEY)
        audit.check(t+' source identity unique',source.index.is_unique)
        rolecheck=rr.merge(mm[['Outer_Fold','Model_Role','Model_ID']],on=['Outer_Fold','Model_Role'],suffixes=('','_selected'),validate='many_to_one')
        audit.check(t+' role mapping complete',len(rolecheck)==len(rr) and rolecheck.Model_ID.eq(rolecheck.Model_ID_selected).all())
        ref=source.reindex(pd.MultiIndex.from_frame(rr[['Model_ID']+KEY]))
        audit.check(t+' role prediction equals original',close(ref.Predicted,rr.Predicted) and close(ref.Observed,rr.Observed))
        for f in range(1,6):
            z=ss.loc[ss.Outer_Fold==f].set_index('Model_Role'); b=ii.loc[(ii.Outer_Fold==f)&(ii.Inner_Fold==0)]
            # Pooled baseline marker is 0; if other marker, use N matching pooled role.
            if len(b)!=2:
                b=ii.loc[(ii.Outer_Fold==f)&(ii.N==int(z.loc['Best_ML','N']))]
            audit.check(t+' baseline inner candidates fold '+str(f),len(b)==2 and set(b.Algorithm)=={'lag1','roll3'})
            b=b.set_index('Algorithm'); bl='lag1' if b.loc['lag1','RMSE']<=b.loc['roll3','RMSE']+TIE else 'roll3'
            candidates=cc.loc[cc.Outer_Fold==f].copy()
            audit.check(t+' all inner structure winners fold '+str(f),len(candidates)==30 and candidates.Metric_Status.eq('SUCCESS').all() and np.isfinite(candidates.RMSE).all())
            remaining=candidates.copy();ordered=[]
            while len(remaining):
                mn=remaining.RMSE.min();tie=remaining.loc[remaining.RMSE<=mn+TIE].sort_values(['MAE','Feature_N','Candidate_ID','Algorithm','Feature_Group']);ordered.extend(tie.Model_ID.tolist());remaining=remaining.loc[~remaining.Model_ID.isin(tie.Model_ID)]
            def inner_best(cand):
                return next(mid for mid in ordered if mid in set(cand.Model_ID))
            candidates_for_roles={'Best_ML':candidates,'Best_Raw_ML':candidates.loc[candidates.Feature_Group!='H-only'],'Best_H_only_ML':candidates.loc[candidates.Feature_Group=='H-only']}
            candidates_for_roles.update({'Best_'+g:candidates.loc[candidates.Feature_Group==g] for g in GROUPS})
            audit.check(t+' best roles inner-only fold '+str(f),all(z.loc[r,'Model_ID']==inner_best(cand) for r,cand in candidates_for_roles.items()))
            bm=z.loc['Best_ML']; bh=z.loc['Best_Historical_Baseline']; sp=z.loc['Selected_Predictor']
            audit.check(t+' inner baseline choice fold '+str(f), bh.Algorithm==bl and close(bh.RMSE,b.loc[bl,'RMSE']))
            chosen=bh.Model_ID if bh.RMSE<=1.01*min(bm.RMSE,b.loc['lag1','RMSE'],b.loc['roll3','RMSE']) else bm.Model_ID
            audit.check(t+' selected predictor fold '+str(f),sp.Model_ID==chosen and set(z.Selected_By)=={'inner_only'})
        for method in METHODS+['Best_'+g for g in GROUPS]:
            if method in GROUPS:
                v=st.loc[(st.Feature_Group==method)&(st.Algorithm==FIXED[t])].copy()
                c0=cc.loc[(cc.Feature_Group==method)&(cc.Algorithm==FIXED[t])].copy()
                audit.check(t+' '+method+' fixed identity',len(c0)==5 and v.merge(c0[['Outer_Fold','Model_ID']],on=['Outer_Fold','Model_ID'],validate='many_to_one').shape[0]==len(v))
                fixed_configs.append(c0)
                comparison=method+'|'+FIXED[t]
            elif method in ('lag1','roll3'):
                v=bs.loc[bs.Algorithm==method].copy(); comparison='Historical_Baseline|'+method
            else:
                v=rr.loc[rr.Model_Role==method].copy(); comparison=method
            v=v.sort_values('Calendar_Day').reset_index(drop=True)
            matched, detail = sample_identity_matches(v, expected)
            audit.check(t+' '+method+' identity',matched,detail)
            audit.check(t+' '+method+' observed',close(v.Observed,dd.Observed))
            if method in ('lag1','roll3'):
                audit.check(t+' '+method+' actual history source',close(v.Predicted,dd[t+'_'+method]))
            for f in [0,1,2,3,4,5]:
                q=v if f==0 else v.loc[v.Outer_Fold==f]
                out=calculate_metrics(q.Observed,q.Predicted)
                r=(pooled if f==0 else foldm)
                mask=(r.Target==t)&(r.Comparison_ID==comparison)
                if f: mask &= r.Outer_Fold==f
                match=r.loc[mask]
                audit.check('{} {} fold {} metrics'.format(t,method,f),len(match)==1 and compare_metrics(out,match.iloc[0]))
                info={'Target':t,'Method':method,'Outer_Fold':f,'Algorithm':q.Algorithm.iloc[0] if q.Algorithm.nunique()==1 else 'Varies_by_fold','Model_ID':q.Model_ID.iloc[0] if q.Model_ID.nunique()==1 else 'Varies_by_fold',**out}
                (metrics if method in METHODS else group_metrics).append(info)
            if method in METHODS:
                full=full.merge(v[['Calendar_Day','Predicted','Model_ID']].rename(columns={'Predicted':method,'Model_ID':method+'_Model_ID'}),on='Calendar_Day',how='left',validate='one_to_one')
        audit.check(t+' all predictions paired',np.isfinite(full.loc[full.Common_Valid,METHODS].to_numpy(float)).all() and full.loc[~full.Common_Valid,METHODS].isna().all().all())
        all_calendar.append(full)
    return pd.concat(all_calendar,ignore_index=True),pd.DataFrame(qrows),pd.concat(fixed_configs,ignore_index=True),pd.DataFrame(metrics),pd.DataFrame(group_metrics)


def generate_calendar_block_indices(fold_lengths, block_length, repeats=REPEATS, seed=MASTER_SEED, first_calendar_day=1):
    """Return (zero-based index matrix, fold-level draw records).
    Each fold uses every possible noncircular contiguous calendar block as pool.
    Concatenate ceil(n/L) independently sampled blocks; truncate to n.
    Same index matrix is shared by every model/target. No valid-row compression.
    SeedSequence([seed, block_length]) makes block-length streams independent.
    """
    ensure_numpy()
    require(isinstance(block_length,int) and block_length>0 and repeats>0 and len(fold_lengths)>0,'invalid block settings')
    require(all(int(n)==n and n>=block_length for n in fold_lengths),'block length exceeds fold')
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),block_length]))
    arrays=[]; records=[]; offset=0
    for f,n0 in enumerate(fold_lengths,1):
        n=int(n0); k=(n+block_length-1)//block_length
        starts=rng.integers(0,n-block_length+1,size=(repeats,k))
        ix=(starts[:,:,None]+np.arange(block_length)[None,None,:]).reshape(repeats,-1)[:,:n]+offset
        arrays.append(ix)
        for b in range(repeats):
            records.append({'Block_Length':block_length,'Repeat':b+1,'Outer_Fold':f,'Fold_Calendar_N':n,'Candidate_Block_N':n-block_length+1,'Block_N':k,'Last_Block_Used_Length':n-(k-1)*block_length,'Start_Days_JSON':jsonstr((starts[b]+offset+first_calendar_day).astype(int).tolist()),'Drawn_Calendar_N':n})
        offset+=n
    return np.concatenate(arrays,axis=1),records

def calculate_bootstrap_metrics(y, predictions, indices):
    """Shared paired complete-observation mask. No model-specific omission.
    y shape (calendar,), predictions shape (calendar, methods), indices (B, calendar).
    Empty draws return NaN with N=0; do not redraw. All finite predictions required on observed dates.
    """
    ensure_numpy()
    y=np.asarray(y,float); p=np.asarray(predictions,float); ix=np.asarray(indices)
    require(y.ndim==1 and p.ndim==2 and len(y)==len(p) and ix.ndim==2 and np.issubdtype(ix.dtype,np.integer) and ix.size>0 and ix.min()>=0 and ix.max()<len(y),'invalid bootstrap arrays')
    good=np.isfinite(y)
    require(np.isfinite(p[good]).all(),'nonfinite prediction on valid date')
    e=np.zeros_like(p); e[good]=p[good]-y[good,None]
    # Count calendar multiplicity; no extra observation enters at a missing date.
    weights=np.zeros((len(ix),len(y)),dtype=np.int32)
    np.add.at(weights,(np.arange(len(ix))[:,None],ix),1)
    n=weights @ good.astype(np.int32)
    se=weights @ (e*e); ae=weights @ np.abs(e)
    denom=np.where(n>0,n,np.nan)[:,None]
    return {'N':n,'RMSE':np.sqrt(se/denom),'MAE':ae/denom,'MSE':se/denom}

def calculate_bootstrap_contrasts(metrics, coefficients, methods=METHODS):
    ensure_numpy()
    w=np.array([coefficients.get(m,0) for m in methods],float)
    delta_rmse=metrics['RMSE']@w; delta_mae=metrics['MAE']@w
    delta_mse=metrics['MSE']@w
    reference=next((k for k,v in coefficients.items() if v==1),None) if len(coefficients)==2 else None
    ref=metrics['RMSE'][:,methods.index(reference)] if reference else np.full(len(delta_rmse),np.nan)
    rel=np.divide(delta_rmse*100,ref,out=np.full(len(ref),np.nan),where=np.isfinite(ref)&(ref!=0))
    return delta_rmse,delta_mae,delta_mse,rel

def centered_block_bootstrap_test(observed_mean, resampled_means):
    """Two-sided centered empirical p, (1+exceedances)/(1+valid B)."""
    ensure_numpy()
    x=np.asarray(resampled_means,float); x=x[np.isfinite(x)]
    if not len(x) or not np.isfinite(observed_mean): return np.nan,0,len(x)
    # Equality at zero is included by >=, in particular identical predictions give p=1.
    exceed=int(np.sum(np.abs(x-observed_mean)>=abs(observed_mean)))
    return (1+exceed)/(len(x)+1),exceed,len(x)

def holm_adjustment(p_values):
    """Manual Holm step-down adjustment, preserving input order."""
    ensure_numpy(); p=np.asarray(p_values,float)
    require(p.ndim==1 and len(p)>0 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'invalid Holm p values')
    order=np.argsort(p,kind='mergesort'); adjusted=np.empty(len(p)); adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted

def calculate_ablation_contrasts(metrics, definitions):
    """Point effects by target and fold (0=pooled)."""
    rows=[]
    for (t,f), d in metrics.groupby(['Target','Outer_Fold'],sort=False):
        d=d.set_index('Method')
        for cid,(family,c) in definitions.items():
            ref=next((m for m,k in c.items() if k==1),None) if len(c)==2 else None
            alt=next((m for m,k in c.items() if k==-1),None) if len(c)==2 else None
            rr=sum(k*d.loc[m,'RMSE'] for m,k in c.items()); aa=sum(k*d.loc[m,'MAE'] for m,k in c.items())
            mse=sum(k*d.loc[m,'SSE']/d.loc[m,'N'] for m,k in c.items()) if ref else np.nan
            rows.append({'Target':t,'Outer_Fold':int(f),'Contrast_ID':cid,'Family':family,'Formula_JSON':jsonstr(c),'Reference':ref,'Alternative':alt,'N':int(d.N.iloc[0]),'Reference_RMSE':d.loc[ref,'RMSE'] if ref else np.nan,'Alternative_RMSE':d.loc[alt,'RMSE'] if alt else np.nan,'Reference_MAE':d.loc[ref,'MAE'] if ref else np.nan,'Alternative_MAE':d.loc[alt,'MAE'] if alt else np.nan,'Delta_RMSE':rr,'Delta_MAE':aa,'Mean_Squared_Loss_Difference':mse,'Relative_RMSE_Gain_pct':100*rr/d.loc[ref,'RMSE'] if ref and d.loc[ref,'RMSE']!=0 else np.nan})
    out=pd.DataFrame(rows)
    for name, col in [('RMSE','Delta_RMSE'),('MAE','Delta_MAE')]:
        sub=out.loc[out.Outer_Fold>0].copy(); sub['Win']=(sub[col]>TIE).astype(int); sub['Tie']=(sub[col].abs()<=TIE).astype(int); sub['Loss']=(sub[col]<-TIE).astype(int)
        counts=sub.groupby(['Target','Contrast_ID'])[['Win','Tie','Loss']].sum().rename(columns=lambda c:name+'_'+c+'_Folds').reset_index()
        out=out.merge(counts,on=['Target','Contrast_ID'],validate='many_to_one')
    return out

def direction(lo,hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):return 'Unavailable'
    if lo>0:return 'Positive'
    if hi<0:return 'Negative'
    return 'Includes_zero'

def summarize_distribution(values, prefix):
    x=np.asarray(values,float); x=x[np.isfinite(x)]
    if not len(x):return {prefix+k:np.nan for k in ['_Mean','_SD','_P025','_P50','_P975','_Positive_Proportion']}
    q=np.quantile(x,[.025,.5,.975])
    return {prefix+'_Mean':float(x.mean()),prefix+'_SD':float(x.std(ddof=1)) if len(x)>1 else np.nan,prefix+'_P025':q[0],prefix+'_P50':q[1],prefix+'_P975':q[2],prefix+'_Positive_Proportion':float((x>0).mean())}

def run_bootstrap(calendar, points, windows, audit):
    lens=[w['Test_End']-w['Test_Start']+1 for w in windows]; first=windows[0]['Test_Start']
    draw_rows=[]; metric_tables=[]; delta_tables=[]; summaries=[]; tests=[]; sample_n_rows=[]
    for L in BLOCKS:
        indices, records=generate_calendar_block_indices(lens,L,REPEATS,MASTER_SEED,first)
        draw_rows.extend(records)
        check_ix, _=generate_calendar_block_indices(lens,L,REPEATS,MASTER_SEED,first)
        audit.check('reproducible indices '+str(L),np.array_equal(indices,check_ix))
        offset=0
        for f,n in enumerate(lens,1):
            q=indices[:,offset:offset+n]; rec=[r for r in records if r['Outer_Fold']==f]
            reconstructed=np.asarray([np.concatenate([np.arange(s-first,s-first+L) for s in json.loads(r['Start_Days_JSON'])])[:n] for r in rec])
            audit.check('draw trace and boundary L{} fold{}'.format(L,f), np.array_equal(q,reconstructed) and q.min()>=offset and q.max()<offset+n and q.shape==(REPEATS,n));offset+=n
        for t in TARGETS:
            d=calendar.loc[calendar.Target==t].sort_values('Calendar_Day'); y=d.Observed.to_numpy(float); p=d[METHODS].to_numpy(float)
            res=calculate_bootstrap_metrics(y,p,indices); n=res['N']; repeat=np.arange(1,REPEATS+1)
            for b in [0,1,REPEATS//2,REPEATS-1]:
                ix=indices[b];good=np.isfinite(y[ix]);v=ix[good];err=p[v]-y[v,None]
                audit.check('direct bootstrap metric {} L{} B{}'.format(t,L,b+1),len(v)==n[b] and (len(v)==0 or (close(np.sqrt(np.mean(err**2,axis=0)),res['RMSE'][b]) and close(np.mean(np.abs(err),axis=0),res['MAE'][b]))))
            # row/column broadcast; one table with all method errors, not one sheet per method.
            metric_tables.append(pd.DataFrame({'Target':t,'Block_Length':L,'Repeat':np.repeat(repeat,len(METHODS)), 'Method':np.tile(METHODS,REPEATS),'Valid_N':np.repeat(n,len(METHODS)), 'Status':np.repeat(np.where(n>0,'SUCCESS','NO_VALID_RECORDS'),len(METHODS)), 'RMSE':res['RMSE'].ravel(),'MAE':res['MAE'].ravel(),'MSE':res['MSE'].ravel()}))
            sample_n_rows.append({'Target':t,'Block_Length':L,'Requested_B':REPEATS,'Valid_B':int((n>0).sum()),'Failed_B':int((n==0).sum()),'Valid_N_Min':int(n.min()),'Valid_N_Max':int(n.max()),'Valid_N_Mean':float(n.mean()),'Valid_N_P025':float(np.quantile(n,.025)),'Valid_N_P975':float(np.quantile(n,.975))})
            p0=points.loc[(points.Target==t)&(points.Outer_Fold==0)].set_index('Contrast_ID')
            cache={}
            for cid,(family,coef) in CONTRASTS.items():
                rm,ma,ms,rel=calculate_bootstrap_contrasts(res,coef);cache[cid]=(rm,ma)
                if cid not in PRIMARY: ms=np.full(REPEATS,np.nan)
                delta_tables.append(pd.DataFrame({'Target':t,'Block_Length':L,'Repeat':repeat,'Contrast_ID':cid,'Valid_N':n,'Status':np.where(n>0,'SUCCESS','NO_VALID_RECORDS'),'Delta_RMSE':rm,'Delta_MAE':ma,'Relative_RMSE_Gain_pct':rel,'Mean_Squared_Loss_Difference':ms}))
                point=p0.loc[cid]; s={'Target':t,'Block_Length':L,'Contrast_ID':cid,'Family':family,'Requested_B':REPEATS,'Valid_B':int(np.isfinite(rm).sum()),'Failed_B':int((~np.isfinite(rm)).sum()),'Point_Delta_RMSE':point.Delta_RMSE,'Point_Delta_MAE':point.Delta_MAE,'Point_Relative_RMSE_Gain_pct':point.Relative_RMSE_Gain_pct,'Relative_Valid_B':int(np.isfinite(rel).sum()),**summarize_distribution(rm,'RMSE'),**summarize_distribution(ma,'MAE'),**summarize_distribution(rel,'Relative')}
                s['RMSE_CI_Direction']=direction(s['RMSE_P025'],s['RMSE_P975']); s['MAE_CI_Direction']=direction(s['MAE_P025'],s['MAE_P975'])
                summaries.append(s)
                if cid in PRIMARY:
                    baseline='lag1' if cid=='ML_vs_lag1' else 'roll3';good=np.isfinite(y)
                    loss=(p[good,METHODS.index(baseline)]-y[good])**2-(p[good,METHODS.index('Best_ML')]-y[good])**2
                    obs=float(loss.mean());audit.check(t+' '+cid+' observed loss '+str(L),close(obs,point.Mean_Squared_Loss_Difference))
                    pval,count,bvalid=centered_block_bootstrap_test(obs,ms)
                    tests.append({'Target':t,'Block_Length':L,'Contrast_ID':cid,'Baseline':baseline,'T_Observed_Mean_Squared_Loss_Difference':obs,'Bootstrap_Mean_Uncentered':float(np.nanmean(ms)) if bvalid else np.nan,'Bootstrap_Mean_Centered':float(np.nanmean(ms-obs)) if bvalid else np.nan,'Exceedance_Count':count,'Valid_B':bvalid,'Failed_B':REPEATS-bvalid,'P_Raw':pval,'Delta_RMSE':point.Delta_RMSE,'Delta_MAE':point.Delta_MAE,'Relative_RMSE_Gain_pct':point.Relative_RMSE_Gain_pct,'RMSE_CI_Lower':s['RMSE_P025'],'RMSE_CI_Upper':s['RMSE_P975'],'Primary_Holm_Family':L==MAIN_BLOCK})
            for i,label in enumerate(['RMSE','MAE']):
                audit.check('bootstrap I identity {} {} {}'.format(t,L,label),close(cache['I'][i],cache['Delta_M1'][i]-cache['Delta_M0'][i]) and close(cache['I'][i],cache['Delta_H1'][i]-cache['Delta_H0'][i]))
        LOG.info('块长%d天：%d组配对重采样已完成',L,REPEATS)
    draw=pd.DataFrame(draw_rows); bm=pd.concat(metric_tables,ignore_index=True); bd=pd.concat(delta_tables,ignore_index=True); summary=pd.DataFrame(summaries); test=pd.DataFrame(tests)
    audit.check('bootstrap table counts',len(draw)==30000 and len(bm)==240000 and len(bd)==240000 and len(summary)==120 and len(test)==24)
    audit.check('bootstrap unique keys',not draw.duplicated(['Block_Length','Repeat','Outer_Fold']).any() and not bm.duplicated(['Target','Block_Length','Repeat','Method']).any() and not bd.duplicated(['Target','Block_Length','Repeat','Contrast_ID']).any())
    # Recalculate all interval and p summaries from the exact persisted detail tables.
    for (t,L,cid), d in bd.groupby(['Target','Block_Length','Contrast_ID'],sort=False):
        s=summary.loc[(summary.Target==t)&(summary.Block_Length==L)&(summary.Contrast_ID==cid)].iloc[0]
        good=d.Status.eq('SUCCESS')
        audit.check('summary from details {} {} {}'.format(t,L,cid),int(good.sum())==s.Valid_B and all(close(v,s[k]) for col,prefix in [('Delta_RMSE','RMSE'),('Delta_MAE','MAE'),('Relative_RMSE_Gain_pct','Relative')] for k,v in summarize_distribution(d[col],prefix).items()))
        if cid in PRIMARY:
            q=test.loc[(test.Target==t)&(test.Block_Length==L)&(test.Contrast_ID==cid)].iloc[0]
            pv,ex,nb=centered_block_bootstrap_test(q.T_Observed_Mean_Squared_Loss_Difference,d.Mean_Squared_Loss_Difference)
            audit.check('p from details {} {} {}'.format(t,L,cid),close(pv,q.P_Raw) and ex==q.Exceedance_Count and nb==q.Valid_B)
    return draw,bm,bd,summary,test,pd.DataFrame(sample_n_rows)

def apply_holm(test,audit):
    from statsmodels.stats.multitest import multipletests
    main=test.loc[test.Block_Length==MAIN_BLOCK].copy()
    audit.check('eight primary p values',len(main)==8 and np.isfinite(main.P_Raw).all())
    main=main.sort_values(['P_Raw','Target','Contrast_ID']).reset_index(drop=True)
    p=main.P_Raw.to_numpy();adj=holm_adjustment(p)
    reject,ref,_,_=multipletests(p,alpha=ALPHA,method='holm')
    audit.check('Holm independent implementation',close(adj,ref) and np.array_equal(adj<=ALPHA,reject))
    main['Holm_Rank']=np.arange(1,9);main['Holm_Multiplier']=np.arange(8,0,-1);main['P_Holm']=adj;main['Reject_H0']=adj<=ALPHA
    main['Direction']=np.where(main.Delta_RMSE>0,'ML_lower_error',np.where(main.Delta_RMSE<0,'ML_higher_error','Equal'))
    main['Alpha']=ALPHA
    return main

def summarize_statistical_evidence(summary,holm,points):
    rows=[]
    for (t,cid),d in summary.groupby(['Target','Contrast_ID'],sort=False):
        d=d.set_index('Block_Length'); main=d.loc[MAIN_BLOCK]; signs=[d.loc[L,'RMSE_CI_Direction'] for L in BLOCKS]; stable=len(set(signs))==1 and signs[1] in ('Positive','Negative')
        h=holm.loc[(holm.Target==t)&(holm.Contrast_ID==cid)]
        adj=float(h.iloc[0].P_Holm) if len(h) else np.nan
        if len(h):
            if adj<=ALPHA and stable and signs[1]=='Positive' and main.Point_Delta_RMSE>0: evidence='Stable_ML_improvement'
            elif adj<=ALPHA and stable and signs[1]=='Negative' and main.Point_Delta_RMSE<0: evidence='Stable_ML_worse'
            elif adj<=ALPHA and signs[1] in ('Positive','Negative'):evidence='Holm_reject_but_block_sensitive_or_direction_mismatch'
            else:evidence='Insufficient_primary_evidence'
        else:
            evidence=('Consistent_positive_exploratory_interval' if stable and signs[1]=='Positive' else 'Consistent_negative_exploratory_interval' if stable and signs[1]=='Negative' else 'Uncertain_or_block_sensitive_exploratory_interval')
        q=points.loc[(points.Target==t)&(points.Contrast_ID==cid)&(points.Outer_Fold==0)].iloc[0]
        rows.append({'Target':t,'Contrast_ID':cid,'Family':main.Family,'Point_Delta_RMSE':main.Point_Delta_RMSE,'Point_Delta_MAE':main.Point_Delta_MAE,'RMSE_CI_7d':signs[0],'RMSE_CI_14d':signs[1],'RMSE_CI_28d':signs[2],'Same_Nonzero_CI_Direction_All_Blocks':stable,'P_Holm_14d':adj,'RMSE_MAE_Point_Direction_Mismatch':bool(main.Point_Delta_RMSE*main.Point_Delta_MAE<0),'RMSE_Win_Folds':int(q.RMSE_Win_Folds),'Evidence':evidence,'Interpretation':'Primary Holm-controlled squared-loss test' if len(h) else 'Exploratory unadjusted pointwise interval; not formal significance'})
    return pd.DataFrame(rows)

def self_tests(audit):
    # Regression for Windows/NumPy integer widths and pandas Excel dtypes.
    left=pd.DataFrame({'Outer_Fold':np.array([1,1],dtype=np.int32),
                       'Sample_ID':np.array([349,350],dtype=np.int64),
                       'Date':pd.to_datetime(['2025-02-25','2025-02-26']),
                       'Calendar_Day':np.array([349,350],dtype=np.int32)})
    right=left.astype({'Outer_Fold':'int64','Sample_ID':'int32','Calendar_Day':'int64'})
    audit.check('synthetic identity dtype compatibility',not left.equals(right) and sample_identity_matches(left,right)[0])
    wrong=right.copy();wrong.loc[1,'Sample_ID']=351
    audit.check('synthetic identity wrong ID rejected',not sample_identity_matches(left,wrong)[0])
    wrong=right.copy();wrong.loc[1,'Date']+=pd.Timedelta(hours=1)
    audit.check('synthetic identity wrong date rejected',not sample_identity_matches(left,wrong)[0])
    audit.check('synthetic identity wrong length rejected',not sample_identity_matches(left,right.iloc[:1])[0])
    for label, wrong in [('fractional',right.assign(Sample_ID=[349.,350.5])),
                         ('missing',right.assign(Sample_ID=[349.,np.nan])),
                         ('duplicate',pd.concat([right.iloc[:1],right.iloc[:1]],ignore_index=True))]:
        rejected=False
        try: sample_identity_matches(left,wrong)
        except ValueError: rejected=True
        audit.check('synthetic identity '+label+' rejected',rejected)
    # Known identities and edge cases, independent of actual A2O predictions.
    ix,trace=generate_calendar_block_indices([5,6],3,8,13,10)
    y=np.arange(11,dtype=float); y[3]=np.nan
    p=np.column_stack([y+1,y+1,y+2]); res=calculate_bootstrap_metrics(y,p,ix)
    audit.check('synthetic identical prediction',close(res['RMSE'][:,0],res['RMSE'][:,1]) and centered_block_bootstrap_test(0,np.zeros(8))[0]==1)
    audit.check('synthetic ordered error',np.all(res['RMSE'][:,2]-res['RMSE'][:,0]>0) and close(res['RMSE'][:,2]-res['RMSE'][:,0],np.ones(8)))
    z=calculate_bootstrap_metrics(np.array([np.nan,1.]),np.array([[np.nan],[2.]]),np.array([[0,0],[1,1]]))
    audit.check('synthetic no-valid draw retained',z['N'].tolist()==[0,2] and np.isnan(z['RMSE'][0,0]) and z['RMSE'][1,0]==1)
    r=calculate_bootstrap_contrasts({'RMSE':np.array([[0.,1.]]),'MAE':np.array([[0.,1.]]),'MSE':np.array([[0.,1.]])},{'a':1,'b':-1},['a','b'])
    audit.check('synthetic zero denominator',np.isnan(r[3][0]) and r[0][0]==-1)
    audit.check('synthetic Holm',close(holm_adjustment([.03,.001,.02]),[.04,.003,.04]))
    audit.check('synthetic p finite correction',centered_block_bootstrap_test(1,[1,1,1])[0]==.25)


def make_figures(out, metrics, points, summary, holm, audit):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    import struct
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white'})
    directory=Path(out)/'figures';directory.mkdir(parents=True,exist_ok=True)
    records=[]
    colors={'Positive':'#277e70','Negative':'#b66b55','Includes_zero':'#7a8796','Unavailable':'#7a8796'}
    def save(fig,name):
        p=directory/name
        fig.tight_layout();fig.savefig(p,dpi=DPI,format='png',bbox_inches='tight',facecolor='white');plt.close(fig)
        with p.open('rb') as f:
            ok=f.read(8)==b'\x89PNG\r\n\x1a\n';dpi=None;size=None
            while True:
                header=f.read(8)
                if len(header)!=8:break
                n,tag=struct.unpack('>I4s',header)
                if tag in (b'IHDR',b'pHYs'):
                    data=f.read(n)
                    if tag==b'IHDR':size=struct.unpack('>II',data[:8])
                    else:
                        dx,dy,u=struct.unpack('>IIB',data);dpi=(dx*.0254,dy*.0254) if u==1 else None
                else:f.seek(n,1)
                f.seek(4,1)
                if tag==b'IDAT' or tag==b'IEND':break
        audit.check('PNG '+name,ok and size is not None and dpi is not None and close(dpi,[DPI,DPI],atol=.05,rtol=0),str(size)+' '+str(dpi))
        records.append({'file':'figures/'+name,'SHA256':sha256_file(p),'Pixel_Size':list(size),'DPI':list(dpi)})
    def panels():return plt.subplots(2,2,figsize=(9.2,6.4))
    def bar_methods(names, filename):
        fig,axs=panels()
        for t,ax in zip(TARGETS,axs.flat):
            d=metrics.loc[(metrics.Target==t)&(metrics.Outer_Fold==0)].set_index('Method').loc[names]
            x=np.arange(len(names));ax.bar(x-.17,d.RMSE,width=.34,label='RMSE',color='#4c789e');ax.bar(x+.17,d.MAE,width=.34,label='MAE',color='#8eb1a2');ax.set_xticks(x);ax.set_xticklabels([{'Best_ML':'ML','Best_Historical_Baseline':'Inner baseline','Selected_Predictor':'Selected'}.get(z,z) for z in names],rotation=22,ha='right');ax.set_title(SHORT[t]);ax.set_ylabel('Error (mg/L)');ax.legend(frameon=False,fontsize=8)
        save(fig,filename)
    def forest(ids,filename):
        fig,axs=panels()
        for t,ax in zip(TARGETS,axs.flat):
            d=summary.loc[(summary.Target==t)&(summary.Block_Length==MAIN_BLOCK)].set_index('Contrast_ID').loc[ids]
            ax.axvline(0,color='.5',ls='--',lw=.9)
            for i,(_,r) in enumerate(d.iterrows()):
                col=colors[r.RMSE_CI_Direction];ax.hlines(i,r.RMSE_P025,r.RMSE_P975,color=col,lw=2);ax.plot(r.Point_Delta_RMSE,i,'o',color=col,ms=4)
            ax.set_yticks(range(len(ids)));ax.set_yticklabels([z.replace('Delta_','').replace('ML_vs_','ML vs ') for z in ids]);ax.invert_yaxis();ax.set_title(SHORT[t]);ax.set_xlabel('RMSE gain (mg/L), 95% interval')
        save(fig,filename)
    bar_methods(GROUPS,'fixed_algorithm_performance.png')
    forest(['Delta_M0','Delta_M1','Delta_H0','Delta_H1'],'mechanism_history_ablation.png')
    forest(['I'],'nonadditive_gain.png')
    forest(['Delta_Raw','Delta_Hist_Lag1','Delta_Hist_Roll3'],'history_only_comparison.png')
    forest(list(PRIMARY),'ml_baseline_comparison.png')
    fig,ax=plt.subplots(figsize=(9,4.3));h=holm.copy();labels=[SHORT[t]+' / '+b for t,b in zip(h.Target,h.Baseline)];x=np.arange(len(h));ax.bar(x-.18,h.P_Raw,width=.36,color='#a4b5c6',label='Raw p');ax.bar(x+.18,h.P_Holm,width=.36,color='#4c789e',label='Holm p');ax.axhline(ALPHA,color='#aa5555',ls='--',label='0.05');ax.set_yscale('log');ax.set_ylim(min(h.P_Raw.min()/2,.02),1.2);ax.set_ylabel('Two-sided empirical p (log scale)');ax.set_xticks(x);ax.set_xticklabels(labels,rotation=30,ha='right');ax.legend(frameon=False);save(fig,'baseline_holm_tests.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        sub=summary.loc[(summary.Target==t)&summary.Contrast_ID.isin(PRIMARY)];ax.axvline(0,color='.5',ls='--',lw=.8)
        ticks=[];labs=[]
        for j,c in enumerate(PRIMARY):
            for k,L in enumerate(BLOCKS):
                r=sub.loc[(sub.Contrast_ID==c)&(sub.Block_Length==L)].iloc[0];y=j*4+k;col=colors[r.RMSE_CI_Direction];ax.hlines(y,r.RMSE_P025,r.RMSE_P975,color=col,lw=1.7);ax.plot(r.Point_Delta_RMSE,y,'o',color=col,ms=3.5);ticks.append(y);labs.append(('lag1' if j==0 else 'roll3')+' / '+str(L)+'d')
        ax.set_yticks(ticks);ax.set_yticklabels(labs);ax.invert_yaxis();ax.set_title(SHORT[t]);ax.set_xlabel('RMSE gain (mg/L)')
    save(fig,'block_length_sensitivity.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        for cid,col in zip(PRIMARY,['#4c789e','#b78955']):
            d=points.loc[(points.Target==t)&(points.Outer_Fold>0)&(points.Contrast_ID==cid)].sort_values('Outer_Fold');ax.plot(d.Outer_Fold,d.Delta_RMSE,'o-',color=col,label=cid.replace('ML_vs_','ML vs '))
        ax.axhline(0,color='.5',ls='--',lw=.8);ax.set_xticks(range(1,6));ax.set_xlabel('Outer fold');ax.set_ylabel('RMSE gain (mg/L)');ax.set_title(SHORT[t]);ax.legend(frameon=False,fontsize=8)
    save(fig,'outer_fold_delta.png')
    bar_methods(['Best_ML','Best_Historical_Baseline','Selected_Predictor'],'predictor_strategy_comparison.png')
    return records


def excel_value(v):
    if v is None or v is pd.NA or v is pd.NaT:return None
    if isinstance(v,np.generic):v=v.item()
    if isinstance(v,str) and not v:return None
    if isinstance(v,float) and not math.isfinite(v):return None
    if isinstance(v,pd.Timestamp):return v.to_pydatetime()
    return v

def write_workbook(path,tables):
    """Streaming row-wise xlsxwriter; memory bounded and no column loss."""
    import xlsxwriter
    path=Path(path);tmp=path.with_name(path.stem+'.tmp.xlsx')
    with xlsxwriter.Workbook(str(tmp),{'constant_memory':True,'strings_to_formulas':False,'strings_to_urls':False,'default_date_format':'yyyy-mm-dd'}) as wb:
        header=wb.add_format({'bold':True,'font_color':'white','bg_color':'#284A64','text_wrap':True,'valign':'vcenter'})
        number=wb.add_format({'num_format':'0.0000000000'})
        datefmt=wb.add_format({'num_format':'yyyy-mm-dd'})
        for name,df in tables.items():
            require(len(df)<1048576 and len(df.columns)<16385,'Excel limit '+name)
            ws=wb.add_worksheet(name);ws.freeze_panes(1,min(2,len(df.columns)));ws.set_row(0,32);ws.autofilter(0,0,len(df),len(df.columns)-1)
            for j,col in enumerate(df.columns):
                ws.write(0,j,str(col),header)
                width=min(60,max(12,len(str(col))+2))
                if col in ('Detail','Formula_JSON','Params_JSON','Start_Days_JSON','Missing_Days_JSON','Value','Interpretation') or str(col).endswith('Model_ID'):width=42
                ws.set_column(j,j,width,number if pd.api.types.is_float_dtype(df[col]) else None)
            for i,row in enumerate(df.itertuples(index=False,name=None),1):
                for j,v in enumerate(row):
                    v=excel_value(v)
                    if v is None:continue
                    if isinstance(v,datetime):ws.write_datetime(i,j,v,datefmt)
                    else:
                        if isinstance(v,str):require(len(v)<=32767,'Excel string too long: '+name)
                        ws.write(i,j,v)
    os.replace(str(tmp),str(path))


def verify_workbook(path,tables):
    """Read all headers/dimensions, all small tables, large-table row counts and endpoints."""
    import openpyxl
    wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        require(wb.sheetnames==list(tables),'Excel sheet names readback mismatch')
        for name,df in tables.items():
            ws=wb[name]
            require(ws.max_row==len(df)+1 and ws.max_column==len(df.columns),'Excel dimensions mismatch '+name)
            head=next(ws.iter_rows(min_row=1,max_row=1,values_only=True));require(list(head)==list(df.columns),'Excel header mismatch '+name)
            def equal(row,expected):
                for a,b in zip(row,expected):
                    b=excel_value(b)
                    if isinstance(b,(int,float)) and not isinstance(b,bool):
                        if a is None or not isinstance(a,(int,float)) or not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12):return False
                    elif a!=b:return False
                return True
            if len(df)<=5000:
                for row,expected in zip(ws.iter_rows(min_row=2,values_only=True),df.itertuples(index=False,name=None)):
                    require(equal(row,expected),'Excel data mismatch '+name)
            else:
                first=next(ws.iter_rows(min_row=2,max_row=2,values_only=True));require(equal(first,df.iloc[0].tolist()),'Excel first row mismatch '+name)
                last=None;count=0
                for row in ws.iter_rows(min_row=2,values_only=True):last=row;count+=1
                require(count==len(df) and equal(last,df.iloc[-1].tolist()),'Excel last row/count mismatch '+name)
    finally:wb.close()


def config_for(m):
    return {'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'FORMAL','Targets':TARGETS,'Fixed_Algorithms':FIXED,'Feature_Groups':GROUPS,'Methods':METHODS,'Contrasts':CONTRASTS,'Auxiliary_Contrasts':AUX,'Primary_Contrasts':list(PRIMARY),'Outer_Windows':m['Config']['Outer_Windows'],'Block_Lengths_Days':list(BLOCKS),'Main_Block_Length_Days':MAIN_BLOCK,'Repeats_Per_Block':REPEATS,'Master_Seed':MASTER_SEED,'Seed_Derivation':'SeedSequence([master_seed,block_length]); fold iteration 1..5','Bootstrap_Method':'within outer fold noncircular overlapping calendar moving blocks; replacement; concatenate; truncate to original fold length','Shared_Indices':'all targets and methods','Sample_Identity_Check':'exact Outer_Fold, Sample_ID, Date, Calendar_Day after validated int64/datetime64[ns] normalization; no rounding, truncation or duplicate keys','Missing_Policy':'retain calendar positions; common finite observations; fail unexpected missing predictions; no redraw empty replicate','CI_Method':'95% empirical percentile 0.025,0.975; NumPy linear interpolation default','P_Test':'two-sided mean paired squared loss; center bootstrap at observed mean; plus-one correction','Holm_Family':'14-day block; four targets x two baselines = 8 tests; other intervals exploratory','Alpha':ALPHA,'Fold_Win_Tolerance':TIE,'Relative_Gain':'100*(reference RMSE - alternative RMSE)/reference RMSE; zero denominator NA; I NA','Residual':'predicted minus observed','Negative_Predictions':'retain as in 03','Model_Training':False,'Model_Selection':False,'Model_Refit_Count':0,'Read_Inner_Parquet':False,'Read_Joblib':False,'Prior_04_Results_Reused':False,'Figure_Format':'png','Figure_DPI':DPI,'Figure_Background':'white','Inference_Scope':'conditional on fixed nested outer predictions; finite nonstationary time series; not refit or model-selection uncertainty; no causal interpretation'}


def run(root,figures=True):
    start=time.perf_counter();root=Path(root);versions=check_dependencies();audit=Audit();self_tests(audit)
    out=root/'outputs'/'04_ablation_baseline';out.mkdir(parents=True,exist_ok=True)
    write_json(out/MANIFEST,{'Run_Status':'RUNNING','Script_Version':VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat()})
    try:
        LOG.info('[1/6] 核查01—03数据血缘与正式结果')
        data,dynamic,m,pm,hashes,paths=load_nested_results(root,audit)
        config=config_for(m);config['Figures_Enabled']=bool(figures)
        LOG.info('[2/6] 对齐逐样本预测并复算点估计')
        cal,paired,fc,metrics,gmetrics=build_paired_calendar_table(data,dynamic,m,pm,audit)
        points=calculate_ablation_contrasts(metrics,{**CONTRASTS,**AUX})
        audit.check('point contrast count',len(points)==4*6*12)
        for (t,f),g in points.groupby(['Target','Outer_Fold']):
            d=g.set_index('Contrast_ID')
            for col in ('Delta_RMSE','Delta_MAE'):
                audit.check('point I identity {} {} {}'.format(t,f,col),close(d.loc['I',col],d.loc['Delta_M1',col]-d.loc['Delta_M0',col]) and close(d.loc['I',col],d.loc['Delta_H1',col]-d.loc['Delta_H0',col]))
        LOG.info('[3/6] 7/14/28天移动时间块Bootstrap（每种2000次）')
        draws,bm,bd,summary,tests,ns=run_bootstrap(cal,points,m['Config']['Outer_Windows'],audit)
        LOG.info('[4/6] 八项主检验Holm校正及证据汇总')
        holm=apply_holm(tests,audit);evidence=summarize_statistical_evidence(summary,holm,points)
        audit.check('evidence count',len(evidence)==40)
        sensitivity=summary.merge(tests[['Target','Block_Length','Contrast_ID','P_Raw']],on=['Target','Block_Length','Contrast_ID'],how='left',validate='one_to_one').merge(holm[['Target','Block_Length','Contrast_ID','P_Holm','Reject_H0']],on=['Target','Block_Length','Contrast_ID'],how='left',validate='one_to_one')
        sensitivity=sensitivity.merge(ns,on=['Target','Block_Length'],how='left',validate='many_to_one',suffixes=('','_Calendar'))
        main=sensitivity.loc[sensitivity.Block_Length==MAIN_BLOCK].copy()
        audit.check('main and sensitivity rows',len(main)==40 and len(sensitivity)==120 and sensitivity.P_Holm.notna().sum()==8)
        LOG.info('[5/6] 生成图件和整合Excel')
        images=make_figures(out,metrics,points,summary,holm,audit) if figures else []
        config_hash=fingerprint(config);script_hash=sha256_file(Path(__file__))
        settings={**config,'Config_Fingerprint':config_hash,'Script_SHA256':script_hash,'Input_Fingerprints':hashes,'Input_Paths':paths,'Dependency_Versions':versions,'Parent_Config_Fingerprint':m['Config_Fingerprint'],'Parent_Interface_Version':m['Interface_Version'],'Date_Range':pm['Date_Range'],'Readback_Scope':'all headers/dimensions; full small sheets; large detail row counts, first/last rows; statistical values verified in memory','Metrics_Sheet_Note':'05 and 06 include all paired methods; Method_Type distinguishes fixed algorithm from baselines and roles'}
        sr=pd.DataFrame([{'Setting':k,'Value':jsonstr(v) if isinstance(v,(dict,list,tuple,bool)) else v} for k,v in settings.items()])
        point0=points.loc[points.Outer_Fold==0].copy();pointf=points.loc[points.Outer_Fold>0].copy()
        tables={
            '01_运行设置':sr,
            '02_固定算法配置':fc,
            '03_配对样本核查':paired,
            '04_完整日历预测表':cal,
            '05_固定算法总体指标':metrics.loc[metrics.Outer_Fold==0].assign(Method_Type=lambda x:np.where(x.Method.isin(GROUPS),'Fixed_algorithm','Baseline_or_role')),
            '06_固定算法分折指标':metrics.loc[metrics.Outer_Fold>0].assign(Method_Type=lambda x:np.where(x.Method.isin(GROUPS),'Fixed_algorithm','Baseline_or_role')),
            '07_消融差值点估计':points.loc[points.Family.isin(['Mechanism','History'])].copy(),
            '08_非加性增益':points.loc[points.Contrast_ID=='I'].copy(),
            '09_Honly对照':points.loc[points.Family=='H-only'].copy(),
            '10_ML基线总体比较':point0.loc[point0.Contrast_ID.isin(PRIMARY)].copy(),
            '11_ML基线分折比较':pointf.loc[pointf.Contrast_ID.isin(PRIMARY)].copy(),
            '12_预测器策略比较':points.loc[points.Family=='Strategy_descriptive'].copy(),
            '13_各组最佳模型比较':gmetrics.assign(Note='Algorithm may vary; not fixed-algorithm ablation'),
            '14_Bootstrap抽样索引':draws,
            '15_Bootstrap误差明细':bm,
            '16_Bootstrap差值明细':bd,
            '17_主分析区间汇总':main,
            '18_基线统计检验':tests,
            '19_Holm校正结果':holm,
            '20_块长敏感性分析':sensitivity,
            '21_统计证据汇总':evidence,
            '22_方法与结果核查':pd.DataFrame(audit.rows),
        }
        book=out/WORKBOOK;write_workbook(book,tables)
        LOG.info('[6/6] Excel读回与结果指纹验证')
        verify_workbook(book,tables)
        manifest={'Run_Status':'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat(),'Script_SHA256':script_hash,'Config':config,'Config_Fingerprint':config_hash,'Input_Fingerprints':hashes,'Input_Paths':paths,'Nested_Config_Fingerprint':m['Config_Fingerprint'],'Output_Workbook':str(book.resolve()),'Workbook_SHA256':sha256_file(book),'Date_Range':pm['Date_Range'],'Paired_Calendar_Days':348,'Paired_Valid_Counts':{t:int(cal.loc[cal.Target==t,'Common_Valid'].sum()) for t in TARGETS},'Methods_Per_Target':len(METHODS),'Core_Contrast_Count':len(CONTRASTS)*4,'Auxiliary_Contrast_Count':len(AUX)*4,'Main_Holm_Test_Count':len(holm),'Bootstrap_Replicates_Total':len(BLOCKS)*REPEATS,'Bootstrap_Draw_Rows':len(draws),'Bootstrap_Metric_Rows':len(bm),'Bootstrap_Contrast_Rows':len(bd),'Bootstrap_Valid_Counts':ns.to_dict('records'),'Model_Refit_Count':0,'Worksheet_Rows':{k:len(v) for k,v in tables.items()},'Check_Count':len(audit.rows),'Readback_Verified':True,'Readback_Scope':settings['Readback_Scope'],'Dependency_Versions':versions,'Figures':images,'Elapsed_Seconds':time.perf_counter()-start}
        write_json(out/MANIFEST,manifest)
        LOG.info('SUCCESS | %d项核查通过 | %d个主检验 | %.1f秒',len(audit.rows),len(holm),manifest['Elapsed_Seconds'])
        LOG.info('\n%s',holm[['Target','Baseline','Delta_RMSE','P_Raw','P_Holm','Reject_H0']].to_string(index=False))
        return manifest
    except Exception as exc:
        write_json(out/MANIFEST,{'Run_Status':'FAILED','Script_Version':VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat(),'Error':str(exc),'Check_Count':len(audit.rows),'Last_Check':audit.rows[-1] if audit.rows else None})
        raise


def load_ablation_results(output_dir,load_details=False):
    """Verify successful output and return manifest plus requested sheets for later analyses."""
    check_dependencies();d=Path(output_dir);m=read_json(d/MANIFEST)
    require(m.get('Run_Status')=='SUCCESS' and m.get('Readback_Verified') is True and m.get('Interface_Version')==INTERFACE_VERSION,'04 not a verified successful output')
    require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'],'04 fingerprint mismatch')
    require(sha256_file(Path(__file__))==m['Script_SHA256'],'04 script changed')
    names=['04_完整日历预测表','17_主分析区间汇总','19_Holm校正结果','20_块长敏感性分析','21_统计证据汇总']
    if load_details:names+=['14_Bootstrap抽样索引','15_Bootstrap误差明细','16_Bootstrap差值明细']
    return pd.read_excel(d/WORKBOOK,sheet_name=names,engine='openpyxl'),m


def main():
    parser=argparse.ArgumentParser(description='04 固定算法消融与历史基线统计检验')
    parser.add_argument('--root',type=Path,default=ROOT,help='项目根目录')
    parser.add_argument('--no-figures',action='store_true',help='显式跳过图件；统计方法不变')
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout)
    try:run(args.root,not args.no_figures)
    except Exception:
        LOG.exception('04运行失败，不发布SUCCESS清单');return 1
    return 0

if __name__=='__main__':
    sys.exit(main())
