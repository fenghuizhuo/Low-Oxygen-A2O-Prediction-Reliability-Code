# -*- coding: utf-8 -*-
"""11 | A2O retrospective risk stratification and decision boundaries.
Python 3.8+. Run in original 01--10 environment:
    python scripts/11_risk_stratification.py
    python scripts/11_risk_stratification.py --self-test
    python scripts/11_risk_stratification.py --smoke-test
No estimator fitting, no calibration fitting, no threshold selection, no optimization.
Formal mode requires the latest matching 10 script/manifest, not a hand-edited workbook.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse
import hashlib
import importlib
import json
import logging
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

VERSION='A2O_11_risk_stratification_v1.0.1'
INTERFACE_VERSION='A2O_risk_stratification_interface_v2'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'11_risk_stratification'
WORKBOOK='A2O_风险分层与综合验证结果.xlsx'
MANIFEST='risk_stratification_manifest.json'
DETAIL_STEM='risk_stratification_detail'
DETAIL_DATASET_COLUMN='Detail_Dataset'
ID,DAY,DATE='样本序号','Calendar_Day','Date'
KEYS=['Sample_ID',DAY,DATE,'Outer_Fold']
TP='eff.TP'; REF=.5
TARGETS=[TP,'eff.TN','eff.NH4+-N','eff.COD']
LIMITS=dict(zip(TARGETS,[.5,15.,5.,50.]))
OP=['Aerobic_DO','HRT','Anaerobic_Feed_Fraction','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
INF=['Inf.TP','Inf.COD','Inf.NH4+-N','Inf.TN']
HIST=['Lag%d_%s'%(i,k) for i in (1,2,3) for k in ('Source_ID','Source_Date','Age_Days','Source_Value')]
BLOCKS=[14,7,28]; REPEATS=2000; SEED=20260620; MIN_N=10; DPI=600
POLICIES=['Raw','Operation_AD','Operation_AD_Quality','Full_Conditional']
SENS=['Full_P90','Full_Model_P99','Full_Operation_Max']
TIME_STATUS='Unverified_date_only'; DEPLOYMENT='Not_verified'
REG='regression_threshold'; MAIN='main_classification'; CAL='calibrated_classification'
BEST='Best_Direct_Classifier'; SINGLE='Inf.TP_only_Logistic'
METHODS_10=[REG+'|'+r+'|Concentration_0.5' for r in ['Regression_Best_ML','Regression_Selected','Lag1_Baseline','Roll3_Baseline']]+[REG+'|Training_Majority|Native',MAIN+'|'+BEST+'|Native',MAIN+'|'+SINGLE+'|Native']+[CAL+'|'+r+'|'+p for r in [BEST,SINGLE] for p in ['Native','Calibrated_0.5','Recall_Target']]+[CAL+'|Proper_Training_Prevalence|Native']
INT_IDS=['interval_regression|'+m+'|'+str(l) for m in ['Selected_Predictor','roll3'] for l in [90,95]]
LOG=logging.getLogger('A2O.11')


def require(ok,msg):
    if not bool(ok):raise ValueError(msg)


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def js(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(x):return hashlib.sha256(js(x).encode('utf-8')).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,float),np.asarray(b,float),atol=tol,rtol=tol,equal_nan=True))


class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append(dict(Check=name,Status='PASS' if bool(ok) else 'FAIL',Detail=str(detail)))
        require(ok,name+': '+str(detail))


def flag(s,missing=True):
    require(s.dropna().isin([True,False,0,1]).all(),'非法布尔字段 '+str(s.name))
    return s.fillna(missing).astype(bool).to_numpy()


def ratio(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    out=np.full(a.shape,np.nan);np.divide(a,b,out=out,where=b>0)
    return float(out) if out.ndim==0 else out


def evidence(n,pos=None):
    if n==0:return 'Not_evaluable_empty'
    if n<MIN_N:return 'Descriptive_small_N'
    if pos is not None and pos in (0,n):return 'Descriptive_single_class'
    return 'Descriptive'


def identity(frame):
    return fingerprint([[int(i),pd.Timestamp(d).date().isoformat(),int(k)] for i,d,k in frame[[ID,DATE,DAY]].itertuples(index=False,name=None)])


def deps(fmt):
    pkgs={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','Pillow':'PIL'}
    if fmt=='parquet':pkgs['pyarrow']='pyarrow'
    d={'Python':platform.python_version()}
    for p,m in pkgs.items():
        try:importlib.import_module(m);d[p]=version(p)
        except Exception as e:raise RuntimeError('依赖不可用 '+p+'；保留原项目环境: '+str(e)) from e
    return d


# ---------- upstream lineage: no deserialization of model packages ----------
def load_project_context(root,audit,versions):
    root=Path(root).resolve();sys.path.insert(0,str(root/'scripts'))
    c=importlib.import_module('10_TP_risk_classification')
    audit.check('10模块位置和接口',Path(c.__file__).resolve()==(root/'scripts'/'10_TP_risk_classification.py').resolve() and c.INTERFACE_VERSION=='A2O_TP_risk_classification_interface_v1')
    ctx=c.load_project_context(root,audit,versions,strict_environment=True)
    directory=root/'outputs'/'10_TP_risk_classification'
    m=c.load_classification_results(directory,load_tables=False,verify_details=True,verify_models=True)
    audit.check('10正式完整结果',m['Config']['Mode']=='FORMAL' and m['Initial_Fit_Count']==8700 and m['Extra_Seed_Fit_Count']==1800 and m['Structure_Selection_Count']==160 and m['TP_Risk_Interface_Count']==4760 and m['Outer_Sample_Count']==340 and m['Risk_Method_Count']==14 and m['Regression_Refit_Count']==0 and len(m['Model_Packages'])==10)
    for k,v in ctx['hashes'].items():audit.check('10血缘 '+k,m['Fingerprints'].get(k)==v)
    paths={'TP_Risk_Classification_Script_SHA256':root/'scripts'/'10_TP_risk_classification.py','TP_Risk_Classification_Workbook_SHA256':directory/c.WORKBOOK,'TP_Risk_Classification_Manifest_SHA256':directory/c.MANIFEST}
    for k,r in m['Detail_Files'].items():paths['10_Detail_'+k]=directory/r['File']
    for i,r in enumerate(m['Model_Packages']):paths['10_Model_'+str(i+1)]=directory/r['File']
    ctx['paths'].update(paths);ctx['hashes'].update({k:sha256_file(p) for k,p in paths.items()});ctx['cm']=m;ctx['cls']=c
    ctx['um']=ctx['um_module'];ctx['outer_windows']=ctx['pm']['Outer_Windows'];ctx['cal_windows']=ctx['um'].make_calibration_windows(ctx['days'],ctx['outer_windows'])
    audit.check('10校准时间与07一致',m['Config']['Outer_Windows']==ctx['outer_windows'] and m['Config']['Calibration_Windows']==ctx['cal_windows'])
    ctx['formal_lineage']=True
    return ctx


def load_tables(ctx,audit):
    """Read only declared upstream workbooks. Review-mode tests may inject verified local copies."""
    paths=ctx['paths']
    def read(key,names):return pd.read_excel(paths[key],sheet_name=names,engine='openpyxl')
    ctx['g6']=read('Generalization_Workbook_SHA256',['03_逐样本泛化分析','05_进水分层阈值'])
    ctx['g7']=read('Prediction_Uncertainty_Workbook_SHA256',['19_外层预测区间','27_TP风险接口','47_TP风险分折与总体'])
    ctx['g10']=read('TP_Risk_Classification_Workbook_SHA256',['35_TP分类风险接口','44_训练进水分层参照','17_分类总体指标','37_全过程核查','46_明细文件索引'])
    ctx['g1']=read('Audit_Workbook_SHA256',['12_参考限值统计'])
    ctx['g8']=read('Model_Interpretation_Workbook_SHA256',['32_综合解释证据'])
    ctx['g9']=read('Conditional_Response_Workbook_SHA256',['35_响应证据等级','37_二维支持诊断汇总'])
    if ctx.get('formal_lineage'):
        audit.check('10核查表完整',len(ctx['g10']['37_全过程核查'])==ctx['cm']['Check_Count'] and ctx['g10']['37_全过程核查'].Status.eq('PASS').all())
        for r in ctx['g10']['46_明细文件索引'].itertuples(index=False):
            d=next((v for v in ctx['cm']['Detail_Files'].values() if v['File']==r.File),None)
            audit.check('10明细索引 '+r.File,d is not None and int(d['Rows'])==int(r.Rows) and d['SHA256']==r.SHA256)
    return ctx


# ---------- sample identity and stratification ----------
def outer_master(frame,target,windows):
    rows=[]
    for w in windows:
        q=frame.loc[frame[DAY].between(w['Test_Start'],w['Test_End'])].copy()
        q['Outer_Fold']=w['Fold'];rows.append(q)
    d=pd.concat(rows,ignore_index=True).sort_values(DAY).reset_index(drop=True).rename(columns={ID:'Sample_ID'})
    d[DATE]=pd.to_datetime(d[DATE]);d['Target']=target;d['Observed']=d[target];d['Actual_Exceedance']=(d.Observed>LIMITS[target]).astype(int)
    require(not d.Sample_ID.duplicated().any() and not d[DAY].duplicated().any() and np.isfinite(d.Observed).all(),'主样本身份或实测值非法')
    for i in (1,2,3):require((d['Lag%d_Source_ID'%i]<d.Sample_ID).all() and (pd.to_datetime(d['Lag%d_Source_Date'%i])<d[DATE]).all(),'历史来源非法')
    return d


def check_population(q,master,audit,name):
    q=q.sort_values(DAY).reset_index(drop=True);m=master.sort_values(DAY).reset_index(drop=True)
    # 03 stores ISO date strings; 02/06/07/10 use Excel datetimes. Normalize before identity comparison.
    q[DATE]=pd.to_datetime(q[DATE],errors='raise');m[DATE]=pd.to_datetime(m[DATE],errors='raise')
    audit.check(name+' 样本唯一及一致',len(q)==len(m) and not q.duplicated(KEYS).any() and q[KEYS].equals(m[KEYS]))
    audit.check(name+' 实测浓度',close(q.Observed,m.Observed))
    if 'Actual_Exceedance' in q:audit.check(name+' 标签',np.array_equal(q.Actual_Exceedance,m.Actual_Exceedance))
    for c in ['Aerobic_DO','Inf.TP','Lag1_Source_ID','Lag1_Age_Days']:
        if c in q:audit.check(name+' '+c,close(q[c],m[c]))
    return q


def levels(v,q1,q2):
    v=np.asarray(v,float);return np.where(~np.isfinite(v)|~np.isfinite(q1)|~np.isfinite(q2),'Unknown',np.where(v<=q1,'Low',np.where(v<=q2,'Middle','High')))


def tp_band(v):return np.select([v<=.3,v<=.5,v<=.7,v<=1.],['<=0.3','(0.3,0.5]','(0.5,0.7]','(0.7,1.0]'],default='>1.0')


def build_stratification_references(ctx,master,audit):
    frame=ctx['data'][TP].sort_values(DAY).reset_index(drop=True);refs=[];lookup={}
    for w in ctx['cal_windows']:
        f=w['Fold']
        for scope,end in [('Common_Outer_Train',w['Train_End']),('Proper_Train',w['Proper_End'])]:
            tr=frame[frame[DAY].between(w['Train_Start'],end)].copy();x=tr['Inf.TP'].dropna().to_numpy(float);q1,q2=np.quantile(x,[1/3,2/3]) if len(x) else (np.nan,np.nan)
            row=dict(Reference_Scope=scope,Outer_Fold=f,Train_Start=w['Train_Start'],Train_End=end,Training_N=len(tr),Observed_Train_N=len(x),Q1=q1,Q2=q2,Coincident_Thresholds=bool(q1==q2),Training_Sample_Hash=identity(tr))
            refs.append(row);lookup[(f,end)]=(row,tr)
    ref=pd.DataFrame(refs)
    q6=ctx['g6']['05_进水分层阈值'];q6=q6[q6.Target==TP].sort_values('Outer_Fold');a=ref[ref.Reference_Scope=='Common_Outer_Train'].sort_values('Outer_Fold')
    audit.check('06实测进水三分位复算',close(q6[['Q1','Q2','Observed_Train_N']],a[['Q1','Q2','Observed_Train_N']]))
    for r in ctx['g10']['44_训练进水分层参照'].itertuples(index=False):
        w=ctx['cal_windows'][int(r.Outer_Fold)-1];end=w['Proper_End'] if r.Stream_ID==CAL else w['Train_End'];a,_=lookup[(int(r.Outer_Fold),end)]
        audit.check('10训练分层 '+r.Model_ID,r.Training_Sample_Hash==a['Training_Sample_Hash'] and close([r.Inf_TP_Q1_3,r.Inf_TP_Q2_3,r.Inf_TP_Observed_N,r.Training_N],[a['Q1'],a['Q2'],a['Observed_Train_N'],a['Training_N']]))
    q=ctx['g6']['03_逐样本泛化分析'];q=q[(q.Target==TP)&(q.Model_Role=='Best_ML')].copy();q=check_population(q,master,audit,'06 TP Best_ML')
    d=master.copy();d['Common_Operation_AD']=q.Op_Support_P95.to_numpy();d['Common_Op_Constant_Novelty']=flag(q.Op_Constant_Level_Novelty)
    d['Common_Operation_Pass']=d.Common_Operation_AD.isin(['Exact','Neighbor'])&~d.Common_Op_Constant_Novelty
    d['Common_Seen_Operation']=q.Seen_Operation.to_numpy();d['Common_Influent_Level']='Unknown'
    for w in ctx['outer_windows']:
        f=w['Fold'];a,tr=lookup[(f,w['Train_End'])];ix=d.Outer_Fold==f
        d.loc[ix,'Common_Influent_Level']=levels(d.loc[ix,'Inf.TP'],a['Q1'],a['Q2'])
        seen=np.where(d.loc[ix,'Operation_Combination_ID'].isin(tr.Operation_Combination_ID),'Seen','Unseen')
        audit.check('06已见工况复算 '+str(f),np.array_equal(seen,d.loc[ix,'Common_Seen_Operation']))
    audit.check('06进水分层逐样本',np.array_equal(d.Common_Influent_Level,q.Influent_Level))
    d['DO_Group']=np.where(d.Aerobic_DO<=2,'Low_DO','Higher_DO');d['History_Age_Group']=np.where(d.Lag1_Age_Days==1,'1d','>1d')
    for k in (3,7,14):d['Transition_%dd_Group'%k]=np.where(d['Transition_%dd'%k].isna(),'Unknown',np.where(d['Transition_%dd'%k]==1,'Transition','Other_days'))
    d['TP_Severity']=tp_band(d.Observed.to_numpy());d['Time_Availability_Status']=TIME_STATUS;d['Deployment_Status']=DEPLOYMENT
    return d,ref,lookup


def attach_strata(q,master,lookup,train_end_col,audit,name,verify_hash=True):
    q=q.copy();meta=['Common_Influent_Level','Common_Seen_Operation','Common_Operation_AD','Common_Operation_Pass','DO_Group','History_Age_Group','Transition_3d_Group','Transition_7d_Group','Transition_14d_Group','TP_Severity']
    # master is one row per sample. Never merge two multi-method long tables.
    for c in meta:
        if c in q:q=q.drop(columns=c)
    q=q.merge(master[KEYS+meta],on=KEYS,how='left',validate='many_to_one')
    audit.check(name+' 分层连接无丢失',q.Common_Influent_Level.notna().all())
    q['Stream_Influent_Level']='Unknown';q['Stream_Seen_Operation']='Unknown';q['Stratum_Training_Sample_Hash']=''
    for (f,end),ix in q.groupby(['Outer_Fold',train_end_col],sort=False).groups.items():
        row,tr=lookup[(int(f),int(end))];sub=q.loc[ix]
        if verify_hash:audit.check(name+' 训练身份 '+str((f,end)),sub.Training_Sample_Hash.eq(row['Training_Sample_Hash']).all())
        x=master.set_index('Sample_ID').loc[sub.Sample_ID,'Inf.TP'].to_numpy(float)
        q.loc[ix,'Stream_Influent_Level']=levels(x,row['Q1'],row['Q2']);q.loc[ix,'Stream_Seen_Operation']=np.where(sub.Operation_Combination_ID.isin(tr.Operation_Combination_ID),'Seen','Unseen');q.loc[ix,'Stratum_Training_Sample_Hash']=row['Training_Sample_Hash']
        q.loc[ix,'Stratum_Q1']=row['Q1'];q.loc[ix,'Stratum_Q2']=row['Q2']
    if 'Seen_Operation' in q:audit.check(name+' 已见工况复算',np.array_equal(q.Seen_Operation,q.Stream_Seen_Operation))
    if 'Influent_Level' in q:audit.check(name+' 进水分层复算',np.array_equal(q.Influent_Level,q.Stream_Influent_Level))
    return q


def check_method_identity(q,ctx,audit,interval=False):
    for (mid,f),g in q.groupby(['Model_ID','Outer_Fold']):
        for col in ['Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID','Preprocessor_ID','Feature_Group','Algorithm','Candidate_ID']:
            audit.check(str(mid)+' '+col+' 唯一',g[col].nunique(dropna=False)==1)
        w=ctx['cal_windows'][int(f)-1];proper=interval or g.Stream_ID.iloc[0]==CAL
        e=w['Proper_End'] if proper else w['Train_End'];train=ctx['data'][TP];tr=train[train[DAY].between(1,e)]
        audit.check(str(mid)+' 训练指纹',g.Training_Sample_Hash.eq(identity(tr)).all() and e<g[DAY].min())
        if interval or (proper and g.Algorithm.iloc[0]!='Training_prevalence'):
            ca=train[train[DAY].between(w['Calibration_Start'],w['Calibration_End'])];audit.check(str(mid)+' 校准指纹',g.Calibration_Sample_Hash.eq(identity(ca)).all() and w['Calibration_End']<g[DAY].min())
        else:audit.check(str(mid)+' 无校准标记',g.Calibration_Sample_Hash.eq('Not-applicable').all())


def load_frozen_risk_predictions(ctx,master,lookup,audit):
    g7=ctx['g7'];iv=g7['27_TP风险接口'].copy();alliv=g7['19_外层预测区间'].copy();cl=ctx['g10']['35_TP分类风险接口'].copy()
    for q in (iv,alliv,cl):q[DATE]=pd.to_datetime(q[DATE])
    audit.check('07风险接口数量',len(iv)==1360 and set(iv.Method)=={'Selected_Predictor','roll3'} and set(iv.Level)=={90,95} and iv.Interval_Form.eq('Symmetric').all())
    audit.check('10风险接口数量',len(cl)==4760 and set(cl.Method)==set(METHODS_10))
    for (m,l),g in iv.groupby(['Method','Level']):check_population(g,master,audit,'07 '+m+' '+str(l))
    for m,g in cl.groupby('Method'):check_population(g,master,audit,'10 '+m)
    source=alliv[(alliv.Target==TP)&(alliv.Interval_Form=='Symmetric')].sort_values(['Method','Level',DAY]).reset_index(drop=True);z=iv.sort_values(['Method','Level',DAY]).reset_index(drop=True)
    audit.check('07风险与原区间一致',source[KEYS+['Method','Level','Model_ID','Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID']].equals(z[KEYS+['Method','Level','Model_ID','Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID']]) and close(source[['Observed','Predicted','Lower_Raw','Upper_Raw']],z[['Observed','Predicted','Lower_Raw','Upper_Raw']]))
    computed=ctx['um'].classify_tp_interval_risk(iv)
    for c in ['Raw_Risk_Class','Conditional_Risk_Class','AD_Low_Trust','Conditional_Low_Trust','Interval_Valid','Output_Abnormal']:
        audit.check('07风险规则复算 '+c,np.array_equal(computed[c],iv[c]))
    audit.check('07/10部署未验证',iv.Time_Availability_Status.eq(TIME_STATUS).all() and cl.Time_Availability_Status.eq(TIME_STATUS).all() and iv.Deployment_Status.eq(DEPLOYMENT).all() and cl.Deployment_Status.eq(DEPLOYMENT).all())
    check_method_identity(iv,ctx,audit,True);check_method_identity(cl,ctx,audit)
    # 03 frozen predictions: compare by role and exact model/sample identity, no refit.
    p=ctx['preds']['27_外层角色预测'];b=ctx['preds']['18_外层基线预测'];g6=ctx['g6']['03_逐样本泛化分析']
    for role,up in [('Regression_Best_ML','Best_ML'),('Regression_Selected','Selected_Predictor'),('Lag1_Baseline','lag1'),('Roll3_Baseline','roll3')]:
        q=cl[(cl.Stream_ID==REG)&(cl.Model_Role==role)].sort_values(DAY).reset_index(drop=True)
        s=(b[(b.Target==TP)&(b.Algorithm==up)] if up in ['lag1','roll3'] else p[(p.Target==TP)&(p.Model_Role==up)]);s=check_population(s,master,audit,'03 '+up)
        audit.check('10/03 '+role,np.array_equal(q.Model_ID,s.Model_ID) and close(q.Predicted_Concentration,s.Predicted) and np.array_equal(q.Predicted_Exceedance,s.Predicted_Exceedance))
        a=g6[(g6.Target==TP)&(g6.Model_Role==up)].sort_values(DAY).reset_index(drop=True)
        audit.check('10/06运行AD '+role,len(a)==len(q) and np.array_equal(q.Op_Support_P95,a.Op_Support_P95) and close(q.Op_Distance,a.Op_Distance))
        # 06 selected-role AD may be Not-requested; actual 10 model AD was independently reconstructed.
        ok=a.Model_Support_P95.ne('Not-requested');audit.check('10/06已评价输入AD '+role,np.array_equal(q.loc[ok,'Model_Support_P95'],a.loc[ok,'Model_Support_P95']) and close(q.loc[ok,'Model_Distance'],a.loc[ok,'Model_Distance']))
    for m,g in cl.groupby('Method'):
        score=g.Risk_Score.to_numpy(float);th=g.Classification_Threshold.to_numpy(float);p0=g.Predicted_Exceedance.to_numpy(float);valid=np.isfinite(score)&np.isfinite(th)
        p1=np.full(len(g),np.nan);op=g.Threshold_Operator.to_numpy();require(np.isin(op,['>','>=']).all(),'未知阈值比较符')
        p1[valid]=np.where(op[valid]=='>',score[valid]>th[valid],score[valid]>=th[valid]).astype(float)
        audit.check('10冻结阈值复算 '+m,close(p0,p1))
        ep=g.Evaluation_Probability.dropna().to_numpy(float);audit.check('10概率范围 '+m,np.isfinite(ep).all() and ((ep>=0)&(ep<=1)).all())
    iv=attach_strata(iv,master,lookup,'Proper_End',audit,'07');cl=attach_strata(cl,master,lookup,'Train_End_Day',audit,'10')
    iv['Risk_Method_ID']='interval_regression|'+iv.Method+'|'+iv.Level.astype(str);cl['Risk_Method_ID']=cl.Method
    return iv,cl,alliv


# ---------- selective risk policies; labels are never used by these functions ----------
def support_masks(d,op_col='Op_Support_P95',model_col='Model_Support_P95'):
    op=d[op_col].isin(['Exact','Neighbor']).to_numpy()&~flag(d.Op_Constant_Level_Novelty)
    baseline=d.Algorithm.isin(['lag1','roll3','Training_prevalence']).to_numpy()
    model=((~baseline)&d[model_col].eq('In-AD').to_numpy())|(baseline&d[model_col].eq('Not-applicable').to_numpy())
    model &= ~flag(d.Model_Constant_Level_Novelty)
    imp=pd.to_numeric(d.Imputation_Flag,errors='raise').to_numpy(float)
    require((~np.isfinite(imp)|((imp>=0)&(imp==np.floor(imp)))).all(),'插补计数非法')
    quality=np.isfinite(imp)&(imp==0)
    return op,model,quality


def apply_risk_support_policies(d,family,audit):
    d=d.copy();op,model,quality=support_masks(d)
    if family=='Interval':
        raw=d.Raw_Risk_Class.map({'Low':'Low','High':'High','Uncertain':'Uncertain'}).to_numpy();expected=d.Conditional_Risk_Class.to_numpy()
        valid=flag(d.Interval_Valid,False)&~flag(d.Output_Abnormal)
        output_name='Interval_reference_risk'
    else:
        pred=d.Predicted_Exceedance.to_numpy(float);require(np.isin(pred[np.isfinite(pred)],[0,1]).all(),'非法分类输出')
        valid=np.isfinite(pred)&flag(d.Classification_Valid,False)&~flag(d.Output_Abnormal)
        raw=np.where(valid,np.where(pred==1,'High','Low'),'Uncertain');expected=np.where(flag(d.Retrospective_Conditional_Trust_Flag,False),np.where(pred==1,'High','Low'),'Uncertain')
        output_name='Binary_prediction_with_abstention'
        audit.check('10完整限制规则复算',np.array_equal(valid&op&model&quality,flag(d.Retrospective_Conditional_Trust_Flag,False)))
    require(np.isin(raw,['Low','High','Uncertain']).all(),'风险类别错误')
    masks={'Raw':np.ones(len(d),bool),'Operation_AD':op,'Operation_AD_Quality':op&quality,'Full_Conditional':op&quality&model}
    for name,oc,mc in [('Full_P90','Op_Support_P90','Model_Support_P90'),('Full_Model_P99','Op_Support_P95','Model_Support_P99'),('Full_Operation_Max','Op_Support_Max','Model_Support_P95')]:
        oo,mm,qq=support_masks(d,oc,mc);masks[name]=oo&mm&qq
    audit.check(family+'完整限制与上游一致',np.array_equal(np.where(masks['Full_Conditional'],raw,'Uncertain'),expected))
    # Canonical codes low/high/uncertain are only an evaluation representation.
    # Binary labels exported separately; never call binary negatives interval-supported low risk.
    cols=KEYS+['Target','Observed','Actual_Exceedance','Risk_Method_ID','Stream_ID','Model_ID','Algorithm','Feature_Group','Candidate_ID','Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID','Preprocessor_ID','Op_Support_P95','Model_Support_P95','Op_Constant_Level_Novelty','Model_Constant_Level_Novelty','Imputation_Flag','Time_Availability_Status','Deployment_Status','Common_Influent_Level','Stream_Influent_Level','Common_Seen_Operation','Stream_Seen_Operation','Common_Operation_AD','Common_Operation_Pass','DO_Group','History_Age_Group','Transition_3d_Group','Transition_7d_Group','Transition_14d_Group','TP_Severity','Operation_Block_ID','Operation_Combination_ID']
    a=d[cols].copy();a['Family']=family;a['Judgment_Semantics']=output_name;a['Raw_Decision_Code']=raw;a['Output_Valid_For_Judgment']=valid;a['Operation_Pass']=op;a['Model_Pass_or_Not_Applicable']=model;a['Input_Quality_Pass']=quality;a['Model_AD_Not_Applicable']=d.Model_Support_P95.eq('Not-applicable');a['Model_AD_Applicable']=~a.Model_AD_Not_Applicable
    a['Point_Prediction']=d.Predicted if family=='Interval' else d.Predicted_Concentration;a['Lower_Raw']=d.Lower_Raw if family=='Interval' else np.nan;a['Upper_Raw']=d.Upper_Raw if family=='Interval' else np.nan;a['Evaluation_Probability']=d.Evaluation_Probability if family=='Classification' else np.nan;a['Risk_Score']=d.Risk_Score if family=='Classification' else np.nan;a['Threshold_Type']=d.Threshold_Type if family=='Classification' else 'Interval_'+d.Level.astype(str);a['Classification_Threshold']=d.Classification_Threshold if family=='Classification' else np.nan
    if family=='Interval':a['Upstream_Uncertainty_Reason']=d.Risk_Uncertainty_Reason
    else:a['Upstream_Uncertainty_Reason']=np.where(valid,'Valid_binary_output','Invalid_or_abnormal_output')
    a['Raw_Crossing']=((d.Interval_Position=='Crosses').to_numpy() if family=='Interval' else False)
    # Reason flags overlap. Sequential attrition is computed separately, not by summing flags.
    a['Reason_Operation_AD']=~op;a['Reason_Model_AD']=~model;a['Reason_Input_Quality']=~quality;a['Reason_Invalid_Output']=~valid
    parts=[]
    for pol,mask in masks.items():
        q=a.copy();q['Policy']=pol;q['Policy_Pass']=mask;q['Decision_Code']=np.where(mask,raw,'Uncertain')
        q['Risk_Judgment']=q.Decision_Code if family=='Interval' else q.Decision_Code.map({'Low':'Non_exceedance','High':'Exceedance','Uncertain':'Uncertain'})
        q['Is_Determinate']=q.Decision_Code.ne('Uncertain');q['Policy_Scope']='Primary' if pol in POLICIES else 'AD_sensitivity_descriptive'
        q['Deployment_Judgment']='Not_evaluable_unverified_input_time';parts.append(q)
    result=pd.concat(parts,ignore_index=True)
    audit.check(family+'拒绝判断不改变方向',((result.Decision_Code==result.Raw_Decision_Code)|result.Decision_Code.eq('Uncertain')).all())
    return result


# ---------- metrics: each denominator is explicit ----------
COUNT_FIELDS=['Low_Actual_Within_N','False_Safe_N','False_Alarm_N','High_Actual_Exceedance_N','Uncertain_Actual_Within_N','Uncertain_Actual_Exceedance_N']


def risk_metrics_from_counts(c):
    c=np.asarray(c,float);require(c.shape[-1]==6,'2x3 counts required')
    a,b,d,e,f,g=np.moveaxis(c,-1,0);lo=a+b;hi=d+e;unc=f+g;pos=b+e+g;neg=a+d+f;n=pos+neg;det=lo+hi
    out={k:v for k,v in zip(COUNT_FIELDS,[a,b,d,e,f,g])}
    out.update(N=n,Actual_Exceedance_N=pos,Actual_Within_N=neg,Actual_Exceedance_Rate=ratio(pos,n),Low_Risk_N=lo,High_Risk_N=hi,Uncertain_N=unc,Determinate_N=det,Low_Risk_Rate=ratio(lo,n),High_Risk_Rate=ratio(hi,n),Determinate_Coverage=ratio(det,n),Uncertain_Rate=ratio(unc,n),False_Safe_Rate=ratio(b,lo),Exceedance_Assigned_Low_Rate=ratio(b,pos),High_Risk_Precision=ratio(e,hi),High_Risk_Recall=ratio(e,pos),Exceedance_Uncertain_Rate=ratio(g,pos),Uncertain_Actual_Exceedance_Rate=ratio(g,unc),False_Alarm_Rate=ratio(d,neg),High_Risk_Actual_Within_Rate=ratio(d,hi),Correct_Determinate_Yield=ratio(a+e,n),Selective_Accuracy=ratio(a+e,det),Low_Risk_Actual_Within_Rate=ratio(a,lo))
    return out


def indicators(y,c):
    y=np.asarray(y);c=np.asarray(c);require(np.isin(y,[0,1]).all() and np.isin(c,['Low','High','Uncertain']).all(),'非法风险标签')
    return np.column_stack([(y==0)&(c=='Low'),(y==1)&(c=='Low'),(y==0)&(c=='High'),(y==1)&(c=='High'),(y==0)&(c=='Uncertain'),(y==1)&(c=='Uncertain')]).astype(np.int64)


def calculate_three_class_metrics(y,c):
    x=indicators(y,c).sum(axis=0);m=risk_metrics_from_counts(x)
    return {k:int(v) if k.endswith('_N') or k=='N' else float(v) for k,v in m.items()}


def observed_metrics(g):
    y=g.Observed.to_numpy(float);n=len(y);p=int((y>REF).sum());return dict(N=n,Actual_Exceedance_N=p,Actual_Within_N=n-p,Actual_Exceedance_Rate=ratio(p,n),Observed_Mean=float(y.mean()) if n else np.nan,Observed_Median=float(np.median(y)) if n else np.nan,Observed_P95=float(np.quantile(y,.95)) if n else np.nan,Observed_Max=float(y.max()) if n else np.nan,Severe_Exceedance_N=int((y>1.).sum()),Evidence=evidence(n,p))


def regression_metrics(g,target=TP):
    y=g.Observed.to_numpy(float);p=g.Predicted.to_numpy(float);valid=np.isfinite(y)&np.isfinite(p);a=y[valid];b=p[valid];n=len(a);err=b-a;den=np.sum((a-a.mean())**2) if n else 0.;ref=LIMITS[target]
    m=dict(N=len(g),Valid_Prediction_N=n,Prediction_Coverage=ratio(n,len(g)),RMSE=float(np.sqrt(np.mean(err**2))) if n else np.nan,MAE=float(np.mean(np.abs(err))) if n else np.nan,Bias=float(err.mean()) if n else np.nan,R2=float(1-np.sum(err**2)/den) if n>=2 and den>0 else np.nan,Negative_Prediction_N=int((b<0).sum()),Actual_Exceedance_Rate=ratio((y>ref).sum(),len(y)),Predicted_Exceedance_Rate=ratio((b>ref).sum(),n))
    if target==TP:
        q=np.where(valid,(p>ref).astype(float),np.nan);m.update(binary_metrics(pd.DataFrame({'Actual_Exceedance':(y>ref).astype(int),'Predicted_Exceedance':q,'Risk_Score':p,'Evaluation_Probability':np.nan,'Outer_Fold':g.Outer_Fold.to_numpy()})))
        m['Valid_Prediction_N']=n
    return m


def binary_metrics(g):
    y=g.Actual_Exceedance.to_numpy(float);p=g.Predicted_Exceedance.to_numpy(float);s=g.Risk_Score.to_numpy(float);prob=g.Evaluation_Probability.to_numpy(float)
    valid=np.isfinite(p);tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum());rec=ratio(tp,tp+fn);spec=ratio(tn,tn+fp)
    ranks=[]
    for _,v in g.groupby('Outer_Fold'):
        ok=np.isfinite(v.Risk_Score);yy=v.Actual_Exceedance[ok];ss=v.Risk_Score[ok]
        if yy.nunique()==2:ranks.append((len(yy),roc_auc_score(yy,ss),average_precision_score(yy,ss)))
    rn=sum(x[0] for x in ranks);vp=np.isfinite(prob);pp=prob[vp];yy=y[vp];require(((pp>=0)&(pp<=1)).all(),'概率超界');clip=np.clip(pp,1e-6,1-1e-6)
    return dict(N=len(y),Valid_Class_N=int(valid.sum()),Class_Coverage=ratio(valid.sum(),len(y)),Actual_Positive_N=int((y==1).sum()),Actual_Negative_N=int((y==0).sum()),Actual_Prevalence=ratio((y==1).sum(),len(y)),TN_cls=tn,FP=fp,FN=fn,TP_cls=tp,Recall=rec,FNR=ratio(fn,tp+fn),Specificity=spec,FPR=ratio(fp,tn+fp),Precision=ratio(tp,tp+fp),NPV=ratio(tn,tn+fn),F1=ratio(2*tp,2*tp+fp+fn),Balanced_Accuracy=(rec+spec)/2,Accuracy=ratio(tp+tn,valid.sum()),ROC_AUC=ratio(sum(x[0]*x[1] for x in ranks),rn),AP=ratio(sum(x[0]*x[2] for x in ranks),rn),Ranking_Evaluable_Folds=len(ranks),Ranking_Evaluable_N=rn,Ranking_Scope='Fold_N_weighted',Valid_Score_N=int(np.isfinite(s).sum()),Valid_Probability_N=int(vp.sum()),Probability_Coverage=ratio(vp.sum(),len(y)),Brier_Score=float(np.mean((pp-yy)**2)) if len(yy) else np.nan,Log_Loss=float(np.mean(-yy*np.log(clip)-(1-yy)*np.log1p(-clip))) if len(yy) else np.nan,Mean_Probability=float(pp.mean()) if len(yy) else np.nan,Probability_Prevalence=float(yy.mean()) if len(yy) else np.nan,Probability_Bias=float(np.mean(pp-yy)) if len(yy) else np.nan,Evidence=evidence(len(y),int((y==1).sum())))


def interval_metrics(g,um):
    valid=flag(g.Interval_Valid,False);lo=g.Lower_Raw.where(valid,np.nan);hi=g.Upper_Raw.where(valid,np.nan)
    m=um.calculate_interval_metrics(g.Observed,lo,hi,int(g.Level.iloc[0]));m['Evidence']=evidence(int(m['Valid_Interval_N']));return m


COMMON_DIMENSIONS={'Common_Influent_Level':['Low','Middle','High','Unknown'],'Common_Seen_Operation':['Seen','Unseen'],'Common_Operation_AD':['Exact','Neighbor','Low','Not-evaluable'],'DO_Group':['Low_DO','Higher_DO'],'Transition_7d_Group':['Transition','Other_days','Unknown'],'Transition_3d_Group':['Transition','Other_days','Unknown'],'Transition_14d_Group':['Transition','Other_days','Unknown'],'History_Age_Group':['1d','>1d'],'Outer_Fold':list(range(1,6)),'Operation_Block_ID':None,'TP_Severity':['<=0.3','(0.3,0.5]','(0.5,0.7]','(0.7,1.0]','>1.0']}
STREAM_DIMENSIONS={'Stream_Influent_Level':['Low','Middle','High','Unknown'],'Stream_Seen_Operation':['Seen','Unseen'],'Op_Support_P95':['Exact','Neighbor','Low','Not-evaluable'],'Model_Support_P95':['In-AD','Out-of-AD','Not-evaluable','Not-applicable','Not-requested']}


def groups(d,dimensions,include_total=True):
    if include_total:yield 'Overall','All',d
    for c,lev in dimensions.items():
        if c not in d:continue
        values=list(lev or sorted(d[c].dropna().unique(),key=str));values += [x for x in d[c].dropna().unique() if x not in values]
        for v in values:
            q=d[d[c]==v];yield c,str(v),q
        if d[c].isna().any():yield c,'Missing',d[d[c].isna()]


def summarize_subgroups(d,fn,dimensions,method_cols):
    rows=[]
    for key,q in d.groupby(method_cols,sort=False,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        meta=dict(zip(method_cols,key))
        for dim,lev,g in groups(q,dimensions):
            # empty groups are explicit, not silently lost. Interval level belongs to method.
            if len(g)==0 and 'Level' in q and 'Interval_Valid' in q:
                m=dict(N=0,Valid_Interval_N=0,Interval_Availability=np.nan,PICP=np.nan,MPIW=np.nan,Mean_Interval_Score=np.nan,Evidence='Not_evaluable_empty')
            else:m=fn(g)
            rows.append({**meta,'Dimension':dim,'Stratum':lev,'Stratum_Scope':'Stream_specific' if dim in STREAM_DIMENSIONS else 'Common_reference_or_intrinsic',**m})
    return pd.DataFrame(rows)


# ---------- risk evaluation, fair comparisons, events ----------
def summarize_observed_risk(master):
    rows=[];cross=[]
    for dim,lev,g in groups(master,COMMON_DIMENSIONS):rows.append(dict(Dimension=dim,Stratum=lev,Reference_Scope='Common_Outer_Train',**observed_metrics(g)))
    for c in ['Common_Operation_AD','DO_Group']:
        for v in ['Low','Middle','High','Unknown']:
            for w in COMMON_DIMENSIONS[c]:
                g=master[(master.Common_Influent_Level==v)&(master[c]==w)];cross.append(dict(Dimension='Common_Influent_Level x '+c,Influent_Level=v,Second_Level=w,**observed_metrics(g)))
    return pd.DataFrame(rows),pd.DataFrame(cross)


def summarize_risk(risk,audit):
    rows=[];matrix=[];fold=[];sub=[];reasons=[];transitions=[]
    for (mid,pol),g in risk.groupby(['Risk_Method_ID','Policy'],sort=False):
        meta=dict(Risk_Method_ID=mid,Family=g.Family.iloc[0],Policy=pol,Judgment_Semantics=g.Judgment_Semantics.iloc[0],Policy_Scope=g.Policy_Scope.iloc[0]);m=calculate_three_class_metrics(g.Actual_Exceedance,g.Decision_Code)
        audit.check(mid+' '+pol+' 六单元及分母',sum(m[k] for k in COUNT_FIELDS)==len(g) and m['Determinate_N']+m['Uncertain_N']==len(g) and (m['Low_Risk_N']>0 or np.isnan(m['False_Safe_Rate'])))
        rows.append({**meta,**m, 'Evidence':evidence(m['N'],m['Actual_Exceedance_N'])})
        for f,v in g.groupby('Outer_Fold'):fold.append({**meta,'Outer_Fold':int(f),**calculate_three_class_metrics(v.Actual_Exceedance,v.Decision_Code)})
        for actual in (0,1):
            for code in ['Low','High','Uncertain']:
                n=int(((g.Actual_Exceedance==actual)&(g.Decision_Code==code)).sum());den=int((g.Actual_Exceedance==actual).sum());matrix.append({**meta,'Actual_Exceedance':actual,'Decision_Code':code,'Judgment':code if meta['Family']=='Interval' else {'Low':'Non_exceedance','High':'Exceedance','Uncertain':'Uncertain'}[code],'Count':n,'Actual_Class_N':den,'Row_Fraction':ratio(n,den)})
        if pol in POLICIES:
            for dim,lev,v in groups(g,{**COMMON_DIMENSIONS,**STREAM_DIMENSIONS},False):
                z=calculate_three_class_metrics(v.Actual_Exceedance,v.Decision_Code);sub.append({**meta,'Dimension':dim,'Stratum':lev,'Stratum_Scope':'Stream_specific' if dim in STREAM_DIMENSIONS else 'Common_reference_or_intrinsic',**z,'Evidence':evidence(z['N'],z['Actual_Exceedance_N'])})
        if pol in POLICIES:
            for raw in ['Low','High','Uncertain']:
                for cur in ['Low','High','Uncertain']:
                    v=g[(g.Raw_Decision_Code==raw)&(g.Decision_Code==cur)];transitions.append({**meta,'Raw_Decision_Code':raw,'Decision_Code':cur,'N':len(v),'Actual_Exceedance_N':int(v.Actual_Exceedance.sum())})
        if pol=='Full_Conditional':
            for c in ['Raw_Crossing','Reason_Operation_AD','Reason_Model_AD','Reason_Input_Quality','Reason_Invalid_Output']:
                mask=g[c].astype(bool);reasons.append({**meta,'Reason':c,'Flag_N':int(mask.sum()),'Flagged_Uncertain_N':int((mask&g.Decision_Code.eq('Uncertain')).sum()),'Flag_Fraction':ratio(mask.sum(),len(g)),'Overlap_Allowed':True})
            for f,v in [(0,g)]+list(g.groupby('Outer_Fold')):
                z=v.Raw_Decision_Code.ne('Uncertain');prev=int(z.sum())
                for label,mask in [('Raw_determinate',np.ones(len(v),bool)),('After_Operation_AD',v.Operation_Pass),('After_Input_Quality',v.Input_Quality_Pass),('After_Model_AD',v.Model_Pass_or_Not_Applicable)]:
                    z=z&mask;n=int(z.sum());reasons.append({**meta,'Outer_Fold':f,'Reason':label,'Remaining_Determinate_N':n,'Removed_At_Step_N':prev-n,'Flag_Fraction':ratio(n,len(v)),'Overlap_Allowed':False});prev=n
    return dict(overall=pd.DataFrame(rows),fold=pd.DataFrame(fold),matrix=pd.DataFrame(matrix),risk_subgroups=pd.DataFrame(sub),reasons=pd.DataFrame(reasons),transitions=pd.DataFrame(transitions))


def method_short(mid):
    a=mid.split('|');return ({'Selected_Predictor':'Interval ML','roll3':'Interval roll3'}.get(a[1],a[1])+' '+a[2]) if a[0]=='interval_regression' else {'Regression_Best_ML':'Regression Best ML','Regression_Selected':'Regression selected','Lag1_Baseline':'lag1','Roll3_Baseline':'roll3','Training_Majority':'Majority','Proper_Training_Prevalence':'Proper prevalence',BEST:'Direct ML',SINGLE:'Inf.TP Logistic'}.get(a[1],a[1])+' '+({'regression_threshold':'','main_classification':'main','calibrated_classification':'proper'}[a[0]])+' '+a[2]


def comparison_pairs():
    pairs=[]
    def add(a,b,pol,label):pairs.append(dict(Comparison_ID=label+'|'+pol,Method_A=a,Policy_A=pol,Method_B=b,Policy_B=pol,Comparison_Type='Method_comparison'))
    for l in (90,95):
        a='interval_regression|Selected_Predictor|'+str(l);b='interval_regression|roll3|'+str(l)
        for pol in POLICIES:add(a,b,pol,'Interval_ML_vs_roll3_'+str(l))
    for role in ['Selected_Predictor','roll3']:
        for pol in ['Raw','Full_Conditional']:add('interval_regression|'+role+'|90','interval_regression|'+role+'|95',pol,'Interval_90_vs_95_'+role)
    direct=MAIN+'|'+BEST+'|Native';single=MAIN+'|'+SINGLE+'|Native';reg=REG+'|Regression_Selected|Concentration_0.5'
    for pol in ['Raw','Operation_AD','Full_Conditional']:
        for a,b,label in [(direct,reg,'Direct_vs_regression'),(direct,single,'Direct_vs_single'),(direct,REG+'|Roll3_Baseline|Concentration_0.5','Direct_vs_roll3'),(CAL+'|'+BEST+'|Calibrated_0.5',CAL+'|'+SINGLE+'|Calibrated_0.5','Calibrated_ML_vs_single'),(CAL+'|'+BEST+'|Recall_Target',CAL+'|'+BEST+'|Calibrated_0.5','ML_recall_vs_0.5'),(CAL+'|'+SINGLE+'|Recall_Target',CAL+'|'+SINGLE+'|Calibrated_0.5','Single_recall_vs_0.5')]:add(a,b,pol,label)
    for a in INT_IDS+METHODS_10:
        pairs.append(dict(Comparison_ID='Full_vs_raw|'+a,Method_A=a,Policy_A='Full_Conditional',Method_B=a,Policy_B='Raw',Comparison_Type='Policy_comparison'))
    return pairs


def fair_comparison(risk,audit):
    """Same denominator for every row in each comparison. Common op support
    = intersection of each model's own allowed operation support, not a new AD.
    Common full eligibility excludes intrinsic interval crossing from the mask.
    Full-population masked results still count rejected rows as uncertain.
    """
    r=risk[risk.Policy=='Raw'];lookup={m:g.sort_values(DAY).reset_index(drop=True) for m,g in r.groupby('Risk_Method_ID')};rows=[];detail=[];joint=[]
    pairs=[p for p in comparison_pairs() if p['Policy_A']=='Raw' and p['Policy_B']=='Raw']
    # Cross-family comparison is descriptive, not an equivalence of uncertainty semantics.
    pairs.append(dict(Comparison_ID='Cross_family_diagnostic',Method_A=INT_IDS[0],Method_B=REG+'|Regression_Selected|Concentration_0.5'))
    for p in pairs:
        a,b=lookup[p['Method_A']],lookup[p['Method_B']];audit.check('共同支持身份 '+p['Comparison_ID'],a[KEYS].equals(b[KEYS]))
        op=a.Operation_Pass.to_numpy()&b.Operation_Pass.to_numpy();full=op&a.Model_Pass_or_Not_Applicable.to_numpy()&b.Model_Pass_or_Not_Applicable.to_numpy()&a.Input_Quality_Pass.to_numpy()&b.Input_Quality_Pass.to_numpy()&a.Output_Valid_For_Judgment.to_numpy()&b.Output_Valid_For_Judgment.to_numpy()
        for scope,mask in [('All_records',np.ones(len(a),bool)),('Common_operation',op),('Common_full_eligibility',full)]:
            for role,g in [('A',a),('B',b)]:
                for denom in ['All_with_abstention','Eligible_subset_only']:
                    if denom=='Eligible_subset_only':y=g.Actual_Exceedance.to_numpy()[mask];c=g.Decision_Code.to_numpy()[mask]
                    else:y=g.Actual_Exceedance.to_numpy();c=np.where(mask,g.Decision_Code,'Uncertain')
                    m=calculate_three_class_metrics(y,c);rows.append(dict(Comparison_ID=p['Comparison_ID'],Scope=scope,Denominator_Scope=denom,Side=role,Risk_Method_ID=g.Risk_Method_ID.iloc[0],Family=g.Family.iloc[0],Common_Eligible_N=int(mask.sum()),Population_N=len(g),Common_Eligible_Coverage=ratio(mask.sum(),len(g)),**m))
            if scope!='All_records':
                q=a[KEYS].copy();q['Comparison_ID']=p['Comparison_ID'];q['Scope']=scope;q['Common_Eligible']=mask;detail.append(q)
            if scope=='All_records':
                for ca in ['Low','High','Uncertain']:
                    for cb in ['Low','High','Uncertain']:
                        for yy in [0,1]:joint.append(dict(Comparison_ID=p['Comparison_ID'],Method_A=p['Method_A'],Method_B=p['Method_B'],Decision_A=ca,Decision_B=cb,Actual_Exceedance=yy,N=int(((a.Decision_Code==ca)&(b.Decision_Code==cb)&(a.Actual_Exceedance==yy)).sum())))
    return pd.DataFrame(rows),pd.concat(detail,ignore_index=True),pd.DataFrame(joint)


def compare_risk_methods(master,iv,cl,risk,audit):
    # wide view is assembled only after a method has one row per sample.
    q=master.copy();mapping={}
    main=[('Regression',REG+'|Regression_Selected|Concentration_0.5'),('Direct',MAIN+'|'+BEST+'|Native'),('Single',MAIN+'|'+SINGLE+'|Native'),('Calibrated',CAL+'|'+BEST+'|Calibrated_0.5'),('Calibrated_Recall',CAL+'|'+BEST+'|Recall_Target'),('Single_Calibrated',CAL+'|'+SINGLE+'|Calibrated_0.5'),('Single_Recall',CAL+'|'+SINGLE+'|Recall_Target'),('Lag1',REG+'|Lag1_Baseline|Concentration_0.5'),('Roll3',REG+'|Roll3_Baseline|Concentration_0.5')]
    for prefix,m in main:
        g=cl[cl.Method==m].copy();mapping[prefix]=m;cols=['Model_ID','Predicted_Exceedance','Risk_Score','Evaluation_Probability','Predicted_Concentration','Classification_Threshold','Retrospective_Conditional_Trust_Flag','Op_Support_P95','Model_Support_P95','AD_Low_Trust','Imputation_Flag','Training_Sample_Hash','Calibration_Sample_Hash']
        q=q.merge(g[KEYS+cols].rename(columns={c:prefix+'_'+c for c in cols}),on=KEYS,validate='one_to_one')
    for role,prefix in [('Selected_Predictor','Interval_ML'),('roll3','Interval_roll3')]:
        for l in (90,95):
            g=iv[(iv.Method==role)&(iv.Level==l)];prefix2=prefix+'_'+str(l);mapping[prefix2]='interval_regression|'+role+'|'+str(l);cols=['Model_ID','Predicted','Lower_Raw','Upper_Raw','Interval_Valid','Covered','Raw_Risk_Class','Conditional_Risk_Class','Op_Support_P95','Model_Support_P95','AD_Low_Trust','Risk_Uncertainty_Reason','Training_Sample_Hash','Calibration_Sample_Hash']
            q=q.merge(g[KEYS+cols].rename(columns={c:prefix2+'_'+c for c in cols}),on=KEYS,validate='one_to_one')
    audit.check('多方法宽表唯一',len(q)==len(master) and not q.Sample_ID.duplicated().any())
    y=q.Actual_Exceedance.eq(1);q['Regression_FN']=y&q.Regression_Predicted_Exceedance.eq(0);q['Direct_FN']=y&q.Direct_Predicted_Exceedance.eq(0);q['Common_Regression_Direct_FN']=q.Regression_FN&q.Direct_FN;q['Regression_FN_Interval_Uncertain']=q.Regression_FN&q.Interval_ML_90_Conditional_Risk_Class.eq('Uncertain');q['Direct_FN_Passes_Trust']=q.Direct_FN&q.Direct_Retrospective_Conditional_Trust_Flag.eq(True);q['Calibrated_FN']=y&q.Calibrated_Predicted_Exceedance.eq(0);q['Interval_ML_90_Point_FN']=y&q.Interval_ML_90_Predicted.le(REF);q['Interval_ML_90_Upper_Miss']=q.Observed.gt(q.Interval_ML_90_Upper_Raw)&q.Interval_ML_90_Interval_Valid.eq(True)
    q['Any_Binary_FN']=False
    for p,_ in main:q['Any_Binary_FN']|=y&q[p+'_Predicted_Exceedance'].eq(0)
    # All positive records with ANY of the 14 binary outputs missed, plus interval point or low-risk misses.
    miss=cl[cl.Actual_Exceedance.eq(1)&cl.Predicted_Exceedance.eq(0)].Sample_ID.unique();q['Any_Binary_FN']|=q.Sample_ID.isin(miss);q['Any_Interval_Point_FN']=q.Sample_ID.isin(iv[iv.Actual_Exceedance.eq(1)&iv.Predicted.le(REF)].Sample_ID.unique());q['Any_Interval_False_Safe']=q.Sample_ID.isin(iv[iv.Actual_Exceedance.eq(1)&iv.Raw_Risk_Class.eq('Low')].Sample_ID.unique())
    q['Any_FN_or_False_Safe']=q.Any_Binary_FN|q.Any_Interval_Point_FN|q.Any_Interval_False_Safe
    severe=q[q.Observed>1.].copy();misses=q[q.Any_FN_or_False_Safe].copy();audit.check('严重事件全覆盖',len(severe)==int((master.Observed>1.).sum()) and set(misses.Sample_ID)==set(q.loc[q.Any_FN_or_False_Safe,'Sample_ID']))
    diagnostics=[]
    for c in ['Regression_FN','Direct_FN','Common_Regression_Direct_FN','Regression_FN_Interval_Uncertain','Direct_FN_Passes_Trust','Calibrated_FN','Interval_ML_90_Point_FN','Interval_ML_90_Upper_Miss','Any_FN_or_False_Safe']:
        for scope,g in [('All',q),('Observed_GT_1',severe)]:diagnostics.append(dict(Diagnostic=c,Scope=scope,N=len(g),Event_N=int(g[c].sum()),Actual_Exceedance_N=int(g.Actual_Exceedance.sum())))
    return q,severe,misses,pd.DataFrame(diagnostics),pd.DataFrame([dict(Prefix=k,Risk_Method_ID=v) for k,v in mapping.items()])


# ---------- paired calendar block bootstrap; same calendar indices for all methods ----------
BOOT_METRICS=['Actual_Exceedance_Rate','Determinate_Coverage','Uncertain_Rate','False_Safe_Rate','Exceedance_Assigned_Low_Rate','High_Risk_Precision','High_Risk_Recall','Exceedance_Uncertain_Rate','False_Alarm_Rate','Correct_Determinate_Yield','Selective_Accuracy']


def interval_summary(x):
    a=np.asarray(x,float);v=a[np.isfinite(a)]
    return dict(Valid_Replicates=len(v),Invalid_Replicates=len(a)-len(v),CI_Lower=float(np.quantile(v,.025)) if len(v) else np.nan,CI_Upper=float(np.quantile(v,.975)) if len(v) else np.nan,Bootstrap_Mean=float(v.mean()) if len(v) else np.nan,Status='Not_evaluable' if not len(v) else ('Partial_valid_replicates' if len(v)<len(a) else 'OK'))


def calendar_weight_matrix(ix,n):
    ix=np.asarray(ix,int);require(ix.ndim==2 and ((ix>=0)&(ix<n)).all(),'日历抽样越界');w=np.zeros((len(ix),n),dtype=np.int64);np.add.at(w,(np.arange(len(ix))[:,None],ix),1);return w


def run_risk_bootstrap(master,risk,ctx,repeats,blocks,audit):
    windows=ctx['outer_windows'];first=int(windows[0]['Test_Start']);lengths=[w['Test_End']-w['Test_Start']+1 for w in windows];ncal=sum(lengths);groups0={};base={}
    for (mid,pol),g in risk[risk.Policy.isin(POLICIES)].groupby(['Risk_Method_ID','Policy'],sort=False):
        g=g.sort_values(DAY);require(len(g)==len(master),'bootstrap population missing');arr=np.zeros((ncal,6),dtype=np.int64);arr[g[DAY].to_numpy(int)-first]=indicators(g.Actual_Exceedance,g.Decision_Code);groups0[(mid,pol)]=arr;base[(mid,pol)]=risk_metrics_from_counts(arr.sum(0))
    # Common-operation fairness is already point-estimated separately; primary paired comparisons
    # use the full calendar population (each method's own explicitly named policy).
    pairs=comparison_pairs();summary=[];delta=[];detail=[];draws=[]
    for block in blocks:
        LOG.info('风险Bootstrap %d天 × %d',block,repeats);ix,rr=ctx['ab'].generate_calendar_block_indices(lengths,block,repeats,SEED,first_calendar_day=first);w=calendar_weight_matrix(ix,ncal);draws.extend(rr);audit.check('Bootstrap日历长度 '+str(block),ix.shape==(repeats,ncal) and np.all(w.sum(1)==ncal))
        for off,ln in zip(np.cumsum([0]+lengths[:-1]),lengths):audit.check('Bootstrap不跨折 '+str((block,int(off))),((ix[:,off:off+ln]>=off)&(ix[:,off:off+ln]<off+ln)).all())
        result={}
        for key,arr in groups0.items():
            counts=w@arr;m=risk_metrics_from_counts(counts);result[key]=m
            # Independent direct-index check on deterministic replicates, not just same weight formula.
            pick=np.unique([0,len(ix)//2,len(ix)-1]);audit.check('Bootstrap直接索引 '+str((block,key)),np.array_equal(counts[pick],arr[ix[pick]].sum(1)))
            mid,pol=key;part=pd.DataFrame({'Record_Type':'Method','Risk_Method_ID':mid,'Policy':pol,'Block_Length':block,'Repeat':np.arange(1,repeats+1),'Comparison_ID':'',**{k:m[k] for k in COUNT_FIELDS+['N']+BOOT_METRICS}});detail.append(part)
            for metric in BOOT_METRICS:summary.append(dict(Risk_Method_ID=mid,Policy=pol,Block_Length=block,Metric=metric,Point_Estimate=float(base[key][metric]),**interval_summary(m[metric])))
        for p in pairs:
            a=(p['Method_A'],p['Policy_A']);b=(p['Method_B'],p['Policy_B']);ma,mb=result[a],result[b];ba,bb=base[a],base[b];dm={}
            require(np.array_equal(ma['N'],mb['N']),'配对分母不同')
            for metric in BOOT_METRICS:
                diff=ma[metric]-mb[metric];dm[metric]=diff;point=ba[metric]-bb[metric];delta.append({**p,'Block_Length':block,'Metric':metric,'Difference_Definition':'A_minus_B; signed difference, not uniform improvement','Point_Estimate':float(point),**interval_summary(diff)})
            detail.append(pd.DataFrame({'Record_Type':'Paired_difference','Risk_Method_ID':'','Policy':'','Block_Length':block,'Repeat':np.arange(1,repeats+1),'Comparison_ID':p['Comparison_ID'],'N':ma['N'],**dm}))
    s=pd.DataFrame(summary);d=pd.DataFrame(delta);audit.check('Bootstrap零分母区间',s.loc[s.Valid_Replicates.eq(0),['CI_Lower','CI_Upper']].isna().all().all() and d.loc[d.Valid_Replicates.eq(0),['CI_Lower','CI_Upper']].isna().all().all())
    return s,d,pd.concat(detail,ignore_index=True),pd.DataFrame(draws)


# ---------- four targets; no single-class classification ----------
def distribution(values,reference):
    x=np.asarray(values,float);v=x[np.isfinite(x)];n=len(v)
    r=dict(N_total=len(x),N_valid=n,N_missing=len(x)-n,Within_N=int((v<=reference).sum()),Exceed_N=int((v>reference).sum()),Within_Rate=ratio((v<=reference).sum(),n),Exceed_Rate=ratio((v>reference).sum(),n),Negative_N=int((v<0).sum()))
    r.update({k:float(f(v)) if n else np.nan for k,f in [('Min',np.min),('P5',lambda a:np.quantile(a,.05)),('P25',lambda a:np.quantile(a,.25)),('Median',np.median),('Mean',np.mean),('P75',lambda a:np.quantile(a,.75)),('P95',lambda a:np.quantile(a,.95)),('Max',np.max)]});return r


def summarize_multitarget_reference_status(ctx,alliv,audit):
    full=[];outer=[];irows=[];paired=[]
    for t in TARGETS:
        ref=LIMITS[t];m=outer_master(ctx['data'][t],t,ctx['outer_windows']);r=distribution(ctx['base'][t],ref);q=ctx['g1']['12_参考限值统计'];z=q[q.Target==t].iloc[0]
        audit.check(t+' 01参考值复算',close([r['N_valid'],r['Within_N'],r['Exceed_N'],r['Min'],r['Max']],[z.N_valid,z.Within_N,z.Exceed_N,z.Min,z.Max]))
        full.append(dict(Target=t,Scope='Full_observation_period',Reference_mg_L=ref,**r,Classification_Eligible=bool(r['Within_N'] and r['Exceed_N'])))
        outer.append(dict(Target=t,Stream_ID='actual_outer',Role='Observed',Reference_mg_L=ref,**distribution(m.Observed,ref)))
        p=ctx['preds']['27_外层角色预测'];b=ctx['preds']['18_外层基线预测']
        for role in ['Best_ML','Selected_Predictor','lag1','roll3']:
            g=b[(b.Target==t)&(b.Algorithm==role)] if role in ['lag1','roll3'] else p[(p.Target==t)&(p.Model_Role==role)]
            g=check_population(g,m,audit,t+' 外层分布 '+role);outer.append(dict(Target=t,Stream_ID='outer_regression',Role=role,Reference_mg_L=ref,**distribution(g.Predicted,ref)))
            paired.append(dict(Target=t,Stream_ID='outer_regression',Role=role,Reference_mg_L=ref,**regression_metrics(g,t)))
        v=alliv[(alliv.Target==t)&(alliv.Interval_Form=='Symmetric')]
        for (role,l),g in v.groupby(['Method','Level']):
            g=check_population(g,m,audit,t+' 区间 '+role+' '+str(l));valid=flag(g.Interval_Valid,False);hi=g.Upper_Raw.where(valid,np.nan);lo=g.Lower_Raw.where(valid,np.nan)
            if l==90:outer.append(dict(Target=t,Stream_ID='interval_regression',Role=role,Reference_mg_L=ref,**distribution(g.Predicted,ref)));paired.append(dict(Target=t,Stream_ID='interval_regression',Role=role,Reference_mg_L=ref,**regression_metrics(g,t)))
            irows.append(dict(Target=t,Stream_ID='interval_regression',Role=role,Level=int(l),Reference_mg_L=ref,Upper_GT_Reference_N=int((hi>ref).sum()),Lower_GT_Reference_N=int((lo>ref).sum()),Upper_LE_Reference_N=int((hi<=ref).sum()),Actual_Exceedance_N=int((g.Observed>ref).sum()),**interval_metrics(g,ctx['um'])))
    return pd.DataFrame(full),pd.DataFrame(outer),pd.DataFrame(irows),pd.DataFrame(paired)


def summarize_application_boundaries(ctx,overall,full):
    rows=[('Population','Single laboratory A2O, retrospective actual outer observations; no external validation','No full-scale transfer claim'),('Input_time','Date-only; analytical reporting time unknown','No verified deployment performance; no record certified safe'),('Reference','Reference concentrations are engineering comparison values, not daily compliance certification','No regulatory compliance claim'),('AD','Distance-based historical support; not predictive confidence or guarantee','Do not use support as proof of safety'),('Intervals','Nominal residual intervals under temporal shift; no exchangeability guarantee','No finite-sample coverage guarantee'),('Binary','Binary predictions and interval judgments have different semantics','No fusion, vote, or new threshold'),('Bootstrap','Fixed predictions; within-fold calendar block resampling','Not full training/model-selection or intervention uncertainty'),('Subgroups','Descriptive; small N and single-class flags','No causal DO or influent effect'),('Operation','08/09 describe frozen prediction functions','No optimization, setpoint or automatic control'),('History','Previously observed targets; actual laboratory availability unverified','Not prospective deployment verification'),('Other_targets','No valid positive examples for TN/NH4/COD in observed data','No exceedance classifier or joint compliance probability')]
    d=pd.DataFrame(rows,columns=['Topic','Evidence_Limit','Application_Boundary']);d['Deployment_Status']=DEPLOYMENT
    ev=[]
    for r in overall[(overall.Policy=='Full_Conditional')].itertuples(index=False):ev.append(dict(Evidence_Source='11 risk metrics',Target=TP,Method=r.Risk_Method_ID,Metric='Determinate_Coverage',Value=r.Determinate_Coverage,Interpretation='Retrospective conditional only'))
    for r in full.itertuples(index=False):ev.append(dict(Evidence_Source='01/11 observed distribution',Target=r.Target,Method='Actual',Metric='Exceed_N',Value=r.Exceed_N,Interpretation='Historical observations only'))
    g9=ctx['g9']['37_二维支持诊断汇总'];ev.append(dict(Evidence_Source='09 two-dimensional support',Target='TP/TN',Method='Supported surfaces',Metric='Surface_Evaluable_N',Value=int(flag(g9.Surface_Evaluable,False).sum()),Interpretation='Conditional model association only'))
    return d,pd.DataFrame(ev)


# ---------- reporting and formal publishing ----------
SHEETS={
 'config':'01_运行配置','lineage':'02_数据来源核查','master':'03_TP外层样本主表','references':'04_训练分层阈值','strata':'05_逐样本分层标记',
 'actual':'06_实际风险分层','operation':'07_工况风险频次','cross':'08_交叉分层统计','regression':'09_回归分层性能','interval':'10_区间分层性能','classification':'11_分类分层性能','probability':'12_概率分层性能',
 'interval_detail':'13_区间风险逐样本','interval_overall':'14_区间风险总体统计','interval_fold':'15_区间风险分折统计','matrix':'16_风险混淆矩阵','policies':'17_AD限制策略比较','risk_subgroups':'18_风险判断分层评价','reasons':'19_不确定原因统计','classification_detail':'20_分类拒绝判断','classification_overall':'21_分类拒绝评价','overall':'22_分类与区间对照','fair':'23_共同支持公平比较','transitions':'24_风险判断转换统计',
 'boot':'25_风险Bootstrap区间','delta':'26_风险配对差值','boot_valid':'27_Bootstrap有效次数','conflicts':'28_风险方法一致性','severe':'29_高浓度超限诊断','misses':'30_漏报事件追踪','full_distribution':'31_四指标真实分布','outer_distribution':'32_四指标外层分布','boundary':'33_工程应用边界','evidence':'34_综合风险证据','audit':'35_全过程核查','detail_index':'36_明细与图件索引',
 'wide':'37_多方法逐样本对照','fold':'38_全部风险分折统计','interval_distribution':'39_四指标区间分布','outer_regression_metrics':'40_四指标回归性能','draws':'41_日历块抽样记录','pair_joint':'42_方法判断联合频数','prefix':'43_宽表字段身份','diagnostics':'44_异常事件汇总','figure_index':'45_图件数据索引','proper_actual':'46_专用训练参照风险','policy_sensitivity':'47_AD敏感性结果'}


def verify_upstream_summaries(ctx,iv,cl,stats,audit):
    # verify all six cells, denominators, main performance, no retuning.
    src=ctx['g7']['47_TP风险分折与总体'];src=src[src.Outer_Fold.eq(0)];new=stats['overall'];cols=['N','Actual_Exceedance_N','Actual_Within_N','Low_Risk_N','High_Risk_N','Uncertain_N','Determinate_Coverage','Uncertain_Rate','False_Safe_N','False_Safe_Rate','Exceedance_Assigned_Low_Rate','High_Risk_Precision','High_Risk_Recall','Low_Actual_Within_N','High_Actual_Exceedance_N','Uncertain_Actual_Exceedance_N','Uncertain_Actual_Within_N']
    for r in src.itertuples(index=False):
        m='interval_regression|'+r.Method+'|'+str(int(r.Level));pol={'Raw_interval':'Raw','Retrospective_conditional':'Full_Conditional'}[r.Risk_Scope];a=new[(new.Risk_Method_ID==m)&(new.Policy==pol)]
        audit.check('07总体三类复算 '+m+' '+pol,len(a)==1 and close(a.iloc[0][cols],[getattr(r,c) for c in cols]) and int(a.iloc[0].False_Alarm_N)==int(r.High_Actual_Within_N))
    src=ctx['g10']['17_分类总体指标'].set_index('Method')
    cols=['N','Valid_Class_N','Valid_Probability_N','TN_cls','FP','FN','TP_cls','Recall','FNR','Specificity','Precision','NPV','Balanced_Accuracy','F1','Accuracy','ROC_AUC','AP','Brier_Score','Log_Loss']
    for m,g in cl.groupby('Method'):
        x=binary_metrics(g);y=src.loc[m];audit.check('10总体分类复算 '+m,close([x[c] for c in cols],y[cols]))
    audit.check('风险方法总数和样本量',len(new)==18*(len(POLICIES)+len(SENS)) and new.N.eq(340).all())


def assemble(ctx,audit,repeats,blocks):
    LOG.info('读取并核查风险接口');load_tables(ctx,audit)
    master=outer_master(ctx['data'][TP],TP,ctx['outer_windows']);audit.check('TP 634/340及194/146',len(ctx['data'][TP])==634 and len(master)==340 and int(master.Actual_Exceedance.sum())==194 and master.groupby('Outer_Fold').size().tolist()==[69,70,68,69,64])
    master,refs,lookup=build_stratification_references(ctx,master,audit)
    iv,cl,alliv=load_frozen_risk_predictions(ctx,master,lookup,audit)
    # Non-overlapping methods, all primary populations identical.
    risk=pd.concat([apply_risk_support_policies(iv,'Interval',audit),apply_risk_support_policies(cl,'Classification',audit)],ignore_index=True,sort=False)
    audit.check('风险接口唯一',len(risk)==340*18*(len(POLICIES)+len(SENS)) and not risk.duplicated(['Risk_Method_ID','Policy']+KEYS).any())
    LOG.info('风险分层及指标汇总');actual,cross=summarize_observed_risk(master)
    proper=iv[(iv.Method=='Selected_Predictor')&(iv.Level==90)];proper_actual=pd.DataFrame([dict(Dimension=dim,Stratum=lev,Reference_Scope='Proper_Train',**observed_metrics(g)) for dim,lev,g in groups(proper,{'Stream_Influent_Level':STREAM_DIMENSIONS['Stream_Influent_Level'],'Stream_Seen_Operation':STREAM_DIMENSIONS['Stream_Seen_Operation'],'Op_Support_P95':STREAM_DIMENSIONS['Op_Support_P95']})])
    dims={**COMMON_DIMENSIONS,**STREAM_DIMENSIONS}
    r=cl[(cl.Stream_ID==REG)&cl.Predicted_Concentration.notna()].copy();r['Predicted']=r.Predicted_Concentration
    u=iv[iv.Level==90].copy();u['Risk_Method_ID']='interval_regression|'+u.Method+'|point'
    # retain identity + necessary common columns; no duplicate field definitions.
    reg=pd.concat([r,u],ignore_index=True,sort=False)
    regstats=summarize_subgroups(reg,regression_metrics,dims,['Risk_Method_ID','Stream_ID'])
    intstats=summarize_subgroups(iv,lambda g:interval_metrics(g,ctx['um']),dims,['Risk_Method_ID','Level','Stream_ID'])
    clstats=summarize_subgroups(cl,binary_metrics,dims,['Risk_Method_ID','Stream_ID','Threshold_Type'])
    probability=clstats[['Risk_Method_ID','Stream_ID','Threshold_Type','Dimension','Stratum','Stratum_Scope','N','Valid_Probability_N','Probability_Coverage','Brier_Score','Log_Loss','Mean_Probability','Probability_Prevalence','Probability_Bias','Evidence']].copy()
    stats=summarize_risk(risk,audit);verify_upstream_summaries(ctx,iv,cl,stats,audit)
    fair,fair_detail,joint=fair_comparison(risk,audit)
    wide,severe,misses,diagnostics,prefix=compare_risk_methods(master,iv,cl,risk,audit)
    full,outer,interval_dist,reg_dist=summarize_multitarget_reference_status(ctx,alliv,audit)
    boundary,ev=summarize_application_boundaries(ctx,stats['overall'],full)
    LOG.info('配对风险Bootstrap');bs,delta,bd,draws=run_risk_bootstrap(master,risk,ctx,repeats,blocks,audit)
    o=stats['overall'];fold=stats['fold'];primary=risk[risk.Policy.isin(POLICIES)]
    # Parquet has full per-record flags; Excel risk detail includes every primary method/policy.
    cols=KEYS+['Risk_Method_ID','Policy','Family','Observed','Actual_Exceedance','Risk_Judgment','Decision_Code','Raw_Decision_Code','Is_Determinate','Output_Valid_For_Judgment','Policy_Pass','Operation_Pass','Model_Pass_or_Not_Applicable','Model_AD_Not_Applicable','Input_Quality_Pass','Op_Support_P95','Model_Support_P95','Point_Prediction','Lower_Raw','Upper_Raw','Risk_Score','Evaluation_Probability','Threshold_Type','Classification_Threshold','Model_ID','Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID','Preprocessor_ID','Common_Influent_Level','Stream_Influent_Level','Common_Seen_Operation','Stream_Seen_Operation','DO_Group','Transition_7d_Group','TP_Severity','Upstream_Uncertainty_Reason','Time_Availability_Status','Deployment_Status']
    bcols=['Risk_Method_ID','Policy','Block_Length','Metric','Valid_Replicates','Invalid_Replicates','Status'];dcols=['Comparison_ID','Block_Length','Metric','Valid_Replicates','Invalid_Replicates','Status']
    tab=dict(master=master,references=refs,strata=master[KEYS+['Common_Influent_Level','Common_Seen_Operation','Common_Operation_AD','Common_Operation_Pass','DO_Group','Transition_3d_Group','Transition_7d_Group','Transition_14d_Group','History_Age_Group','TP_Severity','Operation_Block_ID','Operation_Combination_ID']],actual=actual,operation=actual[actual.Dimension=='Operation_Block_ID'].copy(),cross=cross,regression=regstats,interval=intstats,classification=clstats,probability=probability,
             interval_detail=primary[primary.Family=='Interval'][cols].copy(),interval_overall=o[o.Family=='Interval'].copy(),interval_fold=fold[fold.Family=='Interval'].copy(),matrix=stats['matrix'],policies=o[o.Policy.isin(POLICIES)].copy(),risk_subgroups=stats['risk_subgroups'],reasons=stats['reasons'],classification_detail=primary[primary.Family=='Classification'][cols].copy(),classification_overall=o[o.Family=='Classification'].copy(),overall=o[o.Policy.isin(['Raw','Full_Conditional'])].copy(),fair=fair,transitions=stats['transitions'],boot=bs,delta=delta,boot_valid=pd.concat([bs[bcols].assign(Record_Type='Method'),delta[dcols].assign(Record_Type='Paired_difference')],ignore_index=True,sort=False),conflicts=diagnostics,severe=severe,misses=misses,full_distribution=full,outer_distribution=outer,boundary=boundary,evidence=ev,wide=wide,fold=fold,interval_distribution=interval_dist,outer_regression_metrics=reg_dist,draws=draws,pair_joint=joint,prefix=prefix,diagnostics=diagnostics,proper_actual=proper_actual,policy_sensitivity=o[o.Policy.isin(SENS)].copy())
    audit.check('所有严重样本及漏报保存',len(severe)==50 and len(wide)==340 and severe.Observed.gt(1.).all())
    return tab,{'risk_sample_detail':risk,'risk_bootstrap_detail':bd,'common_support_detail':fair_detail}


def draw_figures(out,t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(exist_ok=True,parents=True);records=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name,source):
        fig.tight_layout();path=out/(name+'.png')
        fig.savefig(path,dpi=DPI,bbox_inches='tight');require(path.stat().st_size>0,'empty figure')
        plt.close(fig)
        records.append(dict(Figure='figures/'+path.name,Source_Sheets=source,SHA256=sha256_file(path),Bytes=path.stat().st_size,DPI=DPI))
    a=t['actual'];g=a[(a.Dimension=='Common_Influent_Level')&(a.N>0)];fig,ax=plt.subplots(figsize=(5,3));ax.bar(g.Stratum,g.Actual_Exceedance_Rate,color='#476a87');ax.set(ylim=(0,1.12),ylabel='Observed exceedance fraction',xlabel='Training-period influent TP tertile');
    for i,r in enumerate(g.itertuples()):ax.text(i,r.Actual_Exceedance_Rate+.025,'n=%d'%r.N,ha='center')
    save(fig,'tp_observed_risk_stratification',SHEETS['actual'])
    g=t['operation'];fig,ax=plt.subplots(figsize=(7,3));ax.bar(g.Stratum,g.Actual_Exceedance_Rate,color='#476a87');ax.tick_params(axis='x',rotation=45);ax.set(ylabel='Observed exceedance fraction',ylim=(0,1.15));
    for i,r in enumerate(g.itertuples()):ax.text(i,r.Actual_Exceedance_Rate+.025,str(r.N),ha='center',fontsize=7)
    save(fig,'tp_operation_risk_stratification',SHEETS['operation'])
    fig,axs=plt.subplots(1,3,figsize=(10,3.2));
    for ax,tk,metric,ids,ylabel in [(axs[0],'regression','RMSE',[REG+'|Regression_Selected|Concentration_0.5',REG+'|Roll3_Baseline|Concentration_0.5'],'RMSE (mg/L)'),(axs[1],'interval','PICP',INT_IDS[::2],'PICP'),(axs[2],'classification','Balanced_Accuracy',[MAIN+'|'+BEST+'|Native',MAIN+'|'+SINGLE+'|Native'],'Balanced accuracy')]:
        g=t[tk];g=g[(g.Dimension=='Common_Influent_Level')&g.Risk_Method_ID.isin(ids)];
        for mid in ids:
            v=g[g.Risk_Method_ID==mid].set_index('Stratum').reindex(['Low','Middle','High']);ax.plot(['Low','Middle','High'],v[metric],marker='o',label=method_short(mid))
        ax.set_ylabel(ylabel);ax.legend(fontsize=6)
    save(fig,'tp_subgroup_prediction_performance',','.join(SHEETS[k] for k in ['regression','interval','classification']))
    fig,axs=plt.subplots(2,2,figsize=(7,5));m=t['matrix'];
    for ax,mid in zip(axs.flat,INT_IDS):
        g=m[(m.Risk_Method_ID==mid)&(m.Policy=='Full_Conditional')];a=g.pivot(index='Actual_Exceedance',columns='Decision_Code',values='Count').reindex(index=[0,1],columns=['Low','High','Uncertain']).to_numpy();ax.imshow(a,cmap='Blues',vmin=0,vmax=max(1,a.max()));ax.set(xticks=[0,1,2],xticklabels=['Low','High','Uncertain'],yticks=[0,1],yticklabels=['Within','Exceed'],title=method_short(mid));
        for i in range(2):
            for j in range(3):ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>.55*a.max() else 'black')
    save(fig,'tp_interval_risk_matrix',SHEETS['matrix'])
    p=t['policies'];g=p[p.Risk_Method_ID==INT_IDS[0]].set_index('Policy').reindex(POLICIES);fig,ax=plt.subplots(figsize=(7,3.4));bottom=np.zeros(len(g));
    for col,label,color in [('Low_Risk_N','Low','#55937e'),('High_Risk_N','High','#b97b41'),('Uncertain_N','Uncertain','#acb4bd')]:
        v=g[col].to_numpy()/g.N.to_numpy();ax.bar(np.arange(len(g)),v,bottom=bottom,label=label,color=color);bottom+=v
    ax.set(xticks=np.arange(len(g)),xticklabels=['Raw','Operation AD','+ quality','+ model AD'],ylabel='Fraction of all records',ylim=(0,1.05));ax.legend(ncol=3,fontsize=8);save(fig,'tp_ad_coverage_tradeoff',SHEETS['policies'])
    f=t['fold'];fig,ax=plt.subplots(figsize=(6,3.5));
    for mid in INT_IDS:
        g=f[(f.Risk_Method_ID==mid)&(f.Policy=='Full_Conditional')];ax.plot(g.Outer_Fold,g.Determinate_Coverage,marker='o',label=method_short(mid))
    ax.set(xticks=range(1,6),ylabel='Determinate fraction',xlabel='Outer fold',ylim=(0,1));ax.legend(fontsize=7);save(fig,'tp_risk_fold_stability',SHEETS['fold'])
    ids=[INT_IDS[0],INT_IDS[2],REG+'|Regression_Selected|Concentration_0.5',MAIN+'|'+BEST+'|Native',MAIN+'|'+SINGLE+'|Native',CAL+'|'+BEST+'|Calibrated_0.5',CAL+'|'+SINGLE+'|Calibrated_0.5'];g=p[(p.Policy=='Full_Conditional')&p.Risk_Method_ID.isin(ids)].set_index('Risk_Method_ID').reindex(ids);fig,axs=plt.subplots(1,2,figsize=(9,4));y=np.arange(len(ids));axs[0].barh(y,g.Determinate_Coverage,color='#476a87');axs[0].set(yticks=y,yticklabels=[method_short(s) for s in ids],xlabel='Determinate fraction',xlim=(0,1));axs[0].invert_yaxis();axs[1].barh(y,g.False_Safe_Rate,color='#b97b41');axs[1].set(yticks=y,yticklabels=['']*len(y),xlabel='False-safe fraction among negative judgments',xlim=(0,1));axs[1].invert_yaxis();
    for i,v in enumerate(g.False_Safe_Rate):
        if not np.isfinite(v):axs[1].text(.02,i,'NA (no negative judgment)',va='center',fontsize=7)
    save(fig,'tp_risk_method_comparison',SHEETS['policies'])
    d=t['delta'];g=d[(d.Block_Length==14)&(d.Metric=='Determinate_Coverage')&d.Comparison_ID.str.startswith('Interval_ML_vs_roll3')].copy();fig,ax=plt.subplots(figsize=(7,4));y=np.arange(len(g));
    for i,r in enumerate(g.itertuples()):
        if np.isfinite(r.CI_Lower):ax.plot([r.CI_Lower,r.CI_Upper],[i,i],color='#476a87',lw=1.8);ax.scatter(r.Point_Estimate,i,color='#476a87',s=18)
    ax.axvline(0,color='gray',ls='--');ax.set(yticks=y,yticklabels=g.Comparison_ID.str.replace('Interval_ML_vs_roll3_','',regex=False),xlabel='Paired coverage difference (ML - roll3)');ax.invert_yaxis();save(fig,'tp_risk_bootstrap',SHEETS['delta'])
    w=t['wide'];fig,ax=plt.subplots(figsize=(9,3.5));ax.plot(w.Date,w.Observed,label='Observed',color='#303030',lw=.9);ax.plot(w.Date,w.Regression_Predicted_Concentration,label='03 regression',color='#476a87',lw=.8);ax.fill_between(w.Date.to_numpy(),w.Interval_ML_90_Lower_Raw.to_numpy(float),w.Interval_ML_90_Upper_Raw.to_numpy(float),alpha=.14,color='#476a87',label='07 nominal 90% interval (different model)');ax.axhline(REF,color='#b97b41',ls='--',label='Reference');v=w[w.Common_Regression_Direct_FN&w.Observed.gt(1.)];ax.scatter(v.Date,v.Observed,marker='x',s=34,color='#af3b36',label='Shared severe miss');ax.set_ylabel('TP (mg/L)');ax.legend(fontsize=7,ncol=2);fig.autofmt_xdate();save(fig,'tp_severe_event_timeline',SHEETS['wide'])
    q=t['outer_distribution'];fig,axs=plt.subplots(2,2,figsize=(8,5.5));
    for ax,target in zip(axs.flat,TARGETS):
        g=q[(q.Target==target)&((q.Role=='Observed')|((q.Stream_ID=='outer_regression')&q.Role.isin(['Selected_Predictor','roll3'])))];ref=LIMITS[target];
        for i,r in enumerate(g.itertuples()):ax.plot([r.Min/ref,r.Max/ref],[i,i],color='#acb4bd');ax.plot([r.P25/ref,r.P75/ref],[i,i],color='#476a87',lw=5);ax.scatter(r.Median/ref,i,color='white',edgecolor='#476a87',zorder=3)
        ax.axvline(1,color='#b97b41',ls='--');ax.set(title=target,yticks=np.arange(len(g)),yticklabels=g.Role,xlabel='Concentration / reference')
    save(fig,'multitarget_reference_distribution',SHEETS['outer_distribution'])
    return pd.DataFrame(records)


def cell_value(x):
    if isinstance(x,(dict,list,tuple)):return js(x)
    return x


def export_workbook(path,tables):
    # Summary workbook only. Source numerical outputs remain immutable.
    with pd.ExcelWriter(path,engine='xlsxwriter',datetime_format='yyyy-mm-dd',date_format='yyyy-mm-dd',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as w:
        book=w.book;header=book.add_format({'bold':True,'font_color':'white','bg_color':'#244962','text_wrap':True,'valign':'vcenter','border':0});fmt=book.add_format({'num_format':'0.000000'});datefmt=book.add_format({'num_format':'yyyy-mm-dd'})
        for key,name in SHEETS.items():
            d=tables[key];require(len(d)<1048576 and len(d.columns)<16384 and not d.columns.duplicated().any(),'Excel范围/列名错误 '+name)
            d.to_excel(w,sheet_name=name,index=False);s=w.sheets[name];s.freeze_panes(1,0);s.set_row(0,32);s.write_row(0,0,list(d.columns),header)
            if len(d.columns):s.autofilter(0,0,len(d),len(d.columns)-1)
            for i,c in enumerate(d.columns):
                if pd.api.types.is_datetime64_any_dtype(d[c]):s.set_column(i,i,13,datefmt)
                elif pd.api.types.is_numeric_dtype(d[c]):s.set_column(i,i,max(13,min(25,len(c)+1)),fmt if pd.api.types.is_float_dtype(d[c]) else None)
                else:
                    mx=int(d[c].astype(str).head(200).str.len().max()) if len(d) else 0;s.set_column(i,i,max(13,min(58,max(len(c)+1,mx+1))))


def verify_workbook(path,t,audit):
    # Stream row counts and header checks; full readback of critical numerical/interface tables.
    import openpyxl
    w=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        audit.check('Excel工作表顺序',w.sheetnames==list(SHEETS.values()))
        for k,n in SHEETS.items():
            s=w[n];audit.check('Excel行列 '+n,s.max_row==len(t[k])+1 and list(next(s.values))==list(t[k].columns))
    finally:w.close()
    for k,cols in [('overall',['N','Low_Risk_N','High_Risk_N','Uncertain_N','False_Safe_Rate','Determinate_Coverage']),('boot',['Point_Estimate','CI_Lower','CI_Upper','Valid_Replicates']),('delta',['Point_Estimate','CI_Lower','CI_Upper','Valid_Replicates']),('master',['Sample_ID','Observed','Actual_Exceedance']),('classification',['N','Recall','Specificity','ROC_AUC','AP','Brier_Score','Log_Loss']),('references',['Training_N','Q1','Q2'])]:
        g=pd.read_excel(path,sheet_name=SHEETS[k],engine='openpyxl');audit.check('Excel数值读回 '+k,close(g[cols],t[k][cols]))


def _read_detail_frame(path,record,key):
    """Read one logical table from the merged file, restoring its original column order."""
    cols=record['Columns'];tag=record.get('Dataset_Column')
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        filters=[(tag,'=',record['Dataset_Value'])] if tag else None
        table=pq.read_table(path,columns=cols,filters=filters)
        require([str(f.type) for f in table.schema]==record['Data_Types'],'11明细类型错误 '+key)
        frame=table.to_pandas()
    else:
        # CSV is only the existing smoke-test fallback; formal output is typed Parquet.
        usecols=([tag]+cols) if tag else cols
        frame=pd.read_csv(path,compression='gzip',usecols=usecols,low_memory=False)
        if tag:frame=frame.loc[frame[tag].eq(record['Dataset_Value']),cols]
        frame=frame.loc[:,cols].copy()
        for c,typ in zip(cols,record['Data_Types']):
            if typ.startswith('datetime64'):frame[c]=pd.to_datetime(frame[c])
            elif typ=='bool':
                values=frame[c].map(lambda v: {'true':True,'false':False,'1':True,'0':False}.get(str(v).lower(),np.nan))
                require(values.notna().all(),'11 CSV布尔读回错误 '+c);frame[c]=values.astype(bool)
            elif typ!='object' and typ!='string':frame[c]=frame[c].astype(typ)
    require(len(frame)==record['Rows'] and list(frame.columns)==cols,'11明细行列错误 '+key)
    return frame.reset_index(drop=True)


def read_risk_detail(dataset,output_dir=OUTPUT_DIR,verify_hash=True):
    """Return one original logical dataset using its manifest entry (v1 or v2 layout)."""
    directory=Path(output_dir);manifest=read_json(directory/MANIFEST)
    require(dataset in manifest['Detail_Files'],'未知11明细数据集 '+str(dataset))
    record=manifest['Detail_Files'][dataset];path=directory/record['File']
    if verify_hash:require(sha256_file(path)==record['SHA256'],'11明细指纹错误 '+record['File'])
    return _read_detail_frame(path,record,dataset)


def export_details(stage,details,fmt,audit):
    # Storage-only change: a typed union schema, one logical dataset per group of
    # rows, no joins, deduplication or changes to scientific values.
    stage=Path(stage);path=stage/(DETAIL_STEM+'.'+fmt);tag=DETAIL_DATASET_COLUMN
    require(bool(details) and all(tag not in d.columns and d.columns.is_unique for d in details.values()),'11明细类型列冲突')
    out={};rows=[];total=sum(len(d) for d in details.values())
    if fmt=='parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        tables={k:pa.Table.from_pandas(d,preserve_index=False).replace_schema_metadata(None) for k,d in details.items()}
        # Shared fields must have the same Arrow type. Fail rather than coerce values.
        field_types={}
        for table in tables.values():
            for field in table.schema:
                require(field.name not in field_types or field_types[field.name]==field.type,'11合并明细字段类型冲突 '+field.name)
                field_types[field.name]=field.type
        schema=pa.schema([pa.field(tag,pa.string())]+[pa.field(c,typ) for c,typ in field_types.items()])
        with pq.ParquetWriter(path,schema,compression='snappy') as writer:
            for key,table in tables.items():
                arrays=[pa.array([key]*len(table),type=pa.string())]
                arrays.extend(table[f.name] if f.name in table.column_names else pa.nulls(len(table),type=f.type) for f in list(schema)[1:])
                writer.write_table(pa.Table.from_arrays(arrays,schema=schema),row_group_size=65536)
        p=pq.ParquetFile(path)
        audit.check('合并明细总行列',p.metadata.num_rows==total and p.schema_arrow.equals(schema,check_metadata=False))
        # Verify all original columns and rows after filtering, not just selected metrics.
        for key,table in tables.items():
            back=pq.read_table(path,columns=table.column_names,filters=[(tag,'=',key)])
            audit.check('明细读回行列 '+key,len(back)==len(table) and back.schema.equals(table.schema,check_metadata=False))
            audit.check('明细完整读回 '+key,back.equals(table,check_metadata=False))
            out[key]=dict(Columns=table.column_names,Data_Types=[str(f.type) for f in table.schema])
    else:
        # Preserve the pre-existing CSV test option, with the same logical layout.
        merged=pd.concat([d.assign(**{tag:k}) for k,d in details.items()],ignore_index=True,sort=False)
        merged=merged[[tag]+[c for c in merged.columns if c!=tag]]
        merged.to_csv(path,index=False,compression={'method':'gzip','compresslevel':1});del merged
        counts=pd.read_csv(path,compression='gzip',usecols=[tag])[tag].value_counts().to_dict()
        audit.check('合并明细总行列',counts=={k:len(d) for k,d in details.items()})
        for key,d in details.items():
            out[key]=dict(Columns=list(d.columns),Data_Types=[str(x) for x in d.dtypes])
            r=dict(out[key],Rows=len(d),Dataset_Column=tag,Dataset_Value=key)
            back=_read_detail_frame(path,r,key)
            audit.check('明细读回行列 '+key,len(back)==len(d) and list(back.columns)==list(d.columns))
            for c in ['Sample_ID','Repeat','Decision_Code','N','Comparison_ID','Determinate_Coverage']:
                if c not in d:continue
                if pd.api.types.is_numeric_dtype(d[c]):audit.check('明细读回 '+key+' '+c,close(back[c],d[c]))
                else:audit.check('明细读回 '+key+' '+c,back[c].fillna('').astype(str).tolist()==d[c].fillna('').astype(str).tolist())
    digest=sha256_file(path);size=path.stat().st_size
    for key,d in details.items():
        r=out[key];r.update(File=path.name,Rows=len(d),Bytes=size,SHA256=digest,Dataset_Column=tag,Dataset_Value=key,File_Rows=total,Readback_Verified=True)
        rows.append(dict(Dataset=key,File=r['File'],Rows=r['Rows'],Bytes=r['Bytes'],SHA256=r['SHA256'],Columns=js(r['Columns']),Data_Types=js(r['Data_Types']),Readback_Verified=True,Kind='Machine_readable_detail',Dataset_Column=tag,Dataset_Value=key,File_Rows=total))
    return out,pd.DataFrame(rows)


def publish_directory(stage,dest):
    # Atomic same-volume directory move with rollback. Never touches outputs 01--10.
    stage=Path(stage);dest=Path(dest);old=dest.parent/('.'+dest.name+'_rollback_only');require((stage/MANIFEST).is_file() and not old.exists(),'发布前检查失败；请检查回滚目录')
    moved=False
    try:
        if dest.exists():os.replace(str(dest),str(old));moved=True
        os.replace(str(stage),str(dest))
    except BaseException:
        if moved and not dest.exists():os.replace(str(old),str(dest))
        raise
    if moved:shutil.rmtree(old)


def configuration(ctx,mode,fmt,repeats,blocks,figures):
    return dict(Mode=mode,Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Targets=TARGETS,Reference_mg_L=LIMITS,Primary_Target=TP,Calendar_Days=696,Outer_Windows=ctx['outer_windows'],Calibration_Windows=ctx['cal_windows'],Block_Lengths=blocks,Main_Block=14,Bootstrap_Repeats=repeats,Bootstrap_Seed=SEED,Bootstrap='Paired noncircular within-fold calendar blocks; fixed predictions; missing calendar dates retained; no p-values; descriptive percentile intervals',Interval='07 symmetric raw 90 primary, 95 sensitivity',Primary_Policies=POLICIES,AD_Sensitivity=SENS,AD_Novelty='Operation and model constant novelty excluded; Not-applicable allowed only for historical rules',Threshold_Rule='Frozen 03/07/10 rules; no reselection',Risk_Metrics='2x3; all records denominator; false-safe among negative judgments; zero denominator NA',Classification_Ranking='Fold N weighted AUC/AP; two-class score windows only; not pooled raw scores',Influent_Strata='TP dynamic observed training-only tertiles; common outer and proper references; missing Unknown',Minimum_Subgroup_N=MIN_N,Transition_Days=[7,3,14],Severe_TP='Observed > 1 mg/L; full record tracking',Time_Availability_Status=TIME_STATUS,Deployment_Status=DEPLOYMENT,Model_Refit_Count=0,Calibration_Refit_Count=0,Threshold_Reselection_Count=0,Formal_Outer_Test_Used_For_Selection=False,Detail_Format=fmt,Detail_Layout='Single file; Detail_Dataset identifies original logical table',Figures_Enabled=figures,Figure_Format='png',Figure_DPI=DPI,Checkpoints='None; lightweight analysis with atomic publication')


def finalize(ctx,audit,versions,stage,dest,mode,fmt,repeats,blocks,figures):
    start=time.time();t,details=assemble(ctx,audit,repeats,blocks);config=configuration(ctx,mode,fmt,repeats,blocks,figures);cfg=fingerprint(config)
    t['config']=pd.DataFrame([dict(Config_Key=k,Config_Value=cell_value(v)) for k,v in config.items()]);t['lineage']=pd.DataFrame([dict(Input_Key=k,Path=str(ctx['paths'][k]) if k in ctx['paths'] else 'Manifest_identity_only',SHA256=v,Verification='Actual_file_SHA256' if k in ctx['paths'] else 'Manifest_identity_only') for k,v in ctx['hashes'].items()])
    LOG.info('写出明细及图件');detailfiles,idx=export_details(stage,details,fmt,audit);del details
    figs=draw_figures(stage/'figures',t) if figures else pd.DataFrame(columns=['Figure','Source_Sheets','SHA256','Bytes','DPI']);t['figure_index']=figs
    t['detail_index']=pd.concat([idx,figs.rename(columns={'Figure':'File'}).assign(Kind='Figure')],ignore_index=True,sort=False)
    # rehash inputs after computations to guard against concurrent upstream rerun
    for k,p in ctx['paths'].items():audit.check('输入未变 '+k,sha256_file(p)==ctx['hashes'][k])
    audit.check('11不拟合及不重选阈值',config['Model_Refit_Count']==config['Calibration_Refit_Count']==config['Threshold_Reselection_Count']==0)
    t['audit']=pd.DataFrame(audit.rows);book=stage/WORKBOOK;LOG.info('Excel写出和读回');export_workbook(book,t)
    # Readback assertions are recorded in the manifest and in final workbook (two writes).
    verify_workbook(book,t,audit);t['audit']=pd.DataFrame(audit.rows);export_workbook(book,t)
    # Final workbook must match exact exported audit table; verify without adding duplicate checks.
    readback_audit=Audit();verify_workbook(book,t,readback_audit)
    checks=pd.read_excel(book,sheet_name=SHEETS['audit'],engine='openpyxl');require(len(checks)==len(audit.rows) and checks.Status.eq('PASS').all(),'最终核查表读回失败')
    h=dict(ctx['hashes']);h['Risk_Stratification_Script_SHA256']=sha256_file(__file__)
    manifest=dict(Run_Status='SUCCESS' if mode=='FORMAL' else mode,Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Run_UTC=datetime.now(timezone.utc).isoformat(),Config=config,Config_Fingerprint=cfg,Fingerprints=h,Input_Paths={k:str(v) for k,v in ctx['paths'].items()},Dependency_Versions=versions,Workbook_SHA256=sha256_file(book),Output_Workbook=str(dest/WORKBOOK),Outer_Sample_Count=340,Actual_Positive_N=194,Actual_Negative_N=146,Risk_Method_Count=18,Risk_Policy_Count=len(POLICIES)+len(SENS),Risk_Sample_Detail_Count=detailfiles['risk_sample_detail']['Rows'],Model_Refit_Count=0,Calibration_Refit_Count=0,Threshold_Reselection_Count=0,Formal_Lineage_Verified=bool(ctx.get('formal_lineage')),Detail_Files=detailfiles,Figures=figs.to_dict('records'),Worksheet_Rows={SHEETS[k]:len(t[k]) for k in SHEETS},Check_Count=len(audit.rows),Final_Readback_Check_Count=len(readback_audit.rows),Readback_Verified=True,Readback_Scope='All sheet headers and row counts; critical numeric tables; merged detail schema and full Parquet logical-table readback (CSV test selected fields); no estimator deserialization',Elapsed_Seconds=time.time()-start)
    (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');return manifest


def load_risk_results(output_dir=OUTPUT_DIR,load_tables=True,verify_details=False):
    d=Path(output_dir);m=read_json(d/MANIFEST)
    require(m['Run_Status']=='SUCCESS' and m['Config']['Mode']=='FORMAL' and m['Formal_Lineage_Verified'] and m['Readback_Verified'] and m['Script_Version']==VERSION and m['Interface_Version']==INTERFACE_VERSION,'11未正式发布')
    require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'] and sha256_file(__file__)==m['Fingerprints']['Risk_Stratification_Script_SHA256'],'11配置或文件指纹不一致')
    if verify_details:
        checked={}
        for r in m['Detail_Files'].values():
            if r['File'] not in checked:checked[r['File']]=sha256_file(d/r['File'])
            require(checked[r['File']]==r['SHA256'],'11明细指纹错误 '+r['File'])
        for r in m['Figures']:require(sha256_file(d/r['Figure'])==r['SHA256'],'11图件指纹错误 '+r['Figure'])
    if not load_tables:return m
    return pd.read_excel(d/WORKBOOK,sheet_name=[SHEETS[k] for k in ['master','references','overall','boot','delta','wide','boundary','evidence','full_distribution','outer_distribution','interval_distribution']],engine='openpyxl'),m


# ---------- tests / CLI ----------
def self_tests(audit):
    y=np.array([0,1,0,1,0,1]);c=np.array(['Low','Low','High','High','Uncertain','Uncertain']);m=calculate_three_class_metrics(y,c)
    audit.check('自检2x3计数',all(m[k]==1 for k in COUNT_FIELDS));audit.check('自检覆盖和错误安全率',close([m['Determinate_Coverage'],m['False_Safe_Rate'],m['High_Risk_Recall'],m['Selective_Accuracy']],[2/3,.5,1/3,.5]));audit.check('自检无低风险NA',np.isnan(calculate_three_class_metrics([0,1],['High','Uncertain'])['False_Safe_Rate']));audit.check('自检全部拒绝NA',np.isnan(calculate_three_class_metrics([0,1],['Uncertain']*2)['Selective_Accuracy']));audit.check('自检空层',calculate_three_class_metrics([],[])['N']==0 and np.isnan(calculate_three_class_metrics([],[])['Determinate_Coverage']));audit.check('自检无正类',np.isnan(calculate_three_class_metrics([0],['Low'])['High_Risk_Recall']))
    audit.check('自检三分位边界和缺失',np.array_equal(levels([1,2,3,4,np.nan],2,3),['Low','Low','Middle','High','Unknown']));audit.check('自检重合阈值',np.array_equal(levels([1,2,3],2,2),['Low','Low','High']));audit.check('自检浓度分组',np.array_equal(tp_band(np.array([.3,.5,.7,1.,1.1])),['<=0.3','(0.3,0.5]','(0.5,0.7]','(0.7,1.0]','>1.0']));audit.check('自检分母零bootstrap',interval_summary([np.nan,np.nan])['Valid_Replicates']==0 and np.isnan(interval_summary([np.nan])['CI_Lower']))
    ix=np.array([[0,1,1,2],[3,3,2,0]]);w=calendar_weight_matrix(ix,4);a=np.array([[1,0],[0,0],[0,2],[3,4]]);audit.check('自检缺失日历日不压缩',np.array_equal(w@a,a[ix].sum(1)))
    d=pd.DataFrame(dict(Algorithm=['SVR','lag1','SVR','SVR'],Op_Support_P95=['Exact']*4,Model_Support_P95=['Not-applicable','Not-applicable','In-AD','In-AD'],Op_Constant_Level_Novelty=[False,False,True,False],Model_Constant_Level_Novelty=[False]*4,Imputation_Flag=[0,0,0,np.nan]));o,m,q=support_masks(d);audit.check('自检AD不适用与缺失质量',np.array_equal(o&m&q,[False,True,False,False]))
    g=pd.DataFrame(dict(Actual_Exceedance=[0,1,0,1],Predicted_Exceedance=[0,1,0,1],Risk_Score=[100.,101.,0.,1.],Evaluation_Probability=[np.nan]*4,Outer_Fold=[1,1,2,2]));z=binary_metrics(g);audit.check('自检跨折原始分数不拼接',z['ROC_AUC']==1 and roc_auc_score(g.Actual_Exceedance,g.Risk_Score)<1);audit.check('自检概率不可用',z['Valid_Probability_N']==0 and np.isnan(z['Brier_Score']));audit.check('自检单类别AP/AUC NA',np.isnan(binary_metrics(g.iloc[:1])['AP']))
    g=pd.DataFrame({'Observed':[.3,.7],'Predicted':[.4,.6],'Outer_Fold':[1,1]});z=regression_metrics(g);audit.check('自检回归偏差及分类',close([z['RMSE'],z['Bias'],z['Recall'],z['Specificity']],[.1,0,1,1]))
    d=distribution([.5,.51,np.nan],.5);audit.check('自检等于参考值未超限',d['Within_N']==d['Exceed_N']==d['N_missing']==1)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);dest=root/'out';dest.mkdir();(dest/'old.txt').write_text('old');stage=root/'stage';stage.mkdir();(stage/MANIFEST).write_text('{}');publish_directory(stage,dest);audit.check('自检正式目录替换',(dest/MANIFEST).is_file() and not (dest/'old.txt').exists() and not (root/'.out_rollback_only').exists())
    audit.check('自检方法定义无重复',len(set(INT_IDS+METHODS_10))==18 and len({p['Comparison_ID'] for p in comparison_pairs()})==len(comparison_pairs()))


def run(args):
    audit=Audit();self_tests(audit)
    if args.self_test:print('SELF_TEST PASS: %d checks'%len(audit.rows));return
    mode='SMOKE_TEST' if args.smoke_test else 'FORMAL';fmt=args.detail_format or 'parquet';require(mode!='FORMAL' or (fmt=='parquet' and not args.no_figures),'正式运行必须Parquet及正式图件；测试请用 --smoke-test')
    versions=deps(fmt);root=Path(args.root).resolve();dest=root/'outputs'/('11_risk_stratification_smoke' if args.smoke_test else '11_risk_stratification');dest.parent.mkdir(parents=True,exist_ok=True)
    lock=dest.parent/('.'+dest.name+'.lock');old=dest.parent/('.'+dest.name+'_rollback_only');require(not old.exists(),'检测到未完成发布回滚目录，请人工检查 '+str(old))
    fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd);stage=Path(tempfile.mkdtemp(prefix='.'+dest.name+'_stage_',dir=str(dest.parent)))
    try:
        LOG.info('校验01–10正式血缘；仅读取，不拟合');ctx=load_project_context(root,audit,versions)
        with threadpool_limits(limits=1):m=finalize(ctx,audit,versions,stage,dest,mode,fmt,20 if args.smoke_test else REPEATS,BLOCKS,not args.no_figures)
        publish_directory(stage,dest);LOG.info('%s: %d checks; outputs %s',m['Run_Status'],m['Check_Count'],dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
        if lock.exists():lock.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default=str(ROOT));p.add_argument('--self-test',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--detail-format',choices=['parquet','csv.gz']);p.add_argument('--no-figures',action='store_true');args=p.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');run(args)


if __name__=='__main__':main()
