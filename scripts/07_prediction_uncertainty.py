# -*- coding: utf-8 -*-
"""07 预测不确定性与预测区间。Python >=3.8。
正式运行: python 07_prediction_uncertainty.py [--resume] [--jobs 4]
--smoke-test 使用独立目录、TP首折和缩小网格；不可作为正式结果。
时间校准的经验区间不具有时间依赖数据下自动的理论覆盖保证。
v1.1.0: TP风险分为原始区间、回顾性条件判断和实际部署证据三个层次。
公共接口 classify_tp_interval_risk / summarize_tp_risk / predict_interval_bundle；
仅对称区间用于正式TP风险评价，非对称区间为敏感性分析。
时间可获得性未经验证不覆盖回顾性判断，也不代表实际部署已验证。
只加载可信项目自身的joblib。导入本模块不会启动实验。
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'07_prediction_uncertainty'
WORKBOOK='A2O_预测不确定性与预测区间分析结果.xlsx'
MANIFEST='prediction_uncertainty_manifest.json'
VERSION='A2O_07_prediction_uncertainty_v1.1.0'
INTERFACE_VERSION='A2O_prediction_uncertainty_interface_v2'
STREAM_ID='interval_regression'
TP_REFERENCE=0.5
TIME_STATUS='Unverified_date_only'
DEPLOYMENT_STATUS='Not_verified'
RISK_CLASSES=('Low','High','Uncertain')
IDENTITY_FIELDS=('Stream_ID','Training_Sample_Hash','Calibration_Sample_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID','Preprocessor_ID')
TARGETS=['eff.TP','eff.TN','eff.NH4+-N','eff.COD']
SHORT=dict(zip(TARGETS,['TP','TN','NH4','COD']))
ID,DATE,DAY='样本序号','Date','Calendar_Day'
METHODS=['Selected_Predictor','roll3']
FORMS=['Symmetric','Asymmetric']
LEVELS=[90,95]
BLOCKS=[7,14,28]
REPEATS=2000
SEED=20260620
MIN_CAL=30
DPI=600
LOG=logging.getLogger('A2O.prediction_uncertainty')

def require(ok,msg):
    if not bool(ok):raise ValueError(msg)

def sha256_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def jsonstr(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(x):return hashlib.sha256(jsonstr(x).encode('utf-8')).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def check_dependencies():
    import platform
    from importlib.metadata import version
    pkgs={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','statsmodels':'statsmodels','Pillow':'PIL'}
    out={'Python':platform.python_version()};bad=[]
    for p,m in pkgs.items():
        try:importlib.import_module(m);out[p]=version(p)
        except Exception as e:bad.append((p,str(e)))
    require(not bad,'依赖缺失：\n'+'\n'.join(p+': '+e for p,e in bad)+'\n当前解释器 '+sys.executable+'\n安装: "'+sys.executable+'" -m pip install '+' '.join(p for p,e in bad))
    return out

if __name__=='__main__' and not any(x in sys.argv[1:] for x in ('-h','--help')):
    try:check_dependencies()
    except Exception as e:print('ERROR | '+str(e));sys.exit(1)

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel,parallel_backend
from threadpoolctl import threadpool_limits
from openpyxl import load_workbook

class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append({'Check':name,'Status':'PASS' if bool(ok) else 'FAIL','Detail':str(detail)})
        require(ok,name+': '+str(detail))

def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=tol,rtol=tol,equal_nan=True))
def add(rows,key,data,**meta):
    d=data.copy() if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    for k,v in meta.items():d[k]=v
    if len(d):rows[key].append(d)

def load_project_context(root,audit):
    root=Path(root).resolve();sys.path.insert(0,str(root/'scripts'))
    ad=importlib.import_module('06_generalization_ad');ab=importlib.import_module('04_ablation_baseline')
    for mod,filename in [(ad,'06_generalization_ad.py'),(ab,'04_ablation_baseline.py')]:
        require(Path(mod.__file__).resolve()==(root/'scripts'/filename).resolve(),'模块路径不一致 '+filename)
    require(ad.INTERFACE_VERSION=='A2O_generalization_ad_interface_v1','06接口版本不兼容')
    ctx=ad.load_project_context(root,audit);directory=root/'outputs'/'06_generalization_ad'
    paths={'Generalization_Script_SHA256':root/'scripts'/'06_generalization_ad.py','Generalization_Workbook_SHA256':directory/ad.WORKBOOK,'Generalization_Manifest_SHA256':directory/ad.MANIFEST}
    hashes={k:sha256_file(v) for k,v in paths.items()};m=read_json(paths['Generalization_Manifest_SHA256'])
    audit.check('06正式结果',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Config']['Mode']=='FORMAL' and m['Initial_Fit_Count']==152280 and len(m['Model_Packages'])==36)
    audit.check('06配置及自身指纹',fingerprint(m['Config'])==m['Config_Fingerprint'] and m['Workbook_SHA256']==hashes['Generalization_Workbook_SHA256'] and m['Fingerprints']['Generalization_Script_SHA256']==hashes['Generalization_Script_SHA256'])
    for k,v in ctx['hashes'].items():audit.check('06血缘 '+k,m['Fingerprints'].get(k)==v)
    # 仅核查实际使用的文件；不加载/要求此前模型包。其清单指纹与03记录交叉核查。
    for r in ctx['nm']['Model_Packages']:
        k='Outer_Model_'+SHORT[r['Target']]+'_'+str(r['Outer_Fold']);audit.check('06外层包记录 '+k,m['Fingerprints'].get(k)==r['SHA256'])
    ctx['paths'].update(paths);ctx['hashes'].update(hashes);ctx.update(ad=ad,ab=ab,gm=m)
    return ctx

def make_calibration_windows(calendar_days=696,outer_windows=None):
    """公共时间边界；10可复用。采用日历而非有效样本比例。"""
    n=int(calendar_days)
    if outer_windows is None:
        cuts=[348,417,487,557,626,696] if n==696 else [n*k//10 for k in range(5,11)]
        outer_windows=[{'Fold':i+1,'Train_Start':1,'Train_End':a,'Test_Start':a+1,'Test_End':b} for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
    result=[]
    for w in outer_windows:
        end=int(w['Train_End']);start=int(w['Train_Start']);p=start-1+4*(end-start+1)//5
        require(start<=p<end<int(w['Test_Start'])<=int(w['Test_End'])<=n and end+1==w['Test_Start'],'非法时间边界')
        result.append({**w,'Proper_Start':start,'Proper_End':p,'Calibration_Start':p+1,'Calibration_End':end})
    return result

def split_frames(frame,w):
    return tuple(frame[frame[DAY].between(w[a],w[b])].copy().reset_index(drop=True) for a,b in [('Proper_Start','Proper_End'),('Calibration_Start','Calibration_End'),('Test_Start','Test_End')])

def fit_residual_calibration(observed,predicted,level,form='Symmetric'):
    """主方法为有限样本阶统计量（整数运算）；辅助有符号经验分位数。"""
    require(level in LEVELS and form in FORMS,'未知区间设置')
    y=np.asarray(observed,dtype=float);p=np.asarray(predicted,dtype=float)
    require(y.shape==p.shape and y.ndim==1,'校准形状错误')
    e=(y-p)[np.isfinite(y)&np.isfinite(p)];m=len(e);k=((m+1)*int(level)+99)//100
    result={'Level':int(level),'Interval_Form':form,'Calibration_N':m,'Calibration_Expected_N':len(y),'Order_K':k if form=='Symmetric' else None,'Status':'SUCCESS','Q_Absolute':None,'Offset_Lower':None,'Offset_Upper':None,'Quantile_Method':'exact_order_statistic' if form=='Symmetric' else 'linear_empirical'}
    if m<MIN_CAL or (form=='Symmetric' and k>m):
        result['Status']='Insufficient_calibration' if m<MIN_CAL else 'Order_exceeds_sample';return result
    if form=='Symmetric':
        q=float(np.sort(np.abs(e))[k-1]);result.update(Q_Absolute=q,Offset_Lower=-q,Offset_Upper=q)
    else:
        a=(100-level)/200;lo,hi=np.quantile(e,[a,1-a]);result.update(Offset_Lower=float(lo),Offset_Upper=float(hi))
    return result

def construct_prediction_interval(predicted,calibration):
    p=np.asarray(predicted,dtype=float);require(p.ndim==1,'预测应为一维')
    valid=np.isfinite(p)&(calibration['Status']=='SUCCESS');lo=np.full(len(p),np.nan);hi=lo.copy()
    if calibration['Status']=='SUCCESS':
        lo[valid]=p[valid]+calibration['Offset_Lower'];hi[valid]=p[valid]+calibration['Offset_Upper']
    valid &= np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)
    lo[~valid]=np.nan;hi[~valid]=np.nan
    lnn=np.maximum(lo,0);unn=hi.copy();nv=valid&(lnn<=unn)
    lnn[~nv]=np.nan;unn[~nv]=np.nan
    return pd.DataFrame({'Lower_Raw':lo,'Upper_Raw':hi,'Interval_Valid':valid,'Lower_Nonnegative':lnn,'Upper_Nonnegative':unn,'Nonnegative_Valid':nv,'Negative_Point':np.isfinite(p)&(p<0),'Negative_Upper':valid&(hi<0),'Output_Abnormal':~np.isfinite(p)|(p<0)|(valid&(hi<0))})

def interval_components(y,lo,hi,level):
    y,lo,hi=(np.asarray(x,dtype=float) for x in (y,lo,hi));valid=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)
    lower=y<lo;upper=y>hi;alpha=(100-level)/100;w=hi-lo
    score=w+2/alpha*np.maximum(lo-y,0)+2/alpha*np.maximum(y-hi,0)
    def masked(a):return np.where(valid,a,np.nan)
    return pd.DataFrame({'Covered':masked(~(lower|upper)),'Width':masked(w),'Interval_Score':masked(score),'Lower_Miss':masked(lower),'Upper_Miss':masked(upper),'Lower_Miss_Amount':masked(np.maximum(lo-y,0)),'Upper_Miss_Amount':masked(np.maximum(y-hi,0))})

def calculate_interval_metrics(y,lo,hi,level):
    d=interval_components(y,lo,hi,level);v=d.dropna();n=len(v);total=len(d)
    return {'N':total,'Valid_Interval_N':n,'Interval_Availability':n/total if total else np.nan,'PICP':v.Covered.mean(),'Coverage_Gap':v.Covered.mean()-level/100,'MPIW':v.Width.mean(),'Median_Width':v.Width.median(),'Width_P95':v.Width.quantile(.95),'Mean_Interval_Score':v.Interval_Score.mean(),'Covered_N':int(v.Covered.sum()),'Lower_Miss_N':int(v.Lower_Miss.sum()),'Upper_Miss_N':int(v.Upper_Miss.sum()),'Lower_Miss_Rate':v.Lower_Miss.mean(),'Upper_Miss_Rate':v.Upper_Miss.mean(),'Evidence':'Descriptive_small_N' if n<10 else 'Descriptive'}

# ---------- 风险接口（不读取实测标签、不拟合、不改变阈值） ----------
def _flag(series, name, missing_value):
    """仅接受布尔值/0/1；缺失按明确的保守口径处理，不把字符串 False 当 True。"""
    require(series.dropna().isin([True,False,0,1]).all(),'非法布尔标记 '+name)
    return series.fillna(missing_value).astype(bool)


def classify_tp_interval_risk(frame):
    """正式对称TP区间的统一风险判定；不需要 Observed。
    原始判别只依据输出有效性及阈值；条件判别再应用预设AD和输入质量规则。
    时间证据是独立部署限制（本数据只有日期），不能视为模型质量标记。
    返回副本，不改变预测值/区间/适用域；保留全部记录。
    """
    d=frame.copy()
    required=['Target','Algorithm','Interval_Form','Predicted','Lower_Raw','Upper_Raw',
              'Interval_Valid','Output_Abnormal','Op_Support_P95','Model_Support_P95',
              'Model_Constant_Level_Novelty','Imputation_Flag']
    require(set(required)<=set(d.columns),'TP风险接口缺少字段：'+str(sorted(set(required)-set(d.columns))))
    require(d.Target.eq('eff.TP').all() and d.Interval_Form.eq('Symmetric').all(),'正式风险接口仅接受TP对称区间')
    p,lo,hi=(pd.to_numeric(d[c],errors='raise').to_numpy(dtype=float) for c in ['Predicted','Lower_Raw','Upper_Raw'])
    valid=_flag(d.Interval_Valid,'Interval_Valid',False).to_numpy() & np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)&np.isfinite(p)
    abnormal=_flag(d.Output_Abnormal,'Output_Abnormal',True).to_numpy() | ~np.isfinite(p)|(p<0)|(np.isfinite(hi)&(hi<0))
    d['Reference_mg_L']=TP_REFERENCE
    d['Interval_Valid']=valid;d['Output_Abnormal']=abnormal
    d['Interval_Position']=np.select([~valid,hi<=TP_REFERENCE,lo>TP_REFERENCE],['Unavailable','Below_or_equal','Above'],default='Crosses')
    d['Operation_AD_Flag']=~d.Op_Support_P95.isin(['Exact','Neighbor'])
    baseline=d.Algorithm.isin(['lag1','roll3'])
    # 只有真正的无拟合历史规则允许 Not-applicable；ML缺少AD不可当作通过。
    d['Model_AD_Flag']=~((~baseline & d.Model_Support_P95.eq('In-AD')) | (baseline & d.Model_Support_P95.eq('Not-applicable')))
    d['Constant_Level_Novelty_Flag']=_flag(d.Model_Constant_Level_Novelty,'Model_Constant_Level_Novelty',True)
    if 'Op_Constant_Level_Novelty' in d:
        d['Constant_Level_Novelty_Flag'] |= _flag(d.Op_Constant_Level_Novelty,'Op_Constant_Level_Novelty',True)
    d['AD_Low_Trust']=d.Operation_AD_Flag|d.Model_AD_Flag|d.Constant_Level_Novelty_Flag
    imp=pd.to_numeric(d.Imputation_Flag,errors='raise').to_numpy(dtype=float)
    require((~np.isfinite(imp)|((imp>=0)&(imp==np.floor(imp)))).all(),'非法插补计数')
    d['Input_Imputed']=np.isfinite(imp)&(imp>0)
    d['Input_Quality_Unknown']=~np.isfinite(imp)
    d['Conditional_Low_Trust']=d.AD_Low_Trust|d.Output_Abnormal|~d.Interval_Valid|d.Input_Imputed|d.Input_Quality_Unknown
    d['Raw_Risk_Class']=np.select([valid&~abnormal&(hi<=TP_REFERENCE),valid&~abnormal&(lo>TP_REFERENCE)],['Low','High'],default='Uncertain')
    d['Conditional_Risk_Class']=np.where(d.Conditional_Low_Trust,'Uncertain',d.Raw_Risk_Class)
    flags=[('Operation_AD_Flag','Operation_AD_insufficient'),('Model_AD_Flag','Model_AD_insufficient'),('Constant_Level_Novelty_Flag','Constant_level_novelty'),('Input_Imputed','Input_imputed'),('Input_Quality_Unknown','Input_quality_unknown'),('Output_Abnormal','Abnormal_output')]
    reason_lists=[[] for _ in range(len(d))]
    for col,reason in flags+[('Interval_Invalid','Interval_invalid')]:
        mask=~d.Interval_Valid if col=='Interval_Invalid' else d[col]
        for i in np.flatnonzero(mask.to_numpy()):reason_lists[i].append(reason)
    d['Conditional_Low_Trust_Reason']=[' | '.join(r) if r else 'No_restriction' for r in reason_lists]
    d['Risk_Uncertainty_Reason']=[' | '.join(r+(['Interval_crosses_reference'] if pos=='Crosses' else [])) or 'No_restriction' for r,pos in zip(reason_lists,d.Interval_Position)]
    d['Time_Availability_Status']=TIME_STATUS
    d['Time_Availability_Assumption']='Date_only; actual lab reporting time unverified'
    d['Deployment_Status']=DEPLOYMENT_STATUS
    return d


def summarize_tp_risk(frame):
    """按相同外层样本汇总原始及条件判别，分母为零返回 NaN。
    部署状态未验证，不计算虚构的部署性能。实测标签仅在本评价函数使用。
    """
    require('Observed' in frame and np.isfinite(frame.Observed.to_numpy(dtype=float)).all(),'风险评价需要有限实测值')
    rows=[]
    def ratio(a,b):return a/b if b else np.nan
    for (method,level),g in frame.groupby(['Method','Level'],sort=False):
        for fold,z in [(0,g)]+list(g.groupby('Outer_Fold')):
            y=z.Observed.to_numpy(dtype=float)>TP_REFERENCE;total=len(z);pos=int(y.sum())
            for scope,col in [('Raw_interval','Raw_Risk_Class'),('Retrospective_conditional','Conditional_Risk_Class')]:
                c=z[col].to_numpy();require(np.isin(c,RISK_CLASSES).all(),'非法风险类别')
                low=c=='Low';high=c=='High';unc=c=='Uncertain';nl,nh,nu=(int(x.sum()) for x in [low,high,unc]);fs=int((low&y).sum());hp=int((high&y).sum())
                rows.append({'Target':'eff.TP','Method':method,'Level':int(level),'Outer_Fold':int(fold),'Risk_Scope':scope,'N':total,'Actual_Exceedance_N':pos,'Actual_Within_N':total-pos,'Low_Risk_N':nl,'High_Risk_N':nh,'Uncertain_N':nu,'Determinate_Coverage':ratio(nl+nh,total),'Uncertain_Rate':ratio(nu,total),'Low_Actual_Within_N':nl-fs,'False_Safe_N':fs,'False_Safe_Rate':ratio(fs,nl),'Exceedance_Assigned_Low_Rate':ratio(fs,pos),'High_Actual_Exceedance_N':hp,'High_Actual_Within_N':nh-hp,'High_Risk_Precision':ratio(hp,nh),'High_Risk_Recall':ratio(hp,pos),'Uncertain_Actual_Exceedance_N':int((unc&y).sum()),'Uncertain_Actual_Within_N':int((unc&~y).sum()),'Time_Availability_Status':TIME_STATUS,'Deployment_Status':DEPLOYMENT_STATUS})
    return pd.DataFrame(rows)


def identity_hash(frame):
    """身份指纹包含日期与日历位置，统一整数类型；不读取实测标签。"""
    return fingerprint([[int(i),pd.Timestamp(d).date().isoformat(),int(k)] for i,d,k in frame[[ID,DATE,DAY]].itertuples(index=False,name=None)])


def model_identity(package,mid):
    """以同一训练身份和实际模型为键；历史规则不虚构预处理器/特征AD。"""
    b=package['Models'][mid];base={'Stream_ID':STREAM_ID,'Target':package['Target'],'Fold':int(package['Window']['Fold']),'Training_Sample_Hash':package['Training_Sample_Hash'],'Run_Fingerprint':fingerprint(package['Fingerprints'])}
    model_key={**base,'Model_ID':mid}
    return {'Stream_ID':STREAM_ID,'Training_Sample_Hash':package['Training_Sample_Hash'],'Calibration_Sample_Hash':package['Calibration_Sample_Hash'],'Operation_AD_Reference_ID':fingerprint({**base,'Space':'Operation'}),'Model_AD_Reference_ID':fingerprint({**model_key,'Space':'Full'}) if mid in package['Feature_AD'] else 'Not-applicable','Preprocessor_ID':fingerprint({**model_key,'Object':'Preprocessor'}) if b['Preprocessor_State'] is not None else 'Not-applicable'}


def self_tests(audit):
    r=np.arange(70,dtype=float);a=fit_residual_calibration(r,np.zeros(70),90);b=fit_residual_calibration(r,np.zeros(70),95)
    audit.check('阶统计量',a['Order_K']==64 and a['Q_Absolute']==63 and b['Order_K']==68 and b['Q_Absolute']==67)
    audit.check('不足30',fit_residual_calibration(r[:29],r[:29],90)['Status']!='SUCCESS')
    audit.check('零残差',fit_residual_calibration(r,r,95)['Q_Absolute']==0)
    q=construct_prediction_interval(np.array([-2.,0.,1.,np.nan]),fit_residual_calibration(r,r,90));audit.check('异常和物理下界',q.Output_Abnormal.tolist()==[True,False,False,True] and q.Nonnegative_Valid.tolist()==[False,True,True,False])
    v=calculate_interval_metrics([0,1,2,3],[0,0,0,0],[1,1,1,1],90);audit.check('边界覆盖及评分',v['Covered_N']==2 and v['Upper_Miss_N']==2 and close(v['Mean_Interval_Score'],16))
    a=fit_residual_calibration(r,np.zeros(70),90,'Asymmetric');audit.check('有符号残差',close([a['Offset_Lower'],a['Offset_Upper']],[3.45,65.55]))
    audit.check('固定日历边界',[w['Proper_End'] for w in make_calibration_windows()]==[278,333,389,445,500])
    # 覆盖阈值等号、跨阈值、负点预测、非有限/倒置区间、AD不足、基线与缺失。
    x=pd.DataFrame({'Target':'eff.TP','Algorithm':'SVR','Interval_Form':'Symmetric',
                    'Predicted':[.3,.7,.5,-.1,.2,.3,.3,.3,.3,.3,.3,.3,np.nan,.3,.3],
                    'Lower_Raw':[-.1,.500001,.5,-.3,.4,.1,.1,.1,.1,.1,.1,.1,.1,.1,-.4],
                    'Upper_Raw':[.5,.9,.8,.1,.3,.4,.4,.4,.4,.4,.4,.4,.4,np.inf,-.1],
                    'Interval_Valid':True,'Output_Abnormal':False,'Op_Support_P95':'Exact',
                    'Model_Support_P95':'In-AD','Model_Constant_Level_Novelty':False,'Imputation_Flag':0})
    x.loc[5,'Op_Support_P95']='Low';x.loc[6,'Model_Support_P95']='Out-of-AD';x.loc[7,'Model_Constant_Level_Novelty']=True;x.loc[8,'Imputation_Flag']=1;x.loc[9,['Algorithm','Model_Support_P95']]=['roll3','Not-applicable'];x.loc[10,'Model_Support_P95']='Not-applicable';x.loc[11,'Imputation_Flag']=np.nan
    z=classify_tp_interval_risk(x)
    audit.check('风险边界及异常输出',z.Raw_Risk_Class.tolist()==['Low','High','Uncertain','Uncertain','Uncertain','Low','Low','Low','Low','Low','Low','Low','Uncertain','Uncertain','Uncertain'])
    audit.check('风险AD/插补/基线规则',z.Conditional_Risk_Class.tolist()==['Low','High','Uncertain','Uncertain','Uncertain','Uncertain','Uncertain','Uncertain','Uncertain','Low','Uncertain','Uncertain','Uncertain','Uncertain','Uncertain'])
    audit.check('未知时间不覆盖条件风险',z.Time_Availability_Status.eq(TIME_STATUS).all() and z.Deployment_Status.eq(DEPLOYMENT_STATUS).all() and not z.Conditional_Low_Trust.iloc[0])
    audit.check('风险原因保留',z.loc[5,'Conditional_Low_Trust_Reason']=='Operation_AD_insufficient' and z.loc[2,'Risk_Uncertainty_Reason']=='Interval_crosses_reference')
    z=z.iloc[[1]].assign(Observed=.8,Method='Selected_Predictor',Level=90,Outer_Fold=1)
    q=summarize_tp_risk(z);audit.check('风险零分母',q.False_Safe_Rate.isna().all() and q.High_Risk_Recall.eq(1).all())

# ---------- AD、预测、区间专用包 ----------
def make_common(ctx,t,w,train,frame,phase,op_state):
    ad=ctx['ad'];infl='Inf.'+t[4:];obs=train[infl].dropna().to_numpy(dtype=float);q1,q2=np.quantile(obs,[1/3,2/3]) if len(obs) else (np.nan,np.nan)
    d=frame[[ID,DATE,DAY]+ad.RAW+['Operation_Block_ID','Operation_Combination_ID','Days_Since_Operation_Change','Transition_7d','Lag1_Source_ID','Lag1_Age_Days','Lag2_Source_ID','Lag2_Age_Days','Lag3_Source_ID','Lag3_Age_Days',t+'_lag1',t+'_lag2',t+'_roll3']].copy().rename(columns={ID:'Sample_ID',t+'_lag1':'Lag1_Predicted',t+'_lag2':'Lag2_Value',t+'_roll3':'Roll3_Predicted'})
    d['Target']=t;d['Outer_Fold']=w['Fold'];d['Phase']=phase;d['Stream_ID']=STREAM_ID;d['Observed']=frame[t].to_numpy(dtype=float);d['Proper_End']=w['Proper_End'];d['Calibration_End']=w['Calibration_End'];d['Influent_Value']=frame[infl].to_numpy(dtype=float);d['Influent_Level']=np.where(~np.isfinite(d.Influent_Value)|~np.isfinite(q1),'Unknown',np.where(d.Influent_Value<=q1,'Low',np.where(d.Influent_Value<=q2,'Middle','High')));d['DO_Group']=np.where(d.Aerobic_DO<=2,'Low_DO','Higher_DO');d['Transition_Group']=np.where(d.Transition_7d.isna(),'Unknown',np.where(d.Transition_7d==1,'Transition','Other_days'));d['History_Age_Group']=np.where(d.Lag1_Age_Days==1,'1d','>1d')
    ev=ad.evaluate_operation_ad(frame,op_state)
    for c in ev:d['Op_'+c]=ev[c].to_numpy()
    d['Seen_Operation']=np.where(d.Op_Exact_Match,'Seen','Unseen');d['Influent_Q1']=q1;d['Influent_Q2']=q2
    return d

def predict_interval_bundle(pre,n,ad,package,frame,method='Selected_Predictor',level=90,form='Symmetric'):
    """供后续推理使用：不接受真实标签作为区间参数，不更新模型/AD。"""
    require(package['Interface_Version']==INTERFACE_VERSION,'07模型包接口不兼容')
    mid=package['Role_Mapping'][method];b=package['Models'][mid];r=n.predict_model_bundle(pre,b,frame,return_members=True)
    q=package['Calibration'][method][form+'_'+str(level)];d=construct_prediction_interval(r['Predicted'],q);d['Predicted']=r['Predicted'];d['Imputation_Flag']=r['Imputation_Flag'];d['Model_ID']=mid
    d['Target']=package['Target'];d['Outer_Fold']=package['Window']['Fold'];d['Algorithm']=b['Algorithm'];d['Feature_Group']=b['Feature_Group'];d['Candidate_ID']=b['Candidate_ID'];d['Method']=method;d['Level']=level;d['Interval_Form']=form
    for k,v in model_identity(package,mid).items():d[k]=v
    for c in [ID,DATE,DAY]:
        if c in frame:d['Sample_ID' if c==ID else c]=frame[c].to_numpy()
    op=ad.evaluate_operation_ad(frame,package['Operation_AD'])
    for c in op:d['Op_'+c]=op[c].to_numpy()
    state=package['Feature_AD'].get(mid)
    if state is None:d['Model_Support_P95']='Not-applicable';d['Model_Constant_Level_Novelty']=False
    else:
        x=pre.transform_split_data(frame,b['Preprocessor_State']);ev=ad.evaluate_feature_ad(x['X'],state,x['X_unscaled'])
        for c in ev:d['Model_'+c]=ev[c].to_numpy()
    if package['Target']=='eff.TP' and form=='Symmetric':d=classify_tp_interval_risk(d)
    return d

def run_unit(ctx,t,w,grid,parallel,signature,path,audit):
    pre,n,ad=ctx['pre'],ctx['n'],ctx['ad'];f=w['Fold'];scope=ad.ScopedAudit(audit,f'{t} fold{f}');rows=defaultdict(list);meta={'Target':t,'Outer_Fold':f};tr,ca,te=split_frames(ctx['data'][t],w)
    scope.check('时间和样本隔离',len(tr)>0 and len(ca)>0 and len(te)>0 and tr[DAY].max()<ca[DAY].min() and ca[DAY].max()<te[DAY].min() and len(set(tr[ID])|set(ca[ID])|set(te[ID]))==len(tr)+len(ca)+len(te))
    for phase,d in [('Proper',tr),('Calibration',ca),('Test',te)]:
        ad.canonical_identity(d);scope.check(phase+'历史来源',all((pd.to_datetime(d['Lag'+str(k)+'_Source_Date'])<pd.to_datetime(d[DATE])).all() for k in (1,2,3)))
        add(rows,'phase_samples',d[[ID,DATE,DAY]].rename(columns={ID:'Sample_ID'}),**meta,Phase=phase)
    add(rows,'calibration_windows',[{**w,'Target':t,'Proper_N':len(tr),'Calibration_N':len(ca),'Test_N':len(te)}]);windows=pre.make_time_windows(ctx['days'],train_end=w['Proper_End'])
    scope.check('内层截止',max(x['Test_End'] for x in windows)==w['Proper_End'])
    search=n.run_inner_search(pre,tr,t,ctx['days'],w['Proper_End'],outer_fold=f,grid=grid,parallel=parallel,sink=None);ctx['freeze'].verify_search(n,pre,tr,t,search,grid,windows,scope)
    for key,tab in search['tables'].items():
        if tab:
            d=pd.DataFrame(tab)
            if 'Model_ID' in d:d['Search_Model_ID']=d.Model_ID;d['Model_ID']=d.Model_ID.str.replace('_fold','_interval_fold',n=1,regex=False)
            add(rows,'search_'+key,d)
    chosen={'Selected_Predictor':search['roles']['Selected_Predictor'],'roll3':next(r for r in search['baseline_rows'] if r['Algorithm']=='roll3')}
    unique={};rolemap={}
    for method,r in chosen.items():
        r=dict(r);r['Model_ID']=r['Model_ID'].replace('_fold','_interval_fold',1);rolemap[method]=r['Model_ID'];unique[r['Model_ID']]=r
    pkg={'Interface_Version':INTERFACE_VERSION,'Script_Version':VERSION,'Target':t,'Window':w,'Fingerprints':signature,'Role_Mapping':rolemap,'Models':{},'Calibration':{},'Calibration_Residuals':{},'Calibration_Sample_IDs':ca[ID].astype(int).tolist(),'Proper_Sample_IDs':tr[ID].astype(int).tolist(),'Feature_AD':{},'Operation_AD':ad.fit_operation_ad(tr)}
    pkg.update(Stream_ID=STREAM_ID,Training_Sample_Hash=identity_hash(tr),Calibration_Sample_Hash=identity_hash(ca))
    op=pkg['Operation_AD'];add(rows,'ad_threshold',[ad.threshold_record(op,**meta,Model_ID='Operation',Space='Operation')]);add(rows,'ad_loo',ad.loo_frame(op),**meta,Model_ID='Operation',Space='Operation')
    add(rows,'op_reference',pd.DataFrame(op['unique'],columns=op['columns']).assign(Reference_Sample_ID=op['reference_ids'],Train_Count=op['counts']),**meta)
    results={};final=0
    for mid,r in unique.items():
        b=n.fit_model_bundle(pre,tr,r,fingerprints=signature);pkg['Models'][mid]=b;final+=len(b['Estimators']);scope.check(mid+'训练身份',b['Train_Sample_IDs']==tr[ID].astype(int).tolist() and b['Train_End_Day']<=w['Proper_End'])
        for z,info in zip(b['Seeds'],b['Fit_Info']):add(rows,'final_fit',[{**meta,'Model_ID':mid,'Seed':str(z),'Algorithm':b['Algorithm'],**info}])
        s=b['Preprocessor_State'];results[mid]={}
        if s is not None:
            x=pre.transform_split_data(tr,s,training=True);cols=b['Feature_Columns'];state=ad.fit_feature_ad(x['X'],cols,tr[ID].to_numpy(),x['X_unscaled']);pkg['Feature_AD'][mid]=state
            add(rows,'ad_threshold',[ad.threshold_record(state,**meta,Model_ID=mid,Space='Full')]);add(rows,'ad_loo',ad.loo_frame(state),**meta,Model_ID=mid,Space='Full')
            add(rows,'final_scaler',[{**meta,'Model_ID':mid,'Feature':c,'Mean':s['scaler'].mean_[j],'Scale':s['scaler'].scale_[j],'Variance':s['scaler'].var_[j],'Train_Median':s['medians'].get(c)} for j,c in enumerate(cols)])
            scope.check(mid+'Scaler训练统计',close(x['X_unscaled'].mean(),s['scaler'].mean_) and close(x['X_unscaled'].var(ddof=0),s['scaler'].var_))
            add(rows,'final_imputation',x['imputation_summary'],**meta,Model_ID=mid,Phase='Proper');add(rows,'final_imputation_detail',x['audit'],**meta,Model_ID=mid,Phase='Proper')
        b.update(model_identity(pkg,mid))
        scope.check(mid+' AD训练参照身份',set(op['reference_ids'])<=set(tr[ID]) and (s is None or set(pkg['Feature_AD'][mid]['reference_ids'])<=set(tr[ID])))
        for phase,d in [('Calibration',ca),('Test',te)]:
            p=n.predict_model_bundle(pre,b,d,return_members=True);results[mid][phase]=p
            if p['Members']:
                scope.check(mid+' '+phase+'成员平均',close(p['Predicted'],np.mean(np.stack(list(p['Members'].values())),axis=0)))
                for z,pred in p['Members'].items():add(rows,'member_predictions',pd.DataFrame({'Sample_ID':d[ID],'Date':d[DATE],'Calendar_Day':d[DAY],'Observed':d[t],'Predicted':pred}),**meta,Model_ID=mid,Phase=phase,Seed=z)
            if s is not None:
                x=pre.transform_split_data(d,s);add(rows,'final_imputation',x['imputation_summary'],**meta,Model_ID=mid,Phase=phase);add(rows,'final_imputation_detail',x['audit'],**meta,Model_ID=mid,Phase=phase)
    for method,mid in rolemap.items():
        b=pkg['Models'][mid];p=results[mid]['Calibration']['Predicted'];e=ca[t].to_numpy(dtype=float)-p;pkg['Calibration_Residuals'][method]=e;pkg['Calibration'][method]={}
        add(rows,'residual_stats',[{**meta,'Method':method,'Model_ID':mid,'N':len(e),'Mean':np.mean(e),'SD':np.std(e,ddof=1) if len(e)>1 else np.nan,**{'P'+str(q):np.percentile(e,q) for q in [0,2.5,5,25,50,75,95,97.5,100]}}])
        for form in FORMS:
            for level in LEVELS:
                q=fit_residual_calibration(ca[t],p,level,form);pkg['Calibration'][method][form+'_'+str(level)]=q;add(rows,'calibration_parameters',[{**meta,'Method':method,'Model_ID':mid,**model_identity(pkg,mid),**q}])
        for phase,d in [('Calibration',ca),('Test',te)]:
            p=results[mid][phase]['Predicted'];common=make_common(ctx,t,w,tr,d,phase,op);common['Method']=method;common['Model_ID']=mid;common['Algorithm']=b['Algorithm'];common['Feature_Group']=b['Feature_Group'];common['Candidate_ID']=b['Candidate_ID'];common['Predicted']=p;common['Calibration_Residual']=common.Observed-p;common['Residual']=p-common.Observed;common['Abs_Error']=abs(common.Residual);common['Imputation_Flag']=results[mid][phase]['Imputation_Flag']
            state=pkg['Feature_AD'].get(mid)
            if state is not None:
                x=pre.transform_split_data(d,b['Preprocessor_State']);ev=ad.evaluate_feature_ad(x['X'],state,x['X_unscaled'])
                for c in ev:common['Model_'+c]=ev[c].to_numpy()
                scope.check(mid+' '+phase+'AD最近参照',set(ev.Nearest_Train_Sample_ID)<=set(tr[ID]))
            else:common['Model_Support_P95']='Not-applicable';common['Model_Constant_Level_Novelty']=False
            for k,v in model_identity(pkg,mid).items():common[k]=v
            scope.check(method+' '+phase+'运行AD最近参照',set(common.Op_Nearest_Train_Sample_ID)<=set(tr[ID]))
            add(rows,'ad_predictions',common)
            add(rows,'calibration_predictions' if phase=='Calibration' else 'point_predictions',common)
            if phase!='Test':continue
            intervals={}
            for form in FORMS:
                for level in LEVELS:
                    q=pkg['Calibration'][method][form+'_'+str(level)];iv=construct_prediction_interval(p,q);a=pd.concat([common.reset_index(drop=True),iv],axis=1);a['Level']=level;a['Interval_Form']=form;a['Calibration_N']=q['Calibration_N'];a['Calibration_Status']=q['Status'];a['Offset_Lower']=q['Offset_Lower'];a['Offset_Upper']=q['Offset_Upper'];comp=interval_components(a.Observed,a.Lower_Raw,a.Upper_Raw,level);a=pd.concat([a,comp],axis=1);intervals[(form,level)]=a
                    scope.check(method+form+str(level)+'区间覆盖计数',int(a.Interval_Valid.sum())==int(a.Covered.sum()+a.Lower_Miss.sum()+a.Upper_Miss.sum()))
                    add(rows,'test_intervals',a)
            for form in FORMS:
                l,h=intervals[(form,90)],intervals[(form,95)];valid=l.Interval_Valid&h.Interval_Valid
                scope.check(method+form+'区间嵌套',((h.Lower_Raw[valid]<=l.Lower_Raw[valid]+1e-12)&(h.Upper_Raw[valid]>=l.Upper_Raw[valid]-1e-12)).all())
    # AD参照表直接携带与逐样本预测相同的参照ID，避免后续仅凭折号联接。
    op_meta=model_identity(pkg,rolemap['Selected_Predictor'])
    for key in ['ad_threshold','ad_loo','op_reference']:
        for tab in rows[key]:
            if 'Model_ID' not in tab:tab['Model_ID']='Operation'
            mid=tab.Model_ID.iloc[0]
            ident=({**op_meta,'Model_AD_Reference_ID':'Not-applicable','Preprocessor_ID':'Not-applicable'}
                   if mid=='Operation' else model_identity(pkg,mid))
            for k,v in ident.items():tab[k]=v
            scope.check(key+' '+str(mid)+' AD参照ID',tab.Operation_AD_Reference_ID.eq(op_meta['Operation_AD_Reference_ID']).all())
    path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(pkg,path,compress=3);loaded=joblib.load(path)
    scope.check('模型包流及训练校准身份',loaded['Stream_ID']==STREAM_ID and loaded['Training_Sample_Hash']==identity_hash(tr) and loaded['Calibration_Sample_Hash']==identity_hash(ca))
    maxdiff=0.
    for method,mid in rolemap.items():
        for phase,d in [('Calibration',ca),('Test',te)]:
            p=n.predict_model_bundle(pre,loaded['Models'][mid],d);scope.check(method+phase+'读回点预测',close(p,results[mid][phase]['Predicted']));maxdiff=max(maxdiff,float(np.max(abs(p-results[mid][phase]['Predicted']))))
        for form in FORMS:
            for level in LEVELS:
                z=predict_interval_bundle(pre,n,ad,loaded,te,method,level,form);q=construct_prediction_interval(results[mid]['Test']['Predicted'],pkg['Calibration'][method][form+'_'+str(level)]);scope.check(method+form+str(level)+'读回区间',close(z[['Lower_Raw','Upper_Raw']],q[['Lower_Raw','Upper_Raw']]))
                if t=='eff.TP' and form=='Symmetric':
                    batch=next(a for a in rows['test_intervals'] if a.Method.eq(method).all() and a.Level.eq(level).all() and a.Interval_Form.eq(form).all());expected=classify_tp_interval_risk(batch)
                    cols=['Raw_Risk_Class','Conditional_Risk_Class','Conditional_Low_Trust','Conditional_Low_Trust_Reason','Deployment_Status']+list(IDENTITY_FIELDS)
                    scope.check(method+str(level)+'风险公共接口与批量一致',z[cols].reset_index(drop=True).equals(expected[cols].reset_index(drop=True)))
    if rolemap['Selected_Predictor']==rolemap['roll3']:
        scope.check('roll3同身份复用',pkg['Calibration']['Selected_Predictor']==pkg['Calibration']['roll3'] and close(results[rolemap['roll3']]['Test']['Predicted'],te[t+'_roll3']))
    rec={**meta,'File':'models/'+path.name,'SHA256':sha256_file(path),'Model_N':len(unique),'Estimator_N':final,'Max_Reproduction_Diff':maxdiff,'Selected_Model_ID':rolemap['Selected_Predictor'],'Selected_Algorithm':pkg['Models'][rolemap['Selected_Predictor']]['Algorithm'],**model_identity(pkg,rolemap['Selected_Predictor'])};add(rows,'packages',[rec])
    counts=[len(search['tables']['initial_fold']),sum(not r['Reused_Initial_Seed'] and r['Inner_Fold']>0 for r in search['tables']['seed_review']),final];add(rows,'fit_counts',[{**meta,'Initial_Fits':counts[0],'Extra_Seed_Fits':counts[1],'Final_Fits':final}]);return rows,rec,counts

# ---------- 汇总和固定预测配对重采样 ----------
def summarize_intervals(d,group_cols):
    out=[]
    for key,g in d.groupby(group_cols,dropna=False,sort=False):
        if not isinstance(key,tuple):key=(key,)
        meta=dict(zip(group_cols,key));level=int(g.Level.iloc[0]);r=calculate_interval_metrics(g.Observed,g.Lower_Raw,g.Upper_Raw,level);nn=calculate_interval_metrics(g.Observed,g.Lower_Nonnegative,g.Upper_Nonnegative,level)
        out.append({**meta,**r,**{'Nonnegative_'+k:nn[k] for k in ['Valid_Interval_N','PICP','MPIW','Mean_Interval_Score','Interval_Availability']}})
    return pd.DataFrame(out)

def paired_interval_rows(d):
    keys=['Target','Outer_Fold','Sample_ID','Calendar_Day','Date','Level','Interval_Form'];cols=['Observed','Predicted','Covered','Width','Interval_Score','Lower_Miss','Upper_Miss','Interval_Valid']
    a=d[d.Method==METHODS[0]][keys+cols];b=d[d.Method==METHODS[1]][keys+cols];q=a.merge(b,on=keys,how='outer',suffixes=('_Selected','_Roll3'),validate='one_to_one',indicator=True)
    require(q._merge.eq('both').all() and close(q.Observed_Selected,q.Observed_Roll3),'区间配对身份错误');return q.drop(columns='_merge')

def pair_stats(q):
    both=q.Interval_Valid_Selected & q.Interval_Valid_Roll3;z=q[both];out={'N':len(q),'Paired_N':len(z),'Paired_Availability':len(z)/len(q) if len(q) else np.nan}
    for lab in ['Selected','Roll3']:
        out[lab+'_Availability']=q['Interval_Valid_'+lab].mean()
        for name,col in [('PICP','Covered'),('MPIW','Width'),('IS','Interval_Score'),('Upper_Miss_Rate','Upper_Miss')]:out[lab+'_'+name]=z[col+'_'+lab].mean()
        out[lab+'_RMSE']=np.sqrt(np.mean((z['Predicted_'+lab]-z['Observed_'+lab])**2))
    out['Delta_PICP']=out['Selected_PICP']-out['Roll3_PICP'];out['Delta_PICP_pp']=100*out['Delta_PICP']
    for k in ['MPIW','IS','RMSE','Upper_Miss_Rate']:out['Delta_'+k]=out['Roll3_'+k]-out['Selected_'+k]
    return out

def evaluate_interval_bootstrap(ctx,intervals,windows,audit):
    pair=paired_interval_rows(intervals);first=windows[0]['Test_Start'];last=windows[-1]['Test_End'];lengths=[w['Test_End']-w['Test_Start']+1 for w in windows];records=[];draws=[];summary=[];points=[]
    groups=list(pair.groupby(['Target','Interval_Form','Level'],sort=False));cols=['Covered','Width','Interval_Score','Upper_Miss']
    for key,q in groups:
        points.append({**dict(zip(['Target','Interval_Form','Level'],key)),'Outer_Fold':0,**pair_stats(q)})
        for f,g in q.groupby('Outer_Fold'):points.append({**dict(zip(['Target','Interval_Form','Level'],key)),'Outer_Fold':f,**pair_stats(g)})
    for block in BLOCKS:
        idx,rec=ctx['ab'].generate_calendar_block_indices(lengths,block,REPEATS,SEED,first);draws.extend(rec);audit.check('Bootstrap日历长度 '+str(block),idx.shape==(REPEATS,last-first+1));offset=0
        for length in lengths:
            audit.check('Bootstrap折边界 '+str(block)+' '+str(offset),((idx[:,offset:offset+length]>=offset)&(idx[:,offset:offset+length]<offset+length)).all());offset+=length
        for key,q in groups:
            m=dict(zip(['Target','Interval_Form','Level'],key));z=q.set_index('Calendar_Day').reindex(range(first,last+1));valid=(z.Interval_Valid_Selected==True)&(z.Interval_Valid_Roll3==True);counts=valid.to_numpy()[idx].sum(axis=1);d=pd.DataFrame({'Block_Length':block,'Repeat':np.arange(1,REPEATS+1,dtype=np.int64),'Paired_N':counts,'Status':np.where(counts>0,'SUCCESS','No_common_interval')})
            for lab in ['Selected','Roll3']:
                for nm,c in zip(['PICP','MPIW','IS','Upper_Miss_Rate'],cols):
                    v=z[c+'_'+lab].where(valid,0).fillna(0).to_numpy(dtype=float);d[lab+'_'+nm]=np.divide(v[idx].sum(axis=1),counts,out=np.full(REPEATS,np.nan),where=counts>0)
                err=((z['Observed_'+lab]-z['Predicted_'+lab])**2).where(valid,0).fillna(0).to_numpy(dtype=float);d[lab+'_RMSE']=np.sqrt(np.divide(err[idx].sum(axis=1),counts,out=np.full(REPEATS,np.nan),where=counts>0))
            d['Delta_PICP']=d.Selected_PICP-d.Roll3_PICP;d['Delta_PICP_pp']=100*d.Delta_PICP
            for c in ['MPIW','IS','RMSE','Upper_Miss_Rate']:d['Delta_'+c]=d['Roll3_'+c]-d['Selected_'+c]
            for k,v in m.items():d[k]=v
            records.append(d);pt=pair_stats(q)
            for c in [c for c in d.columns if c.startswith(('Selected_','Roll3_','Delta_'))]:
                v=d[c].dropna().to_numpy(dtype=float);lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan);summary.append({**m,'Block_Length':block,'Metric':c,'Point_Estimate':pt[c],'CI_Lower':lo,'CI_Upper':hi,'Valid_Repeats':len(v),'Invalid_Repeats':REPEATS-len(v),'Min_Paired_N':int(counts.min()),'Max_Paired_N':int(counts.max())})
            audit.check('Bootstrap共同样本 '+str(block)+' '+str(key),np.array_equal(counts,valid.to_numpy()[idx].sum(1)))
            if np.array_equal(q.Predicted_Selected,q.Predicted_Roll3) and close(q.Width_Selected,q.Width_Roll3):audit.check('相同基线差值 '+str(block)+' '+str(key),np.allclose(d.loc[counts>0,['Delta_PICP','Delta_MPIW','Delta_IS','Delta_RMSE']],0))
    return pd.DataFrame(points),pd.DataFrame(draws),pd.concat(records,ignore_index=True),pd.DataFrame(summary)

def build_summaries(ctx,tables,windows,audit):
    d=tables['test_intervals'].copy();common=['Target','Method','Interval_Form','Level'];tables['fold_metrics']=summarize_intervals(d,common+['Outer_Fold']);tables['pooled_metrics']=summarize_intervals(d,common)
    # 浓度分位仅事后诊断；按目标在外层实测数据计算，不参与任何区间参数。
    thresholds=[];parts=[]
    for t,g in d.groupby('Target',sort=False):
        obs=g.drop_duplicates('Sample_ID').Observed.to_numpy(dtype=float);q=np.quantile(obs,[.25,.5,.75]);g=g.copy();g['Observed_Quartile']=np.select([g.Observed<=q[0],g.Observed<=q[1],g.Observed<=q[2]],['Q1','Q2','Q3'],default='Q4');thresholds.append({'Target':t,'Q25':q[0],'Q50':q[1],'Q75':q[2],'Scope':'Posthoc_test_diagnostic'})
        if t=='eff.TP':g['TP_Concentration_Band']=np.select([g.Observed<=.5,g.Observed<=1,g.Observed<=2],['<=0.5','0.5-1.0','1.0-2.0'],default='>2.0')
        parts.append(g)
    d=pd.concat(parts,ignore_index=True);tables['test_intervals']=d;tables['concentration_thresholds']=pd.DataFrame(thresholds);groups=[]
    for dim in ['Op_Support_P95','Model_Support_P95','Seen_Operation','DO_Group','Transition_Group','Influent_Level','Observed_Quartile','History_Age_Group','TP_Concentration_Band']:
        if dim not in d:continue
        g=d[d[dim].notna()].rename(columns={dim:'Group_Value'});r=summarize_intervals(g,common+['Group_Value']);r['Dimension']=dim;groups.append(r)
    tables['subgroups']=pd.concat(groups,ignore_index=True)
    p=tables['point_predictions'];records=[]
    for keys,g in p.groupby(['Target','Method'],sort=False):
        for f,z in [(0,g)]+list(g.groupby('Outer_Fold')):records.append({'Target':keys[0],'Method':keys[1],'Outer_Fold':f,**ctx['n'].calc_metrics(z.Observed,z.Predicted)})
    tables['point_metrics']=pd.DataFrame(records)
    extreme=[]
    for (t,method),g in p.groupby(['Target','Method']):
        ids=g.nlargest(20,'Abs_Error').Sample_ID;extreme.append(d[(d.Target==t)&(d.Method==method)&d.Sample_ID.isin(ids)].assign(Diagnostic='Top20_absolute_error'))
        if t=='eff.TP':extreme.append(d[(d.Target==t)&(d.Method==method)&d.Sample_ID.isin(g.nlargest(20,'Observed').Sample_ID)].assign(Diagnostic='TP_top20_observed'))
    extreme.append(d[(d.Lower_Miss==1)|(d.Upper_Miss==1)].assign(Diagnostic='Not_covered'));tables['extremes']=pd.concat(extreme,ignore_index=True)
    risk=classify_tp_interval_risk(d[(d.Target=='eff.TP')&(d.Interval_Form=='Symmetric')].copy())
    risk['Actual_Exceedance']=(risk.Observed>TP_REFERENCE).astype(int)
    tables['tp_risk_interface']=risk
    summary=summarize_tp_risk(risk);tables['tp_risk_summary']=summary
    audit.check('TP风险类别总数',((summary.Low_Risk_N+summary.High_Risk_N+summary.Uncertain_N)==summary.N).all())
    audit.check('TP真实超限计数',((summary.False_Safe_N+summary.High_Actual_Exceedance_N+summary.Uncertain_Actual_Exceedance_N)==summary.Actual_Exceedance_N).all())
    audit.check('TP真实未超限计数',((summary.Low_Actual_Within_N+summary.High_Actual_Within_N+summary.Uncertain_Actual_Within_N)==summary.Actual_Within_N).all())
    audit.check('TP条件判别仅可拒绝',((risk.Conditional_Risk_Class=='Uncertain')|(risk.Conditional_Risk_Class==risk.Raw_Risk_Class)).all())
    audit.check('TP异常或低可信不作明确判断',risk.loc[risk.Conditional_Low_Trust,'Conditional_Risk_Class'].eq('Uncertain').all() and risk.loc[risk.Output_Abnormal|~risk.Interval_Valid,'Raw_Risk_Class'].eq('Uncertain').all())
    audit.check('TP时间状态独立',risk.Deployment_Status.eq(DEPLOYMENT_STATUS).all() and risk.Time_Availability_Status.eq(TIME_STATUS).all())
    audit.check('TP零分母正确',summary.loc[summary.Low_Risk_N==0,'False_Safe_Rate'].isna().all() and summary.loc[summary.High_Risk_N==0,'High_Risk_Precision'].isna().all())
    audit.check('TP风险身份完整',risk[list(IDENTITY_FIELDS)].notna().all().all() and not risk.duplicated(['Target','Method','Outer_Fold','Sample_ID','Level']).any())
    refs=tables['ad_threshold'];op_refs=set(refs.loc[refs.Space=='Operation','Operation_AD_Reference_ID']);model_refs=set(refs.loc[refs.Space=='Full','Model_AD_Reference_ID'])
    audit.check('预测AD参照可追溯',set(d.Operation_AD_Reference_ID)<=op_refs and set(d.loc[d.Model_AD_Reference_ID!='Not-applicable','Model_AD_Reference_ID'])<=model_refs)
    # 按原因统计，允许一条记录触发多个原因，不强制互斥。
    reason_rows=[]
    for (method,level),g in risk.groupby(['Method','Level'],sort=False):
        for fold,z in [(0,g)]+list(g.groupby('Outer_Fold')):
            for c in ['Operation_AD_Flag','Model_AD_Flag','Constant_Level_Novelty_Flag','Input_Imputed','Input_Quality_Unknown','Output_Abnormal','Conditional_Low_Trust']:
                num=int(z[c].sum());reason_rows.append({'Method':method,'Level':level,'Outer_Fold':fold,'Reason':c,'N':len(z),'Flag_N':num,'Rate':num/len(z)})
            for c,mask in [('Interval_invalid',~z.Interval_Valid),('Interval_crosses_reference',z.Interval_Position.eq('Crosses'))]:
                num=int(mask.sum());reason_rows.append({'Method':method,'Level':level,'Outer_Fold':fold,'Reason':c,'N':len(z),'Flag_N':num,'Rate':num/len(z)})
    tables['tp_risk_reasons']=pd.DataFrame(reason_rows)
    tables['baseline_comparison'],tables['bootstrap_draws'],tables['bootstrap_detail'],tables['bootstrap_summary']=evaluate_interval_bootstrap(ctx,d,windows,audit)
    for (t,method,form,l),g in d.groupby(common):
        expected=sum(len(split_frames(ctx['data'][t],w)[2]) for w in windows);audit.check('完整区间样本 '+str((t,method,form,l)),len(g)==expected and not g.Sample_ID.duplicated().any())
        z=g[g.Interval_Valid];audit.check('区间评分独立复算 '+str((t,method,form,l)),close(z.Interval_Score,z.Upper_Raw-z.Lower_Raw+2/((100-l)/100)*(np.maximum(z.Lower_Raw-z.Observed,0)+np.maximum(z.Observed-z.Upper_Raw,0))))
    audit.check('TP风险接口记录数量',len(risk)==4*sum(len(split_frames(ctx['data']['eff.TP'],w)[2]) for w in windows))

# ---------- 图件 ----------
def draw_figures(out,tables,targets,windows):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from PIL import Image
    out.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False});records=[];colors=['#527DA9','#B87665'];d=tables['test_intervals'];main=d[d.Interval_Form=='Symmetric'];po=tables['pooled_metrics'];sub=tables['subgroups'];cal=tables['calibration_predictions']
    def panels():
        nr=(len(targets)+1)//2;nc=2 if len(targets)>1 else 1;f,axs=plt.subplots(nr,nc,figsize=(10 if nc==2 else 7,3.5*nr),squeeze=False)
        for a in axs.ravel()[len(targets):]:a.set_visible(False)
        return f,axs.ravel()[:len(targets)]
    def save(fig,name):
        fig.tight_layout();p=out/name;fig.savefig(p,dpi=DPI,facecolor='white',bbox_inches='tight');plt.close(fig)
        with Image.open(p) as im:
            require(im.format=='PNG' and all(abs(x-DPI)<.1 for x in im.info.get('dpi',(0,0))),'PNG格式/DPI不符');records.append({'file':'figures/'+name,'SHA256':sha256_file(p),'Pixel_Size':list(im.size),'DPI':list(im.info['dpi'])})
    fig,ax=plt.subplots(figsize=(9,3.2))
    for i,w in enumerate(windows):
        for a,b,c,label in [(1,w['Proper_End'],colors[0],'Proper training'),(w['Calibration_Start'],w['Calibration_End'],'#C2A77C','Calibration'),(w['Test_Start'],w['Test_End'],'#398477','Test')]:ax.barh(i,b-a+1,left=a-1,color=c,label=label if i==0 else None)
    ax.set_yticks(range(len(windows)),['Fold '+str(w['Fold']) for w in windows]);ax.invert_yaxis();ax.set_xlabel('Calendar day');ax.legend(loc='lower right');save(fig,'calibration_validation_design.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        for i,m in enumerate(METHODS):ax.hist(cal[(cal.Target==t)&(cal.Method==m)].Calibration_Residual,bins=30,histtype='step',color=colors[i],label=m)
        ax.axvline(0,color='gray');ax.set_title(SHORT[t]);ax.set_xlabel('Observed - predicted (mg/L)');ax.legend(fontsize=7)
    save(fig,'calibration_residual_distribution.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        z=main[(main.Target==t)&(main.Method==METHODS[0])];a=z[z.Level==90].sort_values(DAY);b=z[z.Level==95].sort_values(DAY)
        for f,g in b.groupby('Outer_Fold'):ax.fill_between(g[DAY].to_numpy(float),g.Lower_Raw.to_numpy(float),g.Upper_Raw.to_numpy(float),color=colors[0],alpha=.15)
        for f,g in a.groupby('Outer_Fold'):ax.fill_between(g[DAY].to_numpy(float),g.Lower_Raw.to_numpy(float),g.Upper_Raw.to_numpy(float),color=colors[0],alpha=.3);ax.plot(g[DAY],g.Predicted,color=colors[0],lw=.8)
        ax.scatter(a[DAY],a.Observed,s=4,color='black');ax.set_title(SHORT[t]);ax.set_xlabel('Calendar day');ax.set_ylabel('mg/L')
    save(fig,'prediction_interval_timeseries.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        for i,m in enumerate(METHODS):
            for level,ls in [(90,'-'),(95,'--')]:
                q=tables['fold_metrics'];q=q[(q.Target==t)&(q.Method==m)&(q.Level==level)&(q.Interval_Form=='Symmetric')];ax.plot(q.Outer_Fold,q.PICP,marker='o',ls=ls,color=colors[i],label=m+' '+str(level))
        ax.axhline(.9,color='gray',lw=.7);ax.axhline(.95,color='gray',lw=.7,ls='--');ax.set_ylim(0,1.05);ax.set_title(SHORT[t]);ax.legend(fontsize=6)
    save(fig,'interval_coverage_by_fold.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        for i,m in enumerate(METHODS):
            q=po[(po.Target==t)&(po.Method==m)&(po.Interval_Form=='Symmetric')];ax.scatter(q.MPIW,q.PICP,color=colors[i],label=m)
            for r in q.itertuples():ax.annotate(str(r.Level),(r.MPIW,r.PICP),fontsize=8)
        ax.set_title(SHORT[t]);ax.set_xlabel('MPIW (mg/L)');ax.set_ylabel('PICP');ax.legend(fontsize=7)
    save(fig,'coverage_width_comparison.png')
    for metric,name in [('Mean_Interval_Score','interval_score_comparison.png'),('Upper_Miss_Rate','interval_miss_direction.png')]:
        fig,axes=panels()
        for t,ax in zip(targets,axes):
            q=po[(po.Target==t)&(po.Interval_Form=='Symmetric')];labels=[];vals=[];lower=[]
            for m in METHODS:
                for l in LEVELS:
                    r=q[(q.Method==m)&(q.Level==l)].iloc[0];labels.append(('Selected' if m==METHODS[0] else 'roll3')+' '+str(l));vals.append(r[metric]);lower.append(r.Lower_Miss_Rate)
            x=np.arange(4);ax.bar(x,vals,color=[colors[0]]*2+[colors[1]]*2,label='Upper' if metric=='Upper_Miss_Rate' else metric)
            if metric=='Upper_Miss_Rate':ax.bar(x,lower,bottom=vals,color='#A8B7C3',label='Lower');ax.legend(fontsize=7)
            ax.set_xticks(x,labels,rotation=25);ax.set_title(SHORT[t])
        save(fig,name)
    for dim,name in [('Model_Support_P95','ad_interval_coverage.png'),('Observed_Quartile','concentration_interval_coverage.png')]:
        fig,axes=panels()
        for t,ax in zip(targets,axes):
            q=sub[(sub.Target==t)&(sub.Method==METHODS[0])&(sub.Interval_Form=='Symmetric')&(sub.Level==90)&(sub.Dimension==dim)];ax.bar(np.arange(len(q)),q.PICP,color=colors[0]);ax.set_xticks(np.arange(len(q)),q.Group_Value,rotation=25);ax.axhline(.9,color='gray',ls='--');ax.set_ylim(0,1.05);ax.set_title(SHORT[t]);ax.set_ylabel('90% PICP')
        save(fig,name)
    fig,ax=plt.subplots(figsize=(8,4));q=main[(main.Target=='eff.TP')&(main.Method==METHODS[0])&(main.Level==95)].nlargest(20,'Observed').reset_index(drop=True);x=np.arange(len(q));ax.vlines(x,q.Lower_Raw,q.Upper_Raw,color=colors[0]);ax.scatter(x,q.Predicted,color=colors[0],s=10,label='Point');ax.scatter(x,q.Observed,color=colors[1],s=15,label='Observed');ax.axhline(.5,color='gray',ls='--');ax.set_xticks(x,q.Sample_ID,rotation=60);ax.legend();ax.set_ylabel('TP (mg/L)');save(fig,'tp_extreme_event_intervals.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        q=po[(po.Target==t)&(po.Method==METHODS[0])];labels=[str(r.Level)+' '+r.Interval_Form[:4] for r in q.itertuples()];ax.bar(np.arange(len(q)),q.PICP,color=colors[0]);ax.set_xticks(np.arange(len(q)),labels,rotation=25);ax.set_ylim(0,1.05);ax.set_title(SHORT[t]);ax.set_ylabel('PICP')
    save(fig,'asymmetric_interval_comparison.png')
    fig,axes=panels()
    for t,ax in zip(targets,axes):
        q=tables['bootstrap_summary'];q=q[(q.Target==t)&(q.Interval_Form=='Symmetric')&(q.Level==90)&(q.Metric=='Delta_IS')].sort_values('Block_Length');ax.vlines(q.Block_Length,q.CI_Lower,q.CI_Upper,color=colors[0]);ax.scatter(q.Block_Length,q.Point_Estimate,color=colors[0]);ax.axhline(0,color='gray',ls='--');ax.set_xticks(BLOCKS);ax.set_title(SHORT[t]);ax.set_xlabel('Block days');ax.set_ylabel('Delta interval score')
    save(fig,'interval_bootstrap_sensitivity.png');return records

# ---------- 输出、检查点、主程序 ----------
SHEETS=[('01_运行设置','config'),('02_候选参数网格','grid'),('03_校准时间划分','calibration_windows'),('04_样本身份明细','phase_samples'),('05_内层时间窗口','search_windows'),('06_内层初筛分折','search_initial_fold'),('07_内层初筛汇总','search_initial_summary'),('08_随机复核入围','search_shortlist'),('09_随机种子评价','search_seed_review'),('10_随机集成评价','search_ensemble_review'),('11_结构最优配置','search_selected'),('12_预测器终选记录','search_roles'),('13_内层插补追踪','search_imputation_detail'),('14_内层标准化参数','search_scaler'),('15_校准期预测明细','calibration_predictions'),('16_残差分布统计','residual_stats'),('17_区间校准参数','calibration_parameters'),('18_外层点预测明细','point_predictions'),('19_外层预测区间','test_intervals'),('20_区间分折性能','fold_metrics'),('21_区间总体性能','pooled_metrics'),('22_区间基线对照','baseline_comparison'),('23_AD参照与阈值','ad_threshold'),('24_逐样本AD结果','ad_predictions'),('25_分组区间性能','subgroups'),('26_极端误差追踪','extremes'),('27_TP风险接口','tp_risk_interface'),('28_Bootstrap抽样','bootstrap_draws'),('29_模型固化清单','packages'),('30_方法与结果核查','checks'),('31_Bootstrap明细','bootstrap_detail'),('32_Bootstrap区间汇总','bootstrap_summary'),('33_内层样本身份','search_samples'),('34_内层历史基线','search_baseline_inner'),('35_内层插补统计','search_imputation'),('36_训练警告','search_warnings'),('37_最终成员拟合','final_fit'),('38_成员预测明细','member_predictions'),('39_最终插补统计','final_imputation'),('40_最终插补明细','final_imputation_detail'),('41_最终标准化参数','final_scaler'),('42_AD留一距离','ad_loo'),('43_运行工况参照','op_reference'),('44_浓度诊断分位数','concentration_thresholds'),('45_点预测性能','point_metrics'),('46_拟合计数','fit_counts'),('47_TP风险分折与总体','tp_risk_summary'),('48_TP限制原因统计','tp_risk_reasons')]

def load_interval_package(target,outer_fold,output_dir=OUTPUT_DIR,manifest=None):
    directory=Path(output_dir);m=manifest or read_json(directory/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Interface_Version']==INTERFACE_VERSION,'非正式07模型包')
    records=[r for r in m['Model_Packages'] if r['Target']==target and int(r['Outer_Fold'])==int(outer_fold)];require(len(records)==1,'07模型包身份不唯一');r=records[0];p=directory/r['File'];require(sha256_file(p)==r['SHA256'],'07模型文件指纹不符');obj=joblib.load(p);require(obj['Target']==target and obj['Window']['Fold']==outer_fold and obj['Fingerprints']==m['Fingerprints'] and obj['Interface_Version']==INTERFACE_VERSION and obj['Stream_ID']==STREAM_ID,'07模型包身份不符');require(all(obj[k]==r[k] for k in ['Stream_ID','Training_Sample_Hash','Calibration_Sample_Hash']),'07模型包训练/校准身份不符');return obj

def run(args):
    begin=time.perf_counter();versions=check_dependencies();audit=Audit();self_tests(audit);root=Path(args.root).resolve();out=root/'outputs'/('07_prediction_uncertainty_smoke_test' if args.smoke_test else '07_prediction_uncertainty');out.mkdir(parents=True,exist_ok=True)
    LOG.info('[1/5] 核查01—06正式文件及代码指纹');ctx=load_project_context(root,audit);n,ad=ctx['n'],ctx['ad'];n.LOG.handlers.clear();n.LOG.propagate=True
    windows=make_calibration_windows(ctx['days'],ctx['outer_windows']);targets=TARGETS[:1] if args.smoke_test else TARGETS;windows=windows[:1] if args.smoke_test else windows;grid=n.build_parameter_grid(smoke=args.smoke_test)
    config={'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'SMOKE_TEST' if args.smoke_test else 'FORMAL','Targets':targets,'Calendar_Days':ctx['days'],'Calibration_Windows':windows,'Parameter_Grid':grid,'Random_Seeds':n.SEEDS,'Shortlist_N':n.SHORTLIST_N,'Baseline_Tolerance':n.BASELINE_TOLERANCE,'RMSE_Tie_Tolerance':n.TOL,'Preprocessing_Strategy':'linear_median','Methods':METHODS,'Levels':LEVELS,'Forms':FORMS,'Minimum_Calibration_N':MIN_CAL,'Calibration_Residual':'Observed-Predicted','Main_Interval':'absolute residual exact order statistic','Asymmetric_Quantile':'linear empirical','Evaluation_Bounds':'Raw; nonnegative auxiliary','AD_Reference':'Proper training only','AD_Main_Threshold':'P95','Block_Lengths':BLOCKS,'Main_Block_Length':14,'Bootstrap_Repeats_Per_Length':REPEATS,'Bootstrap_Seed':SEED,'Bootstrap_Resample':'within outer fold calendar, paired, no refitting','History_Assumption':'Date-only; lab reporting time unverified','Stream_ID':STREAM_ID,'TP_Reference_mg_L':TP_REFERENCE,'TP_Risk_Forms':['Symmetric'],'TP_Risk_Policy':'Raw valid interval; retrospective AD and input quality restrictions; deployment evidence separate','Time_Availability_Status':TIME_STATUS,'Deployment_Status':DEPLOYMENT_STATUS,'Risk_Classes':list(RISK_CLASSES),'Risk_Zero_Denominator':'NA','Test_Used_For_Selection':False,'Calibration_Used_For_Model_Fit':False,'Figure_DPI':DPI,'Figures_Enabled':not args.no_figures}
    signature={**ctx['hashes'],'Prediction_Uncertainty_Script_SHA256':sha256_file(Path(__file__)),'Config_Fingerprint':fingerprint(config),'Dependency_Versions':versions}
    rows=defaultdict(list);counts=[0,0,0];resumed=0
    with tempfile.TemporaryDirectory(prefix='.run07_',dir=out) as temp:
        stage=Path(temp);(stage/'models').mkdir();LOG.info('[2/5] proper training独立搜索、校准、测试（%d目标×%d折）',len(targets),len(windows))
        with threadpool_limits(limits=1),parallel_backend('loky',inner_max_num_threads=1):
            with Parallel(n_jobs=args.jobs,batch_size='auto',pre_dispatch='2*n_jobs') as parallel:
                for t in targets:
                    for w in windows:
                        name=SHORT[t]+'_interval_fold%02d'%w['Fold'];model=stage/'models'/(name+'.joblib');cp=out/'checkpoints'/fingerprint(signature)/name
                        cached=ad.restore_checkpoint(cp,signature,model) if args.resume else None
                        if cached is not None:
                            unit=cached['rows'];record=cached['record'];c=cached['counts'];audit.rows.extend(cached['checks']);resumed+=1;LOG.info('恢复 %s',name)
                        else:
                            LOG.info('%s proper结束%d；校准%d—%d；测试%d—%d',name,w['Proper_End'],w['Calibration_Start'],w['Calibration_End'],w['Test_Start'],w['Test_End']);start=len(audit.rows);unit,record,c=run_unit(ctx,t,w,grid,parallel,signature,model,audit)
                            if args.resume:ad.save_checkpoint(cp,signature,unit,record,model,audit.rows[start:],c)
                        for k,v in unit.items():rows[k].extend(v)
                        counts=[a+b for a,b in zip(counts,c)]
        tables={k:pd.concat(v,ignore_index=True,sort=False) for k,v in rows.items() if v};del rows
        LOG.info('[3/5] 区间总体性能、分组及配对时间块重采样');build_summaries(ctx,tables,windows,audit)
        planned_initial=len(targets)*len(windows)*5*sum(len(g) for g in grid.values())*3
        planned_extra=len(targets)*len(windows)*5*sum(min(len(grid[a]),n.SHORTLIST_N) for a in n.STOCHASTIC)*3*(len(n.SEEDS)-1)
        audit.check('完整初筛拟合数量',counts[0]==planned_initial);audit.check('随机复核实际次数',counts[1]<=planned_extra and counts[1]==sum(tables['fit_counts'].Extra_Seed_Fits))
        audit.check('结构及模型包数量',len(tables['search_selected'])==len(targets)*len(windows)*30 and len(tables['packages'])==len(targets)*len(windows));audit.check('校准参数数量',len(tables['calibration_parameters'])==len(targets)*len(windows)*8)
        if not args.smoke_test:
            audit.check('正式每目标340条',tables['point_predictions'].groupby(['Target','Method']).size().eq(340).all());audit.check('正式校准期样本数',tables['calibration_windows'].Calibration_N.tolist()==[70,84,98,110,124]*4)
            audit.check('正式完整网格',counts[0]==84600 and len(tables['search_selected'])==600)
        records=tables['packages'].to_dict('records');audit.check('输出模型包指纹',all(sha256_file(stage/r['File'])==r['SHA256'] for r in records));audit.check('输入运行期间未变',all(sha256_file(p)==ctx['hashes'][k] for k,p in ctx['paths'].items()))
        tables['grid']=pd.DataFrame([{'Algorithm':a,'Candidate_ID':r['Candidate_ID'],'Params_JSON':jsonstr(r['Params'])} for a,v in grid.items() for r in v]);tables['config']=pd.DataFrame([{'Key':k,'Value':jsonstr(v) if isinstance(v,(list,dict)) else v} for k,v in config.items() if k!='Parameter_Grid']+[{'Key':k,'Value':str(v)} for k,v in signature.items()]);tables['checks']=pd.DataFrame(audit.rows)
        LOG.info('[4/5] PNG图件');figures=draw_figures(stage/'figures',tables,targets,windows) if not args.no_figures else []
        LOG.info('[5/5] 写出Excel并读回');sheets=[]
        for name,key in SHEETS:
            d=tables.get(key,pd.DataFrame(columns=['No_Records']));require(not d.columns.duplicated().any(),'重复列 '+name);sheets.append((name,d))
        remaining=set(tables)-{k for _,k in SHEETS};require(not remaining,'未导出的结果表：'+str(remaining))
        book=stage/WORKBOOK;n._write_workbook(book,sheets);ctx['freeze'].verify_excel(book,sheets)
        # 重点表逐值读回；大表沿用05表头/维度/首尾/记录数检查。
        for name,key in [('19_外层预测区间','test_intervals'),('15_校准期预测明细','calibration_predictions'),('27_TP风险接口','tp_risk_interface')]:
            r=pd.read_excel(book,sheet_name=name,engine='openpyxl');d=tables[key];require(len(r)==len(d),'重点表读回数量错误')
            for c in ['Sample_ID','Calendar_Day','Outer_Fold','Observed','Predicted','Lower_Raw','Upper_Raw','Interval_Score','Level','Covered']:
                if c in d:require(close(r[c],d[c]),'重点数值读回错误 '+name+'/'+c)
            for c in ['Target','Method','Model_ID','Interval_Form','Raw_Risk_Class','Conditional_Risk_Class','Conditional_Low_Trust_Reason','Risk_Uncertainty_Reason','Time_Availability_Status','Deployment_Status']+list(IDENTITY_FIELDS):
                if c in d:require(r[c].astype(str).tolist()==d[c].astype(str).tolist(),'重点身份读回错误 '+name+'/'+c)
            for c in ['Conditional_Low_Trust','Operation_AD_Flag','Model_AD_Flag','Constant_Level_Novelty_Flag','Input_Imputed','Input_Quality_Unknown','Interval_Valid','Output_Abnormal']:
                if c in d:require(r[c].tolist()==d[c].tolist(),'重点标记读回错误 '+name+'/'+c)
        rs=pd.read_excel(book,sheet_name='47_TP风险分折与总体',engine='openpyxl');rt=tables['tp_risk_summary'];require(len(rs)==len(rt),'风险汇总读回数量错误')
        for c in rt.columns:
            if pd.api.types.is_numeric_dtype(rt[c]):require(close(rs[c],rt[c]),'风险汇总读回错误 '+c)
            else:require(rs[c].astype(str).tolist()==rt[c].astype(str).tolist(),'风险汇总身份读回错误 '+c)
        manifest={'Run_Status':'SMOKE_TEST' if args.smoke_test else 'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat(),'Config':config,'Config_Fingerprint':fingerprint(config),'Fingerprints':signature,'Input_Paths':{k:str(v) for k,v in ctx['paths'].items()},'Workbook_SHA256':sha256_file(book),'Output_Workbook':str(out/WORKBOOK),'Initial_Fit_Count':counts[0],'Extra_Seed_Fit_Count':counts[1],'Final_Estimator_Fit_Count':counts[2],'Actual_Fit_Count':sum(counts),'Planned_Inner_Fits':planned_initial+planned_extra,'Structure_Selection_Count':len(tables['search_selected']),'Outer_Sample_Counts':{t:int(len(tables['point_predictions'][(tables['point_predictions'].Target==t)&(tables['point_predictions'].Method==METHODS[0])])) for t in targets},'TP_Risk_Interface_Count':len(tables['tp_risk_interface']),'TP_Risk_Summary_Count':len(tables['tp_risk_summary']),'Calibration_Parameter_Count':len(tables['calibration_parameters']),'Test_Interval_Count':len(tables['test_intervals']),'Bootstrap_Replicate_Count':len(BLOCKS)*REPEATS,'Bootstrap_Detail_Count':len(tables['bootstrap_detail']),'Model_Packages':records,'Worksheet_Rows':{name:len(d) for name,d in sheets},'Check_Count':len(audit.rows),'Readback_Verified':True,'Readback_Scope':'all sheets dimensions; small sheets all cells; large sheets endpoints/counts; interval/calibration/risk selected columns all rows','Dependency_Versions':versions,'Figures':figures,'Elapsed_Seconds':time.perf_counter()-begin,'Resume_Enabled':args.resume,'Resumed_Units':resumed,'Parallel_Jobs':args.jobs}
        (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        for rel in [WORKBOOK]+[r['File'] for r in records]+[r['file'] for r in figures]+[MANIFEST]:
            p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,p)
    LOG.info('完成 %s；拟合%d次；核查%d项；%s',manifest['Run_Status'],sum(counts),len(audit.rows),out);return manifest

def main():
    import multiprocessing
    multiprocessing.freeze_support();p=argparse.ArgumentParser(description='07 预测不确定性与预测区间');p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1));p.add_argument('--resume',action='store_true');p.add_argument('--no-figures',action='store_true');p.add_argument('--smoke-test',action='store_true');args=p.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout,force=True)
    try:require(args.jobs>=1,'--jobs必须为正整数');run(args)
    except Exception:LOG.exception('07运行失败，不发布新的SUCCESS清单');sys.exit(1)

if __name__=='__main__':main()
