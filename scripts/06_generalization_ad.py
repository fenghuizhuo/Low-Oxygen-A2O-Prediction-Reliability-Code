# -*- coding: utf-8 -*-
"""06: 跨工况泛化、适用域与阶段起点验证。Python >=3.8。
正式：python 06_generalization_ad.py
可选：--root PATH --jobs 4 --resume --no-figures
--smoke-test：独立测试目录，仅TP/首个阶段/各算法首配置；不能用于论文。
03外层预测、阶段起点补充验证、低DO敏感性严格分流；不使用05全量模型回测。
AD阈值仅由对应训练集估计，输入支持不等于准确率或置信概率。
仅加载可信本项目joblib；缺少原始外层模型包时停止，不重训代替。
导入本脚本不运行主程序。fit_operation_ad/evaluate_operation_ad、
fit_feature_ad/evaluate_feature_ad 可供09/11调用。
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

VERSION='A2O_06_generalization_ad_v1.0.0'
INTERFACE_VERSION='A2O_generalization_ad_interface_v1'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'06_generalization_ad'
WORKBOOK='A2O_跨工况泛化与适用域分析结果.xlsx'
MANIFEST='generalization_ad_manifest.json'
TARGETS=['eff.TP','eff.TN','eff.NH4+-N','eff.COD']
SHORT=dict(zip(TARGETS,['TP','TN','NH4','COD']))
ID,DATE,DAY='样本序号','Date','Calendar_Day'
OP=['Aerobic_DO','HRT','Anaerobic_Feed_Fraction','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
RAW=['Aerobic_DO','Anaerobic_Feed_Fraction','Inf.TP','Inf.COD','Inf.NH4+-N','Inf.TN','HRT','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
ROLES=['Best_ML','Best_Raw_ML','Best_H_only_ML','Best_Historical_Baseline','Selected_Predictor','lag1','roll3']
AD_ROLES=['Best_ML','Best_Raw_ML','Selected_Predictor']
DPI=600
RANGE_TOL=1e-10
LOG=logging.getLogger('A2O.generalization_ad')

def require(ok,msg):
    if not bool(ok):raise ValueError(msg)

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def jsonstr(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(x):return hashlib.sha256(jsonstr(x).encode('utf-8')).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def utcnow():return datetime.now(timezone.utc).isoformat()

def check_dependencies():
    packages={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','statsmodels':'statsmodels','Pillow':'PIL'}
    versions={'Python':platform.python_version()};bad=[]
    for p,m in packages.items():
        try:importlib.import_module(m);versions[p]=version(p)
        except Exception as e:bad.append((p,str(e)))
    require(not bad,'依赖缺失或导入失败：\n'+'\n'.join(p+': '+e for p,e in bad)+'\n当前解释器: '+sys.executable+'\n安装: "'+sys.executable+'" -m pip install '+' '.join(p for p,_ in bad))
    return versions

if __name__=='__main__' and not any(x in sys.argv[1:] for x in ('-h','--help')):
    try:check_dependencies()
    except Exception as e:print('ERROR | '+str(e),file=sys.stderr);sys.exit(1)

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel,parallel_backend
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from openpyxl import load_workbook

class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append({'Check':name,'Status':'PASS' if bool(ok) else 'FAIL','Detail':str(detail)})
        require(ok,name+': '+str(detail))

class ScopedAudit:
    def __init__(self,audit,scope):self.audit=audit;self.scope=scope
    def check(self,name,ok,detail=''):self.audit.check(self.scope+' | '+name,ok,detail)

def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=tol,atol=tol,equal_nan=True))

def canonical_identity(frame):
    r=pd.DataFrame(index=range(len(frame)))
    for c in [ID,DAY]:
        a=pd.to_numeric(frame[c],errors='raise').to_numpy(dtype=float)
        require(np.isfinite(a).all() and (a>0).all() and (a<2**53).all() and (a==np.floor(a)).all(),'非法整数身份 '+c)
        r[c]=a.astype(np.int64)
    d=pd.to_datetime(frame[DATE],errors='raise');require(d.notna().all() and d.eq(d.dt.normalize()).all(),'非法日期')
    r[DATE]=d.to_numpy(dtype='datetime64[ns]')
    require(not r[ID].duplicated().any() and not r[DAY].duplicated().any() and not r[DATE].duplicated().any(),'重复身份')
    return r

def op_key(x):return tuple(float(v) for v in np.round(np.asarray(x,dtype=float),8))

def load_project_context(root,audit=None):
    """复用05的01—04血缘核查；05只用于追溯，不载入全量模型。"""
    root=Path(root).resolve();audit=audit or Audit();sys.path.insert(0,str(root/'scripts'))
    freeze=importlib.import_module('05_model_freeze')
    require(Path(freeze.__file__).resolve()==(root/'scripts'/'05_model_freeze.py').resolve(),'05模块路径错误')
    ctx=freeze.load_project_context(root,audit);ctx['freeze']=freeze
    o=root/'outputs';fd=o/'05_model_freeze';p05={'Model_Freeze_Script_SHA256':root/'scripts'/'05_model_freeze.py','Model_Freeze_Workbook_SHA256':fd/freeze.WORKBOOK,'Model_Freeze_Manifest_SHA256':fd/freeze.MANIFEST}
    hashes={k:sha256_file(v) for k,v in p05.items()};m=read_json(p05['Model_Freeze_Manifest_SHA256'])
    audit.check('05正式完成',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Config']['Mode']=='FORMAL' and m['Structure_Selection_Count']==120)
    audit.check('05配置及Excel指纹',fingerprint(m['Config'])==m['Config_Fingerprint'] and hashes['Model_Freeze_Workbook_SHA256']==m['Workbook_SHA256'])
    for k,v in ctx['hashes'].items():audit.check('05血缘 '+k,m['Fingerprints'].get(k)==v)
    audit.check('05脚本指纹',m['Fingerprints']['Model_Freeze_Script_SHA256']==hashes['Model_Freeze_Script_SHA256'])
    ctx['paths'].update(p05);ctx['hashes'].update(hashes);ctx['fm']=m;ctx['root']=root;ctx['nested_dir']=o/'03_nested_validation'
    base=pd.read_excel(ctx['paths']['Audit_Workbook_SHA256'],sheet_name='04_物理清洗数据',engine='openpyxl');base=base.sort_values(DATE).reset_index(drop=True);base[DAY]=np.arange(1,len(base)+1,dtype=np.int64)
    canonical_identity(base);audit.check('完整日历696天',len(base)==ctx['days'] and pd.to_datetime(base[DATE]).diff().dropna().eq(pd.Timedelta(days=1)).all())
    for t,d in ctx['data'].items():
        b=base.set_index(ID).loc[d[ID]].reset_index();audit.check(t+' 日历与01一致',canonical_identity(b).equals(canonical_identity(d)) and close(b[OP+[t]],d[OP+[t]]))
    ctx['base']=base;ctx['outer_windows']=ctx['pm']['Outer_Windows']
    sheets=['16_外层预测明细','18_外层基线预测','19_外层角色映射','27_外层角色预测']
    ctx['preds']=pd.read_excel(ctx['paths']['Nested_Workbook_SHA256'],sheet_name=sheets,engine='openpyxl')
    for k in sheets:ctx['preds'][k]=ctx['preds'][k].copy()
    return ctx

def verify_outer_files(ctx,audit,versions):
    """先核对全部20个包；绝不以重训模型替代缺失的正式包。"""
    m=ctx['nm'];rows=m['Model_Packages'];expected={(t,i) for t in TARGETS for i in range(1,6)}
    audit.check('03模型包数量/身份',len(rows)==20 and {(r['Target'],int(r['Outer_Fold'])) for r in rows}==expected)
    for k in ['scikit-learn','xgboost']:
        audit.check('03模型依赖版本 '+k,versions[k]==m['Dependency_Versions'][k],f"当前{versions[k]}，03使用{m['Dependency_Versions'][k]}；请使用原环境")
    missing=[r['File'] for r in rows if not (ctx['nested_dir']/r['File']).is_file()]
    require(not missing,'缺少03原始模型包（请保留03/models目录，无需重训）：\n'+'\n'.join(missing))
    for r in rows:
        p=ctx['nested_dir']/r['File'];audit.check('03模型文件 '+r['File'],sha256_file(p)==r['SHA256'])
        key='Outer_Model_'+SHORT[r['Target']]+'_'+str(r['Outer_Fold'])
        ctx['paths'][key]=p;ctx['hashes'][key]=r['SHA256']

# ---------------------- 适用域公共接口 ----------------------
def _finite_matrix(x,cols=None):
    a=x[cols].to_numpy(dtype=float) if isinstance(x,pd.DataFrame) and cols is not None else np.asarray(x,dtype=float)
    require(a.ndim==2 and a.shape[1]>0 and np.isfinite(a).all(),'AD输入需为有限二维矩阵')
    return a

def _unique(a):
    # 保留第一次出现的原始训练位置（最近邻身份可追溯）；去除完全重复向量。
    _,first,counts=np.unique(a,axis=0,return_index=True,return_counts=True)
    order=np.argsort(first);first=first[order];return a[first],first,counts[order]

def _loo(z,k):
    if len(z)<=k:return np.full(len(z),np.nan)
    if z.shape[1]==0:return np.zeros(len(z))
    a=cdist(z,z,'euclidean');np.fill_diagonal(a,np.inf)
    return np.sort(a,axis=1)[:,:k].mean(axis=1)

def _thresholds(loo,qs,minimum,unique_n):
    out={name:float(np.quantile(loo,q)) if len(loo) and np.isfinite(loo).all() else np.nan for name,q in qs.items()}
    ok=unique_n>=minimum and np.isfinite(out['P95']) and out['P95']>0
    return out,bool(ok)

def _distances(z,ref,k):
    if not len(ref):return np.full(len(z),np.nan),np.full(len(z),-1,dtype=int),np.full((len(z),k),-1,dtype=int)
    a=cdist(z,ref,'euclidean') if z.shape[1] else np.zeros((len(z),len(ref)))
    order=np.argsort(a,axis=1,kind='mergesort');nearest=order[:,0]
    if len(ref)<k:return np.full(len(z),np.nan),nearest,order
    near=order[:,:k];return np.take_along_axis(a,near,axis=1).mean(axis=1),nearest,near

def _ratio(d,q):
    return d/q if np.isfinite(q) and q>0 else np.full(len(d),np.nan)

def fit_operation_ad(train,columns=OP):
    """五项运行参数按8位小数唯一化；唯一工况标准化；留一1NN。
    仅接受训练参照；不读取测试数据。返回普通字典，可持久化。
    """
    cols=list(columns);a=np.round(_finite_matrix(train,cols),8);require(len(a)>0,'运行AD无训练参照')
    u,first,count=_unique(a);constant=np.ptp(u,axis=0)==0;mu=u.mean(0);sd=u.std(0);z=(u[:,~constant]-mu[~constant])/sd[~constant]
    loo=_loo(z,1);thresholds,ok=_thresholds(loo,{'P90':.90,'P95':.95,'Max':1.},5,len(u))
    ids=train[ID].to_numpy()[first] if isinstance(train,pd.DataFrame) and ID in train else first
    return {'kind':'operation','columns':cols,'unique':u,'first':first,'counts':count,'constant':constant,'mean':mu,'scale':sd,'Z':z,'loo':loo,'thresholds':thresholds,'evaluable':ok,'reference_ids':ids,'min':u.min(0),'max':u.max(0)}

def evaluate_operation_ad(test,state):
    a=np.round(_finite_matrix(test,state['columns']),8);c=state['constant'];z=(a[:,~c]-state['mean'][~c])/state['scale'][~c]
    d,nearest,_=_distances(z,state['Z'],1);lookup={op_key(v):i for i,v in enumerate(state['unique'])};exact_idx=np.array([lookup.get(op_key(v),-1) for v in a]);exact=exact_idx>=0
    novel=(a[:,c]!=state['unique'][0,c]).any(1);labels={}
    for name,thr in state['thresholds'].items():
        valid=state['evaluable'] and np.isfinite(thr) and thr>0
        labels[name]=np.where(exact,'Exact',np.where(novel|(d>thr),'Low','Neighbor')) if valid else np.full(len(a),'Not-evaluable',dtype=object)
    return pd.DataFrame({'Distance':d,'Distance_Ratio':_ratio(d,state['thresholds']['P95']),'Exact_Match':exact,'Exact_Count':[int(state['counts'][i]) if i>=0 else 0 for i in exact_idx],'Constant_Level_Novelty':novel,'Nearest_Reference_Index':nearest,'Nearest_Train_Sample_ID':state['reference_ids'][nearest],**{'Support_'+k:v for k,v in labels.items()}})

def fit_feature_ad(train_scaled,columns=None,sample_ids=None,train_unscaled=None):
    """模型已预处理且按训练Scaler转换的矩阵；严格留一5NN；去重。
    可选未标准化矩阵用于训练范围核查；不能以测试数据估计尺度。
    """
    cols=list(columns if columns is not None else (train_scaled.columns if isinstance(train_scaled,pd.DataFrame) else ['x'+str(i) for i in range(np.asarray(train_scaled).shape[1])]))
    a=_finite_matrix(train_scaled,cols);require(len(a)>0,'模型AD无训练参照');u,first,count=_unique(a)
    raw=a if train_unscaled is None else _finite_matrix(train_unscaled,cols);require(raw.shape==a.shape,'原尺度/标准化矩阵不匹配')
    ids=np.arange(len(a)) if sample_ids is None else np.asarray(sample_ids);require(len(ids)==len(a),'AD参照身份长度错误')
    loo=_loo(u,5);thresholds,ok=_thresholds(loo,{'P90':.90,'P95':.95,'P99':.99},6,len(u))
    return {'kind':'feature','columns':cols,'Z':u,'first':first,'counts':count,'reference_ids':ids[first],'loo':loo,'thresholds':thresholds,'evaluable':ok,'min':raw.min(0),'max':raw.max(0),'constant':np.ptp(raw,axis=0)==0,'uses_unscaled':train_unscaled is not None}

def check_variable_ranges(test,state):
    a=_finite_matrix(test,state['columns']);lo=state['min'];hi=state['max'];tol=RANGE_TOL*np.maximum(1.,np.maximum(abs(lo),abs(hi)))
    lower=np.maximum(lo-a,0);upper=np.maximum(a-hi,0);lower[lower<=tol]=0;upper[upper<=tol]=0;flag=(lower>0)|(upper>0)
    return lower,upper,flag

def evaluate_feature_ad(test_scaled,state,test_unscaled=None):
    a=_finite_matrix(test_scaled,state['columns']);require((test_unscaled is not None)==state['uses_unscaled'],'AD范围检查尺度不一致')
    raw=a if test_unscaled is None else _finite_matrix(test_unscaled,state['columns']);require(a.shape==raw.shape,'AD测试矩阵维度不一致')
    d,nearest,neighbors=_distances(a,state['Z'],5);lo,hi,flag=check_variable_ranges(raw,state)
    novel=flag[:,state['constant']].any(1);labels={}
    for name,thr in state['thresholds'].items():
        valid=state['evaluable'] and np.isfinite(thr) and thr>0
        # 完整空间分类按5NN阈值；常数新水平另列，不偷改预设距离规则。
        labels[name]=np.where(d<=thr,'In-AD','Out-of-AD') if valid else np.full(len(a),'Not-evaluable',dtype=object)
    return pd.DataFrame({'Distance':d,'Distance_Ratio':_ratio(d,state['thresholds']['P95']),'Constant_Level_Novelty':novel,'Out_of_Range_Count':flag.sum(1),'Out_of_Range_Variables':[' | '.join(np.asarray(state['columns'])[v]) for v in flag],'Nearest_Train_Sample_ID':state['reference_ids'][nearest],'Neighbor_Train_Sample_IDs':[jsonstr([int(x) for x in state['reference_ids'][v]]) for v in neighbors],**{'Support_'+k:v for k,v in labels.items()}})

def self_tests(audit):
    # 常数维度、新水平、精确匹配、重复工况及退化参照。
    x=pd.DataFrame([[i,8,.7,.2,.3] for i in range(1,7)],columns=OP);x=pd.concat([x,x.iloc[[0]]],ignore_index=True);x[ID]=np.arange(1,len(x)+1,dtype=np.int32)
    s=fit_operation_ad(x);e=evaluate_operation_ad(x.iloc[[0]],s);audit.check('自检 运行重复向量/精确匹配',len(s['unique'])==6 and int(e.Exact_Count.iloc[0])==2 and e.Support_P95.iloc[0]=='Exact' and np.all(s['loo']>0))
    q=x.iloc[[0]].copy();q.HRT=9;e=evaluate_operation_ad(q,s);audit.check('自检 常数新水平',e.Constant_Level_Novelty.iloc[0] and e.Support_P95.iloc[0]=='Low')
    s=fit_operation_ad(x.iloc[:2]);audit.check('自检 唯一工况不足',evaluate_operation_ad(q,s).Support_P95.iloc[0]=='Not-evaluable')
    a=np.arange(12,dtype=float).reshape(6,2);s=fit_feature_ad(np.vstack([a,a[0]]));e=evaluate_feature_ad(a[:1],s);audit.check('自检 5NN去重及留一',len(s['Z'])==6 and close(s['loo'][0],np.linalg.norm(a[1:]-a[0],axis=1).mean()) and e.Support_P95.iloc[0]=='In-AD')
    s=fit_feature_ad(a[:5]);audit.check('自检 5NN唯一向量不足',evaluate_feature_ad(a[:1],s).Support_P95.iloc[0]=='Not-evaluable')
    s=fit_operation_ad(pd.concat([x.iloc[[0]]]*5));audit.check('自检 退化全常数参照',not s['evaluable'] and evaluate_operation_ad(q,s).Support_P95.iloc[0]=='Not-evaluable')
    a=pd.DataFrame({ID:[1,2],DAY:np.array([1,2],dtype=np.int32),DATE:pd.date_range('2024-01-01',periods=2)});b=a.copy();b[DAY]=b[DAY].astype(np.int64);audit.check('自检 Windows整数兼容',canonical_identity(a).equals(canonical_identity(b)))
    b[DAY]=[1.,2.5]
    try:canonical_identity(b);ok=False
    except ValueError:ok=True
    audit.check('自检 拒绝非整数身份',ok)

# ---------------------- 外层样本及AD分析 ----------------------
def add_rows(rows,key,frame,**meta):
    d=frame.copy() if isinstance(frame,pd.DataFrame) else pd.DataFrame(frame)
    for k,v in meta.items():d[k]=v
    if len(d):rows[key].append(d)

def threshold_record(s,**meta):
    return {**meta,'Feature_N':len(s['columns']),'Columns_JSON':jsonstr(s['columns']),'Unique_N':len(s['first']),'Evaluable':s['evaluable'],'Constant_Columns':' | '.join(np.asarray(s['columns'])[s['constant']]),**s['thresholds']}

def loo_frame(s):return pd.DataFrame({'Reference_Sample_ID':s['reference_ids'],'Duplicate_Count':s['counts'],'LOO_Distance':s['loo']})

def get_role_predictions(ctx,t,w,test,audit):
    """从03实际预测表提取，严格身份、目标、历史基线核查。"""
    f=w['Fold'];p=ctx['preds'];q=p['27_外层角色预测'];b=p['18_外层基线预测'];q=q[(q.Target==t)&(q.Outer_Fold==f)&q.Model_Role.isin(ROLES)].copy();b=b[(b.Target==t)&(b.Outer_Fold==f)].copy();b['Model_Role']=b.Algorithm
    q=pd.concat([q,b],ignore_index=True);out={}
    for role in ROLES:
        r=q[q.Model_Role==role].sort_values(DAY).reset_index(drop=True);ident=r.rename(columns={'Sample_ID':ID})
        audit.check(f'{t} fold{f} {role} 预测身份',canonical_identity(ident).equals(canonical_identity(test)) and close(r.Observed,test[t]) and r.Model_ID.nunique()==1 and r.Fit_Status.eq('SUCCESS').all() and np.isfinite(r.Predicted).all())
        audit.check(f'{t} fold{f} {role} 历史基线',close(r.Lag1_Predicted,test[t+'_lag1']) and close(r.Roll3_Predicted,test[t+'_roll3']) and close(r.Predicted-r.Observed,r.Residual))
        if role in ['lag1','roll3']:audit.check(f'{t} fold{f} {role} 规则',close(r.Predicted,test[t+'_'+role]))
        out[role]=r
    return out

def operation_analysis(ctx,t,w,train,test,rows,audit):
    f=w['Fold'];s=fit_operation_ad(train);ev=evaluate_operation_ad(test,s)
    meta={'Target':t,'Outer_Fold':f};keys=[op_key(x) for x in train[OP].to_numpy()];tr_groups=defaultdict(list)
    for i,k in enumerate(keys):tr_groups[k].append(i)
    refs=[]
    for j,v in enumerate(s['unique']):
        sub=train.iloc[tr_groups[op_key(v)]];refs.append({**meta,'Reference_Index':j,**dict(zip(OP,v)),'Operation_Combination_ID':sub.Operation_Combination_ID.iloc[0],'Train_Count':len(sub),'First_Date':sub[DATE].min(),'Last_Date':sub[DATE].max(),'Reference_Sample_ID':int(sub[ID].iloc[0]),'LOO_Distance':s['loo'][j]})
    add_rows(rows,'op_reference',refs);add_rows(rows,'op_threshold',[{**threshold_record(s,**meta),'Mean_JSON':jsonstr(s['mean'].tolist()),'Scale_JSON':jsonstr(s['scale'].tolist())}])
    add_rows(rows,'op_loo',loo_frame(s),**meta)
    prior=ctx['base'];prior=prior[(prior[DAY]<=w['Train_End'])&prior.Operation_Valid.eq(1)];hist=defaultdict(list)
    for i,v in enumerate(prior[OP].to_numpy()):hist[op_key(v)].append(i)
    keys_test=[op_key(x) for x in test[OP].to_numpy()];ev['Exact_First_Date']=[train.iloc[tr_groups[k]][DATE].min() if k in tr_groups else pd.NaT for k in keys_test]
    ev['Exact_Last_Date']=[train.iloc[tr_groups[k]][DATE].max() if k in tr_groups else pd.NaT for k in keys_test]
    ev['Calendar_History_Count']=[len(hist.get(k,[])) for k in keys_test];ev['Calendar_History_First_Date']=[prior.iloc[hist[k]][DATE].min() if k in hist else pd.NaT for k in keys_test]
    ev['Nearest_Train_Operation_ID']=[train.iloc[s['first'][i]].Operation_Combination_ID for i in ev.Nearest_Reference_Index]
    ev['Nearest_Operation_Reference_ID']=ev.Nearest_Train_Sample_ID
    lo,hi,flag=check_variable_ranges(test[OP].round(8),s);ev['Out_of_Range_Count']=flag.sum(1);ev['Out_of_Range_Variables']=[' | '.join(np.array(OP)[x]) for x in flag]
    audit.check(f'{t} fold{f} 运行精确支持',np.array_equal(ev.Exact_Match.to_numpy(),test.Operation_Combination_ID.isin(train.Operation_Combination_ID).to_numpy()))
    for j,c in enumerate(OP):
        add_rows(rows,'ranges',[{**meta,'Space':'Operation','Model_ID':'Operation','Variable':c,'Train_Min':s['min'][j],'Train_Max':s['max'][j],'Observed_Train_Min':train[c].min(),'Observed_Train_Max':train[c].max(),'Constant':bool(s['constant'][j])}])
    for i,j in zip(*np.where(flag)):
        add_rows(rows,'exceed',[{**meta,'Space':'Operation','Model_ID':'Operation','Sample_ID':int(test[ID].iloc[i]),'Date':test[DATE].iloc[i],'Variable':OP[j],'Value':float(test[OP[j]].iloc[i]),'Lower_Exceedance':lo[i,j],'Upper_Exceedance':hi[i,j]}])
    return ev,s

def reproduce_outer_predictions(ctx,t,w,train,test,package,role_predictions,rows,audit):
    """核对包内所有保存模型，而不仅3个AD角色；不调用fit。"""
    n,pre=ctx['n'],ctx['pre'];f=w['Fold'];p=ctx['preds'];allp=pd.concat([p['16_外层预测明细'],p['18_外层基线预测']],ignore_index=True)
    allp=allp[(allp.Target==t)&(allp.Outer_Fold==f)];rolemap=package['Role_Mapping'];audit.check(f'{t} fold{f} 模型包窗口/选择指纹',package['Window']==w and fingerprint(rolemap)==package['Selection_Fingerprint'])
    manifest_record=next(r for r in ctx['nm']['Model_Packages'] if r['Target']==t and r['Outer_Fold']==f)
    audit.check(f'{t} fold{f} 模型包角色',rolemap==json.loads(manifest_record['Role_Mapping_JSON']) and set(package['Models'])==set(json.loads(manifest_record['Model_IDs_JSON'])))
    for role,r in role_predictions.items():
        mid=r.Model_ID.iloc[0];audit.check(f'{t} fold{f} {role} 包角色身份',mid in package['Models'] and (role in ['lag1','roll3'] or rolemap[role]==mid))
    matrices={}
    for mid,b in package['Models'].items():
        q=allp[allp.Model_ID==mid].sort_values(DAY).reset_index(drop=True)
        audit.check(mid+' 训练/测试身份',b['Target']==t and b['Model_ID']==mid and b['Fingerprints']==ctx['nm']['Fingerprints'] and b['Train_Sample_IDs']==[int(x) for x in train[ID]] and canonical_identity(q.rename(columns={'Sample_ID':ID})).equals(canonical_identity(test)) and close(q.Observed,test[t]))
        pr=n.predict_model_bundle(pre,b,test);diff=float(np.max(np.abs(pr-q.Predicted.to_numpy(dtype=float))))
        audit.check(mid+' 03预测复现',close(pr,q.Predicted),diff)
        for role,r in role_predictions.items():
            if r.Model_ID.iloc[0]==mid:audit.check(mid+' '+role+' 角色预测复现',close(pr,r.Predicted))
        add_rows(rows,'reproduce',[{'Target':t,'Outer_Fold':f,'Model_ID':mid,'Algorithm':b['Algorithm'],'Feature_Group':b['Feature_Group'],'Train_N':len(train),'Test_N':len(test),'Max_Abs_Diff':diff,'Status':'PASS'}])
        if b['Algorithm'] not in n.BASELINES and mid in {rolemap[r] for r in AD_ROLES}:
            st=b['Preprocessor_State'];x=pre.transform_split_data(train,st,training=True);v=pre.transform_split_data(test,st)
            audit.check(mid+' AD实际输入',list(x['X'].columns)==b['Feature_Columns'] and list(v['X'].columns)==b['Feature_Columns'] and close(x['X'].mean(0),np.zeros(len(b['Feature_Columns']))) )
            matrices[mid]=(x,v)
    return matrices

def feature_space_analysis(t,f,mid,space,cols,x,v,train,test,rows,audit):
    xu=x['X_unscaled'][cols];vu=v['X_unscaled'][cols];xz=x['X'][cols];vz=v['X'][cols]
    s=fit_feature_ad(xz,cols,train[ID].to_numpy(),xu);e=evaluate_feature_ad(vz,s,vu);meta={'Target':t,'Outer_Fold':f,'Model_ID':mid,'Space':space}
    add_rows(rows,'model_threshold',[threshold_record(s,**meta)]);add_rows(rows,'model_loo',loo_frame(s),**meta)
    lo,hi,flag=check_variable_ranges(vu,s);audit.check(mid+' '+space+' 范围核查',np.array_equal(flag.sum(1),e.Out_of_Range_Count.to_numpy()))
    for j,c in enumerate(cols):
        obs=train[c].dropna() if c in train else pd.Series(dtype=float)
        add_rows(rows,'ranges',[{**meta,'Variable':c,'Train_Min':s['min'][j],'Train_Max':s['max'][j],'Observed_Train_Min':obs.min(),'Observed_Train_Max':obs.max(),'Constant':bool(s['constant'][j])}])
    exceed=[]
    for i,j in zip(*np.where(flag)):
        exceed.append({**meta,'Sample_ID':int(test[ID].iloc[i]),'Date':test[DATE].iloc[i],'Variable':cols[j],'Value':vu.iloc[i,j],'Lower_Exceedance':lo[i,j],'Upper_Exceedance':hi[i,j]})
    add_rows(rows,'exceed',exceed)
    e['Sample_ID']=test[ID].to_numpy();e['Date']=test[DATE].to_numpy();e['Calendar_Day']=test[DAY].to_numpy()
    e['Nearest_Train_Operation_ID']=e.Nearest_Train_Sample_ID.map(train.set_index(ID).Operation_Combination_ID)
    add_rows(rows,'ad_unique',e,**meta);return e

def build_generalization_table(ctx,targets,rows,audit,loader=None):
    """loader仅供独立单元测试注入；正式run固定调用03原包加载器。"""
    n,pre=ctx['n'],ctx['pre'];frames=[];alt_frames=[]
    for t in targets:
        d=ctx['data'][t];infl=t.replace('eff.','Inf.')
        for w in ctx['outer_windows']:
            f=w['Fold'];LOG.info('%s fold%02d 外层工况与AD',t,f);train,test=pre.window_frames(d,w);rp=get_role_predictions(ctx,t,w,test,audit)
            package=loader(t,w,train,test,rp) if loader else n.load_fold_package(t,f,ctx['nested_dir'],ctx['nm'])
            matrices=reproduce_outer_predictions(ctx,t,w,train,test,package,rp,rows,audit)
            op,s=operation_analysis(ctx,t,w,train,test,rows,audit)
            observed=train[infl].dropna().to_numpy(dtype=float);q1,q2=np.quantile(observed,[1/3,2/3]) if len(observed) else (np.nan,np.nan)
            add_rows(rows,'influent_threshold',[{'Target':t,'Outer_Fold':f,'Variable':infl,'Observed_Train_N':len(observed),'Q1':q1,'Q2':q2,'Coincident_Thresholds':q1==q2}])
            vals=test[infl].to_numpy(dtype=float);inlevel=np.where(~np.isfinite(vals)|~np.isfinite(q1),'Unknown',np.where(vals<=q1,'Low',np.where(vals<=q2,'Middle','High')))
            meta=['Operation_Block_ID','Operation_Combination_ID','Days_Since_Operation_Change','Transition_3d','Transition_7d','Transition_14d','Lag1_Source_ID','Lag1_Age_Days','Lag2_Source_ID','Lag2_Age_Days','Lag3_Source_ID','Lag3_Age_Days',t+'_lag1',t+'_lag2',t+'_roll3']
            common=test[[ID,DAY,DATE]+RAW+meta].copy().rename(columns={ID:'Sample_ID'});common['Target']=t;common['Outer_Fold']=f;common['Observed']=test[t].to_numpy();common['Influent_Level']=inlevel;common['Influent_Value']=vals;common['DO_Group']=np.where(test.Aerobic_DO<=2,'Low_DO','Higher_DO');common['History_Age_Group']=np.where(test.Lag1_Age_Days==1,'1d','>1d');common['Seen_Operation']=np.where(op.Exact_Match,'Seen','Unseen')
            for days in (3,7,14):common['Transition_'+str(days)+'_Group']=np.where(test['Transition_'+str(days)+'d'].isna(),'Unknown',np.where(test['Transition_'+str(days)+'d']==1,'Transition','Other_days'))
            for c in op:common['Op_'+c]=op[c].to_numpy()
            # 03已有固定F0/H-only模型的实际预处理器，用于独立替代空间，非全期拟合。
            ad_cache={};no_mech_cache={};rolemap=package['Role_Mapping'];ids={rolemap[r] for r in AD_ROLES}
            # 只有所需角色的完整空间；按Model_ID去重。
            for mid in sorted(ids):
                b=package['Models'][mid]
                if b['Algorithm'] in n.BASELINES:continue
                x,v=matrices[mid];cols=b['Feature_Columns'];ad_cache[mid]=feature_space_analysis(t,f,mid,'Full',cols,x,v,train,test,rows,audit)
                if b['Feature_Group'] in ['F1','F3']:
                    keep=[c for c in cols if c not in pre.MECH];e=feature_space_analysis(t,f,mid,'No_mechanism',keep,x,v,train,test,rows,audit);no_mech_cache[mid]=e;alt_frames.append(e.assign(Target=t,Outer_Fold=f,Model_ID=mid,Space='No_mechanism'))
            # 原始9维、历史3维使用实际固定消融模型的Scaler，和完整模型空间独立评价。
            alt={}
            for group,space in [('F0','Raw9'),('H-only','History3')]:
                bb=[b for b in package['Models'].values() if b['Feature_Group']==group and b['Algorithm']==n.FIXED_ALGO[t]];audit.check(f'{t} fold{f} {space} 参照模型唯一',len(bb)==1);b=bb[0]
                x=pre.transform_split_data(train,b['Preprocessor_State'],training=True);v=pre.transform_split_data(test,b['Preprocessor_State']);e=feature_space_analysis(t,f,b['Model_ID'],space,b['Feature_Columns'],x,v,train,test,rows,audit);alt[space]=e;alt_frames.append(e.assign(Target=t,Outer_Fold=f,Model_ID=b['Model_ID'],Space=space))
            for role,r in rp.items():
                a=common.copy();mid=r.Model_ID.iloc[0];a['Model_Role']=role;a['Model_ID']=mid;a['Feature_Group']=r.Feature_Group.iloc[0];a['Algorithm']=r.Algorithm.iloc[0];a['Predicted']=r.Predicted.to_numpy();a['Residual']=a.Predicted-a.Observed;a['Abs_Error']=a.Residual.abs();a['Lag1_Predicted']=r.Lag1_Predicted.to_numpy();a['Roll3_Predicted']=r.Roll3_Predicted.to_numpy();a['Imputation_Flag']=r.Imputation_Flag.to_numpy();a['Train_End_Day']=w['Train_End']
                if role in AD_ROLES and mid in ad_cache:
                    e=ad_cache[mid]
                    for c in ['Distance','Distance_Ratio','Constant_Level_Novelty','Out_of_Range_Count','Out_of_Range_Variables','Nearest_Train_Sample_ID','Nearest_Train_Operation_ID','Neighbor_Train_Sample_IDs','Support_P90','Support_P95','Support_P99']:a['Model_'+c]=e[c].to_numpy()
                else:
                    for c in ['Support_P90','Support_P95','Support_P99']:a['Model_'+c]='Not-applicable' if r.Algorithm.iloc[0] in n.BASELINES else 'Not-requested'
                if mid in no_mech_cache and role in AD_ROLES:
                    e=no_mech_cache[mid];a['No_mechanism_Distance_Ratio']=e.Distance_Ratio.to_numpy();a['No_mechanism_Support_P95']=e.Support_P95.to_numpy()
                for space,e in alt.items():a[space+'_Distance_Ratio']=e.Distance_Ratio.to_numpy();a[space+'_Support_P95']=e.Support_P95.to_numpy()
                frames.append(a)
    full=pd.concat(frames,ignore_index=True)
    for t in targets:
        d=full[full.Target==t];audit.check(t+' 统一外层样本',all(len(g)==sum(len(ctx['pre'].window_frames(ctx['data'][t],w)[1]) for w in ctx['outer_windows']) and not g.Sample_ID.duplicated().any() for _,g in d.groupby('Model_Role')))
    return full,pd.concat(alt_frames,ignore_index=True)

# ---------------------- 分组、误差及适用域警示价值 ----------------------
def metrics(n,q):
    if not len(q):return {'N':0,'RMSE':np.nan,'MAE':np.nan,'Bias':np.nan,'R2':np.nan,'Metric_Status':'EMPTY','Stability_Status':'Not-evaluable'}
    y=q.Observed.to_numpy(dtype=float);p=q.Predicted.to_numpy(dtype=float);m=n.calc_metrics(y,p)
    if len(y)<10:m['R2']=np.nan
    m.update(Stability_Status='Descriptive_only_n_lt_10' if len(y)<10 else 'Descriptive_n_ge_10',Observed_Mean=float(y.mean()),Observed_SD=float(y.std(ddof=1)) if len(y)>1 else np.nan,Observed_Min=float(y.min()),Observed_Max=float(y.max()),Observed_P25=float(np.quantile(y,.25)),Observed_P50=float(np.median(y)),Observed_P75=float(np.quantile(y,.75)),Predicted_Mean=float(p.mean()),Predicted_SD=float(p.std(ddof=1)) if len(p)>1 else np.nan,Predicted_Min=float(p.min()),Predicted_Max=float(p.max()),Date_Start=q.Date.min(),Date_End=q.Date.max())
    if 'Outer_Fold' in q:m['Fold_Counts_JSON']=jsonstr({str(int(k)):int(v) for k,v in q.Outer_Fold.value_counts().sort_index().items()})
    for label,col in [('lag1','Lag1_Predicted'),('roll3','Roll3_Predicted')]:
        if col in q:
            z=n.calc_metrics(y,q[col]);m[label+'_RMSE']=z['RMSE'];m[label+'_MAE']=z['MAE'];m[label+'_Bias']=z['Bias'];m['Delta_RMSE_vs_'+label]=z['RMSE']-m['RMSE'];m['Delta_MAE_vs_'+label]=z['MAE']-m['MAE']
    return m

def group_metrics(n,full,dimensions):
    out=[]
    for (t,role),q in full.groupby(['Target','Model_Role'],sort=False):
        out.append({'Target':t,'Model_Role':role,'Dimension':'All','Level':'All',**metrics(n,q)})
        for col,levels in dimensions.items():
            if col not in q:continue
            for level in levels if levels is not None else q[col].dropna().unique():
                g=q[q[col]==level];out.append({'Target':t,'Model_Role':role,'Dimension':col,'Level':str(level),**metrics(n,g)})
    return pd.DataFrame(out)

def summarize_subgroup_metrics(n,full):
    return group_metrics(n,full,{'Outer_Fold':range(1,6),'Operation_Block_ID':None,'Seen_Operation':['Seen','Unseen'],'Transition_7_Group':['Transition','Other_days','Unknown'],'Transition_3_Group':['Transition','Other_days','Unknown'],'Transition_14_Group':['Transition','Other_days','Unknown'],'DO_Group':['Low_DO','Higher_DO'],'Influent_Level':['Low','Middle','High','Unknown'],'History_Age_Group':['1d','>1d']})

def summarize_ad(n,full):
    d=full.copy();d['Model_Range_Group']=np.where(d.Model_Out_of_Range_Count.isna(),'Not-applicable',np.where(d.Model_Out_of_Range_Count>0,'Out_of_range','Within_range'));d['Op_Range_Group']=np.where(d.Op_Out_of_Range_Count>0,'Out_of_range','Within_range')
    dims={'Op_Support_P95':['Exact','Neighbor','Low','Not-evaluable'],'Op_Support_P90':['Exact','Neighbor','Low','Not-evaluable'],'Op_Support_Max':['Exact','Neighbor','Low','Not-evaluable'],'Model_Support_P95':['In-AD','Out-of-AD','Not-evaluable','Not-applicable','Not-requested'],'Model_Range_Group':['Out_of_range','Within_range','Not-applicable'],'Op_Range_Group':['Out_of_range','Within_range'],'Raw9_Support_P95':['In-AD','Out-of-AD','Not-evaluable'],'History3_Support_P95':['In-AD','Out-of-AD','Not-evaluable'],'No_mechanism_Support_P95':['In-AD','Out-of-AD','Not-evaluable']}
    return group_metrics(n,d,dims)

def analyze_error_distance(full):
    rows=[];spaces={'Operation':'Op_Distance_Ratio','Model':'Model_Distance_Ratio','Raw9':'Raw9_Distance_Ratio','History3':'History3_Distance_Ratio','No_mechanism':'No_mechanism_Distance_Ratio'}
    for (t,role),q in full.groupby(['Target','Model_Role'],sort=False):
        for space,c in spaces.items():
            for fold in [0,1,2,3,4,5]:
                g=q if fold==0 else q[q.Outer_Fold==fold];g=g.loc[np.isfinite(g[c])&np.isfinite(g.Abs_Error)] if c in g else g.iloc[:0];x=g[c] if c in g else pd.Series(dtype=float);y=g.Abs_Error
                valid=len(g)>=10 and x.nunique()>1 and y.nunique()>1
                rows.append({'Target':t,'Model_Role':role,'Space':space,'Outer_Fold':fold,'N':len(g),'Pearson':x.corr(y) if valid else np.nan,'Spearman':x.corr(y,method='spearman') if valid else np.nan,'Status':'Descriptive' if valid else 'Not-evaluable'})
    return pd.DataFrame(rows)

def evaluate_ad_retention(n,full):
    rows=[]
    for (t,role),q in full.groupby(['Target','Model_Role'],sort=False):
        for space,ths,accepted in [('Op',['P90','P95','Max'],['Exact','Neighbor']),('Model',['P90','P95','P99'],['In-AD'])]:
            for th in ths:
                c=space+'_Support_'+th
                if c not in q:continue
                keep=q[c].isin(accepted);known=q[c].isin(accepted+(['Low'] if space=='Op' else ['Out-of-AD']));reject=known&~keep
                for label,g in [('All',q),('Retained',q[keep]),('Rejected',q[reject]),('Not_evaluable',q[~known])]:
                    rows.append({'Target':t,'Model_Role':role,'Space':space,'Threshold':th,'Subset':label,'Total_N':len(q),'Retention_Rate':float(keep.mean()),'Evaluable_N':int(known.sum()),'Rejected_N':int(reject.sum()),'Not_evaluable_N':int((~known).sum()),**metrics(n,g)})
    return pd.DataFrame(rows)

def diagnose_extreme_errors(n,full):
    d=full.copy();d['Actual_Quantile_Group']='';d['TP_Concentration_Group']='Not-applicable';thresholds=[]
    for t,g in d.groupby('Target'):
        # 相同样本跨角色去重；事后诊断，不作为预测输入。
        y=g.drop_duplicates('Sample_ID').Observed.to_numpy();q=np.quantile(y,[.25,.5,.75]);thresholds.append({'Target':t,'Q25':q[0],'Q50':q[1],'Q75':q[2],'Scope':'Outer_observed_diagnostic_only'})
        d.loc[g.index,'Actual_Quantile_Group']=np.array(['Q1','Q2','Q3','Q4'])[np.searchsorted(q,g.Observed.to_numpy(),side='left')]
        if t=='eff.TP':d.loc[g.index,'TP_Concentration_Group']=np.array(['<=0.5','0.5-1.0','1.0-2.0','>2.0'])[np.searchsorted([.5,1,2],g.Observed.to_numpy(),side='left')]
    groups=group_metrics(n,d,{'Actual_Quantile_Group':['Q1','Q2','Q3','Q4'],'TP_Concentration_Group':['<=0.5','0.5-1.0','1.0-2.0','>2.0']})
    ext=[]
    for (t,role),g in d[d.Model_Role.isin(AD_ROLES)].groupby(['Target','Model_Role'],sort=False):
        x=g.sort_values(['Abs_Error','Calendar_Day'],ascending=[False,True]).head(20).copy();x['Diagnostic']='Top_absolute_error';x['Rank']=np.arange(1,len(x)+1);ext.append(x)
        if t=='eff.TP':x=g.sort_values(['Observed','Calendar_Day'],ascending=[False,True]).head(20).copy();x['Diagnostic']='Top_observed_TP';x['Rank']=np.arange(1,len(x)+1);ext.append(x)
    return d,groups,pd.DataFrame(thresholds),pd.concat(ext,ignore_index=True)

# ---------------------- 阶段起点与低氧敏感性 ----------------------
def build_stage_windows(base,min_history=348):
    """只从01真实连续工况区段提取，不以预测误差选起点。"""
    result=[]
    for bid,g in base.groupby('Operation_Block_ID',sort=False):
        a=int(g[DAY].min());z=int(g[DAY].max())
        if a<=min_history or not g.Operation_Valid.eq(1).all():continue
        require(len(g)==z-a+1 and g.Operation_Combination_ID.nunique()==1,'工况区段不连续或组合不唯一 '+str(bid))
        if not bool(g.Operation_Change_Known.iloc[0]):continue
        result.append({'Stage_ID':str(bid),'Fold':int(str(bid).lstrip('B')),'Train_Start':1,'Train_End':a-1,'Test_Start':a,'Test_End':z,'Operation_Combination_ID':str(g.Operation_Combination_ID.iloc[0]),'Start_Date':str(pd.Timestamp(g[DATE].min()).date()),'End_Date':str(pd.Timestamp(g[DATE].max()).date()),'Calendar_N':len(g)})
    return result

def _search_feasible(pre,frame,t,calendar,train_end):
    windows=pre.make_time_windows(calendar,train_end=train_end)
    for w in windows:
        tr,va=pre.window_frames(frame,w)
        if len(tr)<2 or len(va)<2:return False,'Insufficient_inner_samples'
        if any(not tr[c].notna().any() for c in RAW if c.startswith('Inf.')):return False,'Missing_training_influent'
    return True,''

def _stage_id(mid,stream,unit):
    # 明确区别于03的外层fold编号；不改变Candidate_ID。
    prefix=mid.split('_fold',1)[0]
    tail=mid.split('_fold',1)[1].split('_',1)[1]
    return prefix+'_'+stream+'_'+unit+'_'+tail

def run_stage_validation(ctx,t,w,grid,parallel,signature,model_path,audit,stream='Stage_start',filtered=None):
    """每段独立完整内层搜索；仅拟合必要角色。filtered只用于低DO分支。
    不依赖03/05的终选超参数，不在测试段内重新调参。
    """
    pre,n=ctx['pre'],ctx['n'];unit=w.get('Stage_ID','fold%02d'%w['Fold']);a=ScopedAudit(audit,t+' '+stream+' '+unit);frame=ctx['data'][t] if filtered is None else filtered
    train,test=pre.window_frames(frame,w);prefix=frame.loc[frame[DAY]<=w['Train_End']].reset_index(drop=True)
    feasible,why=_search_feasible(pre,prefix,t,ctx['days'],w['Train_End']);meta={'Target':t,'Stream':stream,'Unit_ID':unit,'Stage_ID':unit,'Outer_Fold':w['Fold']}
    seen=bool(test.Operation_Combination_ID.isin(train.Operation_Combination_ID).all()) if len(test) else False
    window_row={**meta,**{k:v for k,v in w.items() if k not in ['Stage_ID']},'Train_N':len(train),'Test_N':len(test),'Stage_Seen':seen,'Status':'SUCCESS' if feasible and len(test)>0 else why or 'No_test_samples'}
    rows=defaultdict(list);add_rows(rows,'stage_windows',[window_row])
    if not feasible or not len(test):return rows,None,0,0,0
    a.check('时间顺序',len(train)>0 and train[DAY].max()<test[DAY].min() and not set(train[ID])&set(test[ID]))
    search=n.run_inner_search(pre,prefix,t,ctx['days'],w['Train_End'],outer_fold=w['Fold'],grid=grid,parallel=parallel,sink=None)
    windows=pre.make_time_windows(ctx['days'],train_end=w['Train_End']);ctx['freeze'].verify_search(n,pre,prefix,t,search,grid,windows,a)
    # 保留所有候选分折/汇总、复核/种子、样本/预处理/警告；不保存数百万逐样本内层预测。
    for key in ['initial_fold','initial_summary','shortlist','seed_review','ensemble_review','selected','roles','baseline_inner','samples','windows','imputation_summary','imputation_detail','scaler','warnings']:
        tab=search['tables'].get(key,[])
        if tab:
            d=pd.DataFrame(tab);d['Search_Model_ID']=d.Model_ID if 'Model_ID' in d else ''
            if 'Model_ID' in d:d['Model_ID']=d.Model_ID.map(lambda m:_stage_id(m,'stage' if stream=='Stage_start' else 'lowDO',unit))
            add_rows(rows,'stage_inner_windows' if key=='windows' else 'stage_'+key,d,Stream=stream,Unit_ID=unit)
    # 03预处理审计键名可能不同，明确保存其全部实际内容。
    for key,tab in search['tables'].items():
        if key not in ['initial_fold','initial_summary','shortlist','seed_review','ensemble_review','selected','roles','baseline_inner','samples','windows','imputation_summary','imputation_detail','scaler','warnings'] and tab:
            add_rows(rows,'stage_'+key,tab,Stream=stream,Unit_ID=unit)
    roles={r:search['roles'][r] for r in ROLES if r not in ['lag1','roll3']};roles.update({r:next(v for v in search['baseline_rows'] if v['Algorithm']==r) for r in ['lag1','roll3']})
    selections={};rolemap={}
    for role,r in roles.items():
        rr=dict(r);rr['Model_ID']=_stage_id(rr['Model_ID'],'stage' if stream=='Stage_start' else 'lowDO',unit);rolemap[role]=rr['Model_ID'];selections[rr['Model_ID']]=rr
    sel_hash=fingerprint(rolemap);pkg={'Interface_Version':INTERFACE_VERSION,'Script_Version':VERSION,'Target':t,'Stream':stream,'Unit_ID':unit,'Window':w,'Fingerprints':signature,'Role_Mapping':rolemap,'Selection_Fingerprint':sel_hash,'Models':{}}
    predictions={};final=0
    for mid,r in selections.items():
        b=n.fit_model_bundle(pre,train,r,fingerprints=signature);pkg['Models'][mid]=b;result=n.predict_model_bundle(pre,b,test,return_members=True);predictions[mid]=result['Predicted'];final+=len(b['Estimators'])
        for z,info in zip(b['Seeds'],b['Fit_Info']):
            add_rows(rows,'stage_final_fit',[{**meta,'Model_ID':mid,'Algorithm':b['Algorithm'],'Candidate_ID':b['Candidate_ID'],'Seed':str(z),**info}])
        for seed,pred in result['Members'].items():
            add_rows(rows,'stage_members',pd.DataFrame({'Sample_ID':test[ID],'Date':test[DATE],'Calendar_Day':test[DAY],'Observed':test[t],'Predicted':pred}),**meta,Model_ID=mid,Seed=seed)
        if result['Members']:a.check(mid+' 集成均值',close(result['Predicted'],np.mean(np.stack(list(result['Members'].values())),axis=0)))
    require(fingerprint(rolemap)==sel_hash,'阶段选择身份被修改')
    for role,mid in rolemap.items():
        b=pkg['Models'][mid];p=predictions[mid];q=pd.DataFrame({'Sample_ID':test[ID],'Date':test[DATE],'Calendar_Day':test[DAY],'Operation_Block_ID':test.Operation_Block_ID,'Operation_Combination_ID':test.Operation_Combination_ID,'Seen_Operation':np.where(test.Operation_Combination_ID.isin(train.Operation_Combination_ID),'Seen','Unseen'),'Aerobic_DO':test.Aerobic_DO,'History_Age_Days':test.Lag1_Age_Days,'Observed':test[t],'Predicted':p,'Lag1_Predicted':test[t+'_lag1'],'Roll3_Predicted':test[t+'_roll3']});q['Residual']=q.Predicted-q.Observed;q['Train_End_Day']=w['Train_End']
        add_rows(rows,'stage_predictions',q,**meta,Model_Role=role,Model_ID=mid,Feature_Group=b['Feature_Group'],Algorithm=b['Algorithm'],Candidate_ID=b['Candidate_ID'])
        add_rows(rows,'stage_role_map',[{**meta,'Model_Role':role,'Model_ID':mid,'Feature_Group':b['Feature_Group'],'Algorithm':b['Algorithm'],'Candidate_ID':b['Candidate_ID'],'Inner_RMSE':roles[role]['RMSE'],'Inner_MAE':roles[role]['MAE']}])
    Path(model_path).parent.mkdir(parents=True,exist_ok=True);joblib.dump(pkg,model_path,compress=3);restored=joblib.load(model_path);maxdiff=0.
    a.check('模型包角色/指纹',restored['Selection_Fingerprint']==sel_hash and restored['Fingerprints']==signature and restored['Role_Mapping']==rolemap)
    for mid,b in restored['Models'].items():
        p=n.predict_model_bundle(pre,b,test);diff=float(np.max(abs(p-predictions[mid])));maxdiff=max(maxdiff,diff);a.check(mid+' 读回复现',close(p,predictions[mid]),diff)
    package_record={**meta,'File':'models/'+Path(model_path).name,'SHA256':sha256_file(model_path),'Model_N':len(selections),'Estimator_N':final,'Train_N':len(train),'Test_N':len(test),'Selection_Fingerprint':sel_hash,'Readback_MaxAbsDiff':maxdiff,'Readback_Verified':True}
    add_rows(rows,'stage_packages',[package_record]);initial=len(search['tables']['initial_fold']);extra=sum(r['Inner_Fold']>0 and not r['Reused_Initial_Seed'] for r in search['tables']['seed_review']);a.check('拟合计数',initial==3*5*sum(len(v) for v in grid.values()) and extra==12*len(search['tables']['shortlist']))
    add_rows(rows,'stage_fit_counts',[{**meta,'Initial_Fits':initial,'Extra_Seed_Fits':extra,'Final_Member_Fits':final}]);return rows,package_record,initial,extra,final

def _combine(rows,other):
    for k,v in other.items():rows[k].extend(v)

def _checkpoint_path(out,sig,t,unit,stream):return out/'checkpoints'/sig/(SHORT[t]+'_'+stream+'_'+unit)

def save_checkpoint(path,signature,rows,record,model,checks,counts):
    # 仅在完整搜索、拟合、核查都完成后保存，最后写meta；恢复时校验模型及表数据。
    path.mkdir(parents=True,exist_ok=True);p=path/'result.joblib';mp=path/'model.joblib';m=path/'meta.json';tmp=path/'result.tmp';joblib.dump({'rows':dict(rows),'record':record,'checks':checks,'counts':counts},tmp,compress=3);os.replace(tmp,p)
    if record:
        shutil.copy2(model,path/'model.tmp');os.replace(path/'model.tmp',mp)
    payload={'Signature':signature,'Result_SHA256':sha256_file(p),'Model_SHA256':sha256_file(mp) if record else None};temp=path/'meta.tmp';temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,m)

def restore_checkpoint(path,signature,model):
    m=path/'meta.json'
    if not m.is_file():return None
    d=read_json(m);require(d['Signature']==signature,'检查点指纹不匹配，请禁用--resume重新运行');p=path/'result.joblib';require(sha256_file(p)==d['Result_SHA256'],'检查点结果指纹不符');obj=joblib.load(p)
    if obj['record']:
        mp=path/'model.joblib';require(sha256_file(mp)==d['Model_SHA256']==obj['record']['SHA256'],'检查点模型指纹不符');shutil.copy2(mp,model)
    return obj

def run_unit(ctx,t,w,grid,parallel,signature,stage,out,resume,audit,rows,stream='Stage_start',filtered=None):
    unit=w.get('Stage_ID','fold%02d'%w['Fold']);model=stage/'models'/(SHORT[t]+'_'+('stage' if stream=='Stage_start' else 'lowDO')+'_'+unit+'.joblib');cp=_checkpoint_path(out,fingerprint(signature),t,unit,stream)
    cached=restore_checkpoint(cp,signature,model) if resume else None
    if cached is not None:
        r=cached['record'];require(r is None or (r['Target']==t and r['Stream']==stream and r['Unit_ID']==unit and r['File']=='models/'+model.name),'检查点身份不匹配')
        audit.rows.extend(cached['checks']);_combine(rows,cached['rows']);LOG.info('%s %s 恢复完整检查点',t,unit);return cached['counts'],True
    before=len(audit.rows);r,record,initial,extra,final=run_stage_validation(ctx,t,w,grid,parallel,signature,model,audit,stream,filtered)
    counts=[initial,extra,final]
    if resume:save_checkpoint(cp,signature,r,record,model,audit.rows[before:],counts)
    _combine(rows,r);return counts,False

def run_low_do_sensitivity(ctx,targets,full,grid,parallel,signature,stage,out,resume,audit,rows):
    n,pre=ctx['n'],ctx['pre'];counts=[0,0,0];restored=0
    for t in targets:
        d=ctx['data'][t];low=d[d.Aerobic_DO<=2].reset_index(drop=True)
        for w in ctx['outer_windows']:
            f=w['Fold'];train,test=pre.window_frames(d,w);tr,te=pre.window_frames(low,w);inner=pre.make_time_windows(ctx['days'],train_end=w['Train_End']);same_ids=canonical_identity(train).equals(canonical_identity(tr));parts=[]
            for iw in inner:
                a,b=pre.window_frames(d,iw);c,e=pre.window_frames(low,iw);equal=canonical_identity(a).equals(canonical_identity(c)) and canonical_identity(b).equals(canonical_identity(e));parts.append(equal)
                add_rows(rows,'low_identity',[{'Target':t,'Outer_Fold':f,'Inner_Fold':iw['Fold'],'Full_Train_N':len(a),'Low_Train_N':len(c),'Full_Validation_N':len(b),'Low_Validation_N':len(e),'Identical':equal,'Full_Train_IDs_JSON':jsonstr([int(x) for x in a[ID]]),'Low_Train_IDs_JSON':jsonstr([int(x) for x in c[ID]]),'Full_Validation_IDs_JSON':jsonstr([int(x) for x in b[ID]]),'Low_Validation_IDs_JSON':jsonstr([int(x) for x in e[ID]])}])
            ident=same_ids and all(parts);feasible,why=_search_feasible(pre,low,t,ctx['days'],w['Train_End']);status='No_low_DO_test' if not len(te) else ('Identical_Training_Sets' if ident else ('Independent_refit' if feasible else 'Not-evaluable'))
            add_rows(rows,'low_identity',[{'Target':t,'Outer_Fold':f,'Inner_Fold':0,'Full_Train_N':len(train),'Low_Train_N':len(tr),'Full_Validation_N':len(test),'Low_Validation_N':len(te),'Identical':same_ids,'Full_Train_IDs_JSON':jsonstr([int(x) for x in train[ID]]),'Low_Train_IDs_JSON':jsonstr([int(x) for x in tr[ID]]),'Full_Validation_IDs_JSON':jsonstr([int(x) for x in test[ID]]),'Low_Validation_IDs_JSON':jsonstr([int(x) for x in te[ID]])}])
            q=full[(full.Target==t)&(full.Outer_Fold==f)&(full.Model_Role=='Selected_Predictor')&full.Sample_ID.isin(te[ID])].sort_values(DAY).reset_index(drop=True)
            audit.check(f'{t} fold{f} 低DO配对样本',canonical_identity(q.rename(columns={'Sample_ID':ID})).equals(canonical_identity(te)))
            lowpred=None
            if status=='Identical_Training_Sets':lowpred=q.Predicted.to_numpy(dtype=float).copy()
            elif status=='Independent_refit':
                # 同一时间边界，仅低DO训练标签行及内层评价；历史特征仍从02全有效观测构造。
                ww={**w,'Stage_ID':'fold%02d'%f};c,rr=run_unit(ctx,t,ww,grid,parallel,signature,stage,out,resume,audit,rows,'Low_DO',low);counts=[a+b for a,b in zip(counts,c)];restored+=int(rr)
                r=rows['stage_predictions'][-len(ROLES):];qq=pd.concat(r,ignore_index=True);qq=qq[(qq.Target==t)&(qq.Stream=='Low_DO')&(qq.Unit_ID==ww['Stage_ID'])&(qq.Model_Role=='Selected_Predictor')].sort_values(DAY)
                audit.check(f'{t} fold{f} 低DO独立预测配对',canonical_identity(qq.rename(columns={'Sample_ID':ID})).equals(canonical_identity(te)));lowpred=qq.Predicted.to_numpy(dtype=float)
            row={'Target':t,'Outer_Fold':f,'Status':status,'Reason':why if status=='Not-evaluable' else ('No_distinct_training_strategy' if ident else ''),'All_Train_N':len(train),'Low_Train_N':len(tr),'Higher_DO_Train_N':len(train)-len(tr),'Low_Test_N':len(te),'All_Inner_Identical':all(parts),'Refit_Required':status=='Independent_refit'}
            m=metrics(n,q);row.update({'Full_'+k:m.get(k,np.nan) for k in ['RMSE','MAE','Bias','R2']})
            if lowpred is not None:
                qq=q.copy();qq['Predicted']=lowpred;mm=metrics(n,qq);row.update({'Low_'+k:mm.get(k,np.nan) for k in ['RMSE','MAE','Bias','R2']});row['Delta_RMSE']=m['RMSE']-mm['RMSE'];row['Delta_MAE']=m['MAE']-mm['MAE'];add_rows(rows,'low_predictions',q[['Target','Outer_Fold','Sample_ID',DATE,DAY,'Observed','Predicted']].rename(columns={'Predicted':'Full_Predicted'}).assign(Low_Predicted=lowpred,Status=status))
            add_rows(rows,'low_summary',[row])
    return counts,restored

def stage_metrics(n,p):
    if p.empty:return pd.DataFrame()
    rows=[]
    for (t,stream,role),q in p.groupby(['Target','Stream','Model_Role'],sort=False):
        if stream!='Stage_start':continue
        require(not q.Sample_ID.duplicated().any(),'阶段合并样本重复')
        for unit,g in q.groupby('Unit_ID',sort=False):rows.append({'Target':t,'Stream':stream,'Model_Role':role,'Scope':'Stage','Level':unit,**metrics(n,g)})
        rows.append({'Target':t,'Stream':stream,'Model_Role':role,'Scope':'Pooled_stages','Level':'All',**metrics(n,q)})
        for seen,g in q.groupby('Seen_Operation'):rows.append({'Target':t,'Stream':stream,'Model_Role':role,'Scope':'Seen_Operation','Level':seen,**metrics(n,g)})
    return pd.DataFrame(rows)

def low_pooled_metrics(n,p):
    if p.empty:return pd.DataFrame()
    out=[]
    for t,q in p.groupby('Target',sort=False):
        a=q.copy();b=q.copy();a['Predicted']=a.Full_Predicted;b['Predicted']=b.Low_Predicted;m=metrics(n,a);k=metrics(n,b);out.append({'Target':t,'Outer_Fold':0,'Status':'Identical_Training_Sets' if q.Status.eq('Identical_Training_Sets').all() else 'Pooled_evaluable_pairs','Low_Test_N':len(q),**{'Full_'+v:m[v] for v in ['RMSE','MAE','Bias','R2']},**{'Low_'+v:k[v] for v in ['RMSE','MAE','Bias','R2']},'Delta_RMSE':m['RMSE']-k['RMSE'],'Delta_MAE':m['MAE']-k['MAE']})
    return pd.DataFrame(out)

# ---------------------- 图件与输出 ----------------------
def draw_figures(directory,tables,targets):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from PIL import Image
    directory.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    records=[];colors=['#527DA9','#398477','#B87665','#8997A5'];data=tables['generalization'];best=data[data.Model_Role=='Best_ML'];sub=tables['subgroups'];ad=tables['ad_groups']
    def panels():
        nc=2 if len(targets)>1 else 1;nr=(len(targets)+nc-1)//nc;fig,ax=plt.subplots(nr,nc,figsize=(10 if nc==2 else 6,3.5*nr),squeeze=False);aa=list(ax.ravel())
        for a in aa[len(targets):]:a.set_visible(False)
        return fig,aa[:len(targets)]
    def save(f,name):
        f.tight_layout();p=directory/name;f.savefig(p,dpi=DPI,bbox_inches='tight',facecolor='white');plt.close(f)
        with Image.open(p) as im:
            require(im.format=='PNG' and all(abs(v-DPI)<.1 for v in im.info.get('dpi',(0,0))),'PNG/DPI核查失败 '+name)
            records.append({'file':'figures/'+name,'SHA256':sha256_file(p),'Pixel_Size':list(im.size),'DPI':list(im.info['dpi'])})
    def bars(tab,dim,levels,name,title):
        fig,aa=panels()
        for ax,t in zip(aa,targets):
            q=tab[(tab.Target==t)&(tab.Model_Role=='Best_ML')&(tab.Dimension==dim)].set_index('Level').reindex(levels);x=np.arange(len(levels));w=.25
            for j,(c,label) in enumerate([('RMSE','Best ML'),('lag1_RMSE','lag1'),('roll3_RMSE','roll3')]):ax.bar(x+(j-1)*w,q[c],w,label=label,color=colors[j])
            ax.set_xticks(x);ax.set_xticklabels([str(k)+'\nn='+str(int(v)) if pd.notna(v) else str(k) for k,v in zip(levels,q.N)],fontsize=8);ax.set_ylabel('RMSE (mg/L)');ax.set_title(SHORT[t]+' | '+title);ax.legend(frameon=False,fontsize=8)
        save(fig,name)
    bars(sub,'Seen_Operation',['Seen','Unseen'],'operation_generalization.png','Operation history')
    bars(sub,'Transition_7_Group',['Transition','Other_days'],'transition_period_performance.png','First 7 days vs other days')
    bars(sub,'Influent_Level',['Low','Middle','High'],'influent_level_performance.png','Training-tertile groups')
    bars(sub,'DO_Group',['Low_DO','Higher_DO'],'low_do_performance.png','DO subgroup (descriptive)')
    for space,labels,name in [('Op',['Exact','Neighbor','Low','Not-evaluable'],'operation_ad_distribution.png'),('Model',['In-AD','Out-of-AD','Not-evaluable'],'model_ad_distribution.png')]:
        fig,aa=panels()
        for ax,t in zip(aa,targets):
            q=best[best.Target==t];z=q.groupby(['Outer_Fold',space+'_Support_P95']).size().unstack(fill_value=0).reindex(index=range(1,6),columns=labels,fill_value=0);bottom=np.zeros(5)
            for j,c in enumerate(labels):ax.bar(range(1,6),z[c],bottom=bottom,label=c,color=colors[j]);bottom+=z[c].to_numpy()
            ax.set_title(SHORT[t]+' | '+space+' support');ax.set_ylabel('Test samples');ax.set_xlabel('Outer fold');ax.legend(frameon=False,fontsize=7)
        save(fig,name)
    fig,aa=panels()
    for ax,t in zip(aa,targets):
        q=best[best.Target==t];ax.scatter(q.Op_Distance_Ratio,q.Abs_Error,s=8,alpha=.45,label='Operation',color=colors[0]);ax.scatter(q.Model_Distance_Ratio,q.Abs_Error,s=8,alpha=.45,label='Model input',color=colors[2]);ax.axvline(1,ls='--',color='0.4');ax.set_xlabel('Distance / training P95');ax.set_ylabel('Absolute error (mg/L)');ax.set_title(SHORT[t]);ax.legend(frameon=False,fontsize=8)
    save(fig,'ad_distance_vs_error.png')
    fig,aa=panels();rt=tables['retention']
    for ax,t in zip(aa,targets):
        q=rt[(rt.Target==t)&(rt.Model_Role=='Best_ML')&(rt.Subset=='Retained')];all_rmse=rt[(rt.Target==t)&(rt.Model_Role=='Best_ML')&(rt.Subset=='All')].RMSE.iloc[0];ax.axhline(all_rmse,ls='--',color='0.5',label='All test records')
        for j,(space,g) in enumerate(q.groupby('Space')):
            g=g.sort_values('Retention_Rate');ax.plot(g.Retention_Rate*100,g.RMSE,'o-',label=space,color=colors[j]);
            for _,r in g.iterrows():
                if np.isfinite(r.RMSE):ax.annotate(r.Threshold,(100*r.Retention_Rate,r.RMSE),fontsize=7,xytext=(2,3),textcoords='offset points')
        ax.set_xlabel('Retained test samples (%)');ax.set_ylabel('RMSE (mg/L)');ax.set_title(SHORT[t]);ax.legend(frameon=False,fontsize=7)
    save(fig,'ad_retention_performance.png')
    fig,aa=panels();ex=tables['exceed']
    for ax,t in zip(aa,targets):
        q=ex[(ex.Target==t)&(ex.Space=='Full')].drop_duplicates(['Outer_Fold','Sample_ID','Variable']) if not ex.empty else ex
        if q.empty:ax.text(.5,.5,'No range exceedance',ha='center',va='center',transform=ax.transAxes)
        else:q.Variable.value_counts().sort_values().plot.barh(ax=ax,color=colors[0],fontsize=7)
        ax.set_title(SHORT[t]+' | unique sample-variable exceedances');ax.set_xlabel('Count')
    save(fig,'feature_range_exceedance.png')
    fig,aa=panels();cg=tables['concentration']
    for ax,t in zip(aa,targets):
        dim='TP_Concentration_Group' if t=='eff.TP' else 'Actual_Quantile_Group';q=cg[(cg.Target==t)&(cg.Model_Role=='Best_ML')&(cg.Dimension==dim)];x=np.arange(len(q));ax.bar(x,q.Bias,color=np.where(q.Bias>=0,colors[0],colors[2]));ax.axhline(0,color='0.5',lw=.7);ax.set_xticks(x);ax.set_xticklabels([f'{a}\nn={b}' for a,b in zip(q.Level,q.N)],fontsize=8);ax.set_ylabel('Bias (mg/L)');ax.set_title(SHORT[t]+' | observed concentration')
    save(fig,'concentration_bias.png')
    fig,aa=panels()
    for ax,t in zip(aa,targets):
        q=best[best.Target==t].sort_values(DAY);ax.plot(q[DATE],q.Residual,color=colors[0],lw=.75,marker='.',ms=2);ax.axhline(0,color='0.5',lw=.7)
        for _,g in q.groupby('Operation_Block_ID'):ax.axvline(g[DATE].min(),color='0.7',lw=.6,ls=':')
        ax.set_ylabel('Residual (mg/L)');ax.set_title(SHORT[t]);ax.tick_params(axis='x',rotation=25)
    save(fig,'residual_timeseries.png')
    for typ,name in [('scatter','observed_predicted_scatter.png'),('residual','residual_vs_concentration.png')]:
        fig,aa=panels()
        for ax,t in zip(aa,targets):
            q=best[best.Target==t];ax.scatter(q.Observed,q.Predicted if typ=='scatter' else q.Residual,s=8,alpha=.6,color=colors[0]);ax.set_xlabel('Observed (mg/L)');ax.set_ylabel('Predicted (mg/L)' if typ=='scatter' else 'Residual (mg/L)')
            if typ=='scatter':lo=min(q.Observed.min(),q.Predicted.min());hi=max(q.Observed.max(),q.Predicted.max());ax.plot([lo,hi],[lo,hi],'--',color='0.5')
            else:ax.axhline(0,color='0.5',ls='--')
            ax.set_title(SHORT[t]+' | outer Best ML')
        save(fig,name)
    fig,aa=panels();sm=tables['stage_metrics']
    for ax,t in zip(aa,targets):
        q=sm[(sm.Target==t)&(sm.Scope=='Stage')&(sm.Model_Role=='Selected_Predictor')] if not sm.empty else sm
        if q.empty:ax.text(.5,.5,'No evaluable stage',ha='center',va='center',transform=ax.transAxes)
        else:
            x=np.arange(len(q));ax.bar(x-.25,q.RMSE,.25,label='Selected',color=colors[0]);ax.bar(x,q.lag1_RMSE,.25,label='lag1',color=colors[1]);ax.bar(x+.25,q.roll3_RMSE,.25,label='roll3',color=colors[2]);ax.set_xticks(x);ax.set_xticklabels([f'{a}\n{b}' for a,b in zip(q.Level,q.N)],fontsize=7);ax.legend(frameon=False,fontsize=7)
        ax.set_ylabel('RMSE (mg/L)');ax.set_title(SHORT[t]+' | stage start (separate stream)')
    save(fig,'stage_validation_performance.png')
    return records

SHEETS=[('01_运行设置','config'),('02_外层模型核查','reproduce'),('03_逐样本泛化分析','generalization'),('04_训练工况参照','op_reference'),('05_进水分层阈值','influent_threshold'),('06_运行AD阈值','op_threshold'),('07_运行AD留一距离','op_loo'),('08_模型AD阈值','model_threshold'),('09_模型AD留一距离','model_loo'),('10_逐样本AD结果','ad_unique'),('11_变量范围越界','exceed'),('12_分组泛化性能','subgroups'),('13_AD分组性能','ad_groups'),('14_AD距离误差关系','distance_error'),('15_AD保留率评价','retention'),('16_替代特征空间AD','alt_ad'),('17_浓度分组误差','concentration'),('18_极端误差追踪','extremes'),('19_阶段验证窗口','stage_windows'),('20_阶段内层初筛分折','stage_initial_fold'),('21_阶段随机复核集成','stage_ensemble_review'),('22_阶段结构终选','stage_selected'),('23_阶段预测明细','stage_predictions'),('24_阶段性能汇总','stage_metrics'),('25_低DO训练核查','low_identity'),('26_低DO敏感性结果','low_summary'),('27_模型包清单','stage_packages'),('28_方法与结果核查','checks'),('29_阶段初筛汇总','stage_initial_summary'),('30_阶段随机入围','stage_shortlist'),('31_阶段种子评价','stage_seed_review'),('32_阶段全部角色选择','stage_roles'),('33_阶段历史基线评价','stage_baseline_inner'),('34_阶段实际固化角色','stage_role_map'),('35_阶段内层样本','stage_samples'),('36_阶段训练警告','stage_warnings'),('37_阶段最终成员拟合','stage_final_fit'),('38_阶段成员预测','stage_members'),('39_低DO配对预测','low_predictions'),('40_训练变量范围','ranges'),('41_实测浓度分位阈值','concentration_threshold'),('42_阶段拟合计数','stage_fit_counts')]

def _materialize(rows):return {k:pd.concat(v,ignore_index=True,sort=False) if v else pd.DataFrame() for k,v in rows.items()}

def _sheet_tables(tables):
    mapping=list(SHEETS);known={v for _,v in mapping};i=len(mapping)+1
    names={'stage_inner_windows':'阶段内层窗口','stage_imputation':'阶段插补统计','stage_imputation_summary':'阶段插补汇总','stage_imputation_detail':'阶段插补追踪','stage_scaler':'阶段标准化参数','stage_preprocess_summary':'阶段预处理汇总'}
    for k in sorted(set(tables)-known):
        mapping.append((f'{i:02d}_'+names.get(k,k)[:25],k));i+=1
    out=[]
    for name,key in mapping:
        d=tables.get(key,pd.DataFrame())
        if not len(d.columns):d=pd.DataFrame(columns=['No_Records'])
        # Excel最大行数预检；以完整表为单位保存，禁止静默截断。
        require(len(d)<1048576,'Excel超出行限制 '+name)
        # 避免Excel常量内存模式空尾行缺少物理单元格；所有有效记录须至少有一个值。
        require(not (len(d) and d.isna().all(axis=1).any()),'Excel空白数据行 '+name)
        out.append((name,d))
    return out

def verify_results(ctx,targets,stages,tables,audit,smoke):
    n=ctx['n'];g=tables['generalization'];p=tables['stage_predictions'];sub=tables['subgroups']
    for t in targets:
        q=g[g.Target==t];expect=sum(len(ctx['pre'].window_frames(ctx['data'][t],w)[1]) for w in ctx['outer_windows']);audit.check(t+' 外层角色覆盖',set(q.Model_Role)==set(ROLES) and len(q)==len(ROLES)*expect)
        for role,r in q.groupby('Model_Role'):
            m=n.calc_metrics(r.Observed,r.Predicted);k=sub[(sub.Target==t)&(sub.Model_Role==role)&(sub.Dimension=='All')].iloc[0];audit.check(t+' '+role+' pooled指标',close([m['RMSE'],m['MAE'],m['Bias']],[k.RMSE,k.MAE,k.Bias]))
        b=q[q.Model_Role=='Best_ML'];audit.check(t+' 工况支持覆盖',b.Op_Support_P95.isin(['Exact','Neighbor','Low','Not-evaluable']).all() and len(b)==expect)
        for role in ROLES:
            z=p[(p.Target==t)&(p.Model_Role==role)&(p.Stream=='Stage_start')];expected_ids=[]
            for w in stages:expected_ids.extend(ctx['pre'].window_frames(ctx['data'][t],w)[1][ID].tolist())
            audit.check(t+' '+role+' 阶段预测覆盖',z.sort_values(DAY).Sample_ID.tolist()==sorted(expected_ids) and (z.Calendar_Day>z.Train_End_Day).all())
    ret=tables['retention'];audit.check('保留/拒绝/不可评价数量',((ret.Total_N-ret.Rejected_N-ret.Not_evaluable_N)==np.round(ret.Total_N*ret.Retention_Rate)).all())
    low=tables['low_summary'];eq=low[low.Status=='Identical_Training_Sets'];audit.check('相同低DO训练集未重复拟合',not eq.Refit_Required.astype('boolean').fillna(False).any() and close(eq.Delta_RMSE,np.zeros(len(eq))) and close(eq.Delta_MAE,np.zeros(len(eq))))
    sw=tables['stage_windows'];audit.check('阶段全部正式完成',len(sw[sw.Stream=='Stage_start'])==len(targets)*len(stages) and sw[sw.Stream=='Stage_start'].Status.eq('SUCCESS').all())
    if not smoke:
        audit.check('正式阶段完整',len(stages)==9 and len(targets)==4 and len(p[p.Stream=='Stage_start'])==4*318*len(ROLES))
        audit.check('正式五折每目标340',all(len(g[(g.Target==t)&(g.Model_Role=='Best_ML')])==340 for t in targets))
    audit.check('全部输入读取期间未变',all(sha256_file(v)==ctx['hashes'][k] for k,v in ctx['paths'].items()))

def load_generalization_results(output_dir=OUTPUT_DIR,load_tables=True,verify_models=False):
    """后续07/09/11可读取正式06输出；不自动载入任何模型。"""
    d=Path(output_dir);m=read_json(d/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Interface_Version']==INTERFACE_VERSION and m['Readback_Verified'],'06不是正式成功结果');require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'],'06文件指纹不匹配');require(sha256_file(Path(__file__))==m['Fingerprints']['Generalization_Script_SHA256'],'06代码已修改')
    if verify_models:
        for r in m['Model_Packages']:require(sha256_file(d/r['File'])==r['SHA256'],'06模型包指纹不匹配')
    if not load_tables:return m
    names=['03_逐样本泛化分析','08_模型AD阈值','10_逐样本AD结果','12_分组泛化性能','13_AD分组性能','23_阶段预测明细','24_阶段性能汇总','26_低DO敏感性结果'];return pd.read_excel(d/WORKBOOK,sheet_name=names,engine='openpyxl'),m

def load_stage_package(target,unit_id,output_dir=OUTPUT_DIR,stream='Stage_start',manifest=None):
    """仅从已验收的06可信模型包加载；阶段模型不可替代03外层模型。"""
    d=Path(output_dir);m=manifest if manifest is not None else load_generalization_results(d,load_tables=False)
    require(m['Run_Status']=='SUCCESS','06未正式完成');records=[r for r in m['Model_Packages'] if r['Target']==target and r['Unit_ID']==unit_id and r['Stream']==stream];require(len(records)==1,'阶段模型包身份不唯一或缺失');r=records[0];p=d/r['File'];require(sha256_file(p)==r['SHA256'],'阶段模型包指纹不符');b=joblib.load(p);require(b['Target']==target and b['Unit_ID']==unit_id and b['Stream']==stream and b['Fingerprints']==m['Fingerprints'] and fingerprint(b['Role_Mapping'])==r['Selection_Fingerprint']==b['Selection_Fingerprint'],'阶段模型包内部身份不符');return b

def run(args):
    begin=time.perf_counter();versions=check_dependencies();root=Path(args.root).resolve();out=root/'outputs'/('06_generalization_ad_smoke' if args.smoke_test else '06_generalization_ad');out.mkdir(parents=True,exist_ok=True);audit=Audit();self_tests(audit)
    LOG.info('[1/6] 核查01—05正式输入及03原始模型包');ctx=load_project_context(root,audit);verify_outer_files(ctx,audit,versions);pre,n=ctx['pre'],ctx['n'];targets=TARGETS[:1] if args.smoke_test else TARGETS;grid=n.build_parameter_grid(args.smoke_test);stages=build_stage_windows(ctx['base']);audit.check('真实阶段起点数量与窗口',[(w['Train_End'],w['Test_End']) for w in stages]==[(370,393),(393,452),(452,472),(472,540),(540,652),(652,659),(659,666),(666,667),(667,696)])
    if args.smoke_test:stages=stages[:1]
    config={'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'SMOKE_TEST' if args.smoke_test else 'FORMAL','Targets':targets,'Calendar_Days':ctx['days'],'Outer_Windows':ctx['outer_windows'],'Stage_Windows':stages,'Parameter_Grid':grid,'Feature_Groups':ctx['pm']['Feature_Groups'],'Random_Seeds':n.SEEDS,'Shortlist_N':n.SHORTLIST_N,'Baseline_Tolerance':n.BASELINE_TOLERANCE,'RMSE_Tie_Tolerance':n.TOL,'Preprocessing_Strategy':'linear_median','Operation_AD':'8-decimal unique operation vectors; scale unique vectors; LOO 1NN P95, P90/max; constant novelty separate; <5 or P95<=0 not evaluable','Feature_AD':'actual training-preprocessed scaled unique vectors; LOO mean 5NN P95, P90/P99; <=5 or P95<=0 not evaluable','Range_Tolerance':RANGE_TOL,'Model_AD_Roles':AD_ROLES,'Prediction_Roles':ROLES,'Subgroup_Min_N':10,'DO_Cutoff':2.,'Transition_Main_Days':7,'Transition_Sensitivity_Days':[3,14],'Influent_Quantiles':[1/3,2/3],'Observed_Quantiles':[.25,.5,.75],'Min_Stage_History_Days':348,'Stage_Inner_Predictions_Saved':False,'Stage_Search':'independent 03 full grid; pre-stage prefix only; fixed model during stage','Low_DO_Sensitivity':'only low-DO label rows and inner validation; retain measured history; skip identical sets; no equivalence claim','AD_Threshold_Uses_Test':False,'Full_Data_05_Model_Used':False,'Coverage_Definition':'prediction retention fraction, not prediction interval coverage; interval coverage deferred to 07','Stage_Outer_Overlap':'separate streams, never pool together','History_Assumption':'earlier date observations assumed available; actual lab release time unknown','Figures_Enabled':not args.no_figures,'Figure_Format':'png','Figure_DPI':DPI,'Figure_Background':'white','Resume_Unit':'complete target-stage only with matching hashes','Thread_Limit_Per_Fit':1}
    signature={**ctx['hashes'],'Generalization_Script_SHA256':sha256_file(Path(__file__)),'Config_Fingerprint':fingerprint(config),'Dependency_Versions':versions};rows=defaultdict(list);counts=[0,0,0];resumed=0
    with tempfile.TemporaryDirectory(prefix='.run_',dir=out) as tmp:
        stage=Path(tmp);(stage/'models').mkdir();LOG.info('[2/6] 复现03外层预测、工况AD、模型AD及替代空间');full,alt=build_generalization_table(ctx,targets,rows,audit)
        LOG.info('[3/6] 分组误差、适用域警示能力及极端误差诊断');full,concentration,ct,ext=diagnose_extreme_errors(n,full);add_rows(rows,'generalization',full);add_rows(rows,'alt_ad',alt);add_rows(rows,'subgroups',summarize_subgroup_metrics(n,full));add_rows(rows,'ad_groups',summarize_ad(n,full));add_rows(rows,'distance_error',analyze_error_distance(full));add_rows(rows,'retention',evaluate_ad_retention(n,full));add_rows(rows,'concentration',concentration);add_rows(rows,'concentration_threshold',ct);add_rows(rows,'extremes',ext)
        LOG.info('[4/6] 阶段起点独立内层搜索（%d目标 × %d阶段）；并行 %d',len(targets),len(stages),args.jobs)
        with threadpool_limits(limits=1),parallel_backend('loky',inner_max_num_threads=1):
            with Parallel(n_jobs=args.jobs,batch_size='auto',pre_dispatch='2*n_jobs') as parallel:
                for t in targets:
                    for w in stages:
                        LOG.info('%s %s 训练截至第%d天；测试 %d—%d',t,w['Stage_ID'],w['Train_End'],w['Test_Start'],w['Test_End']);c,rr=run_unit(ctx,t,w,grid,parallel,signature,stage,out,args.resume,audit,rows);counts=[a+b for a,b in zip(counts,c)];resumed+=int(rr)
                LOG.info('[5/6] 低DO训练敏感性；相同训练集不重复搜索');c,rr=run_low_do_sensitivity(ctx,targets,full,grid,parallel,signature,stage,out,args.resume,audit,rows);counts=[a+b for a,b in zip(counts,c)];resumed+=rr
        tables=_materialize(rows);del rows;tables['stage_metrics']=stage_metrics(n,tables['stage_predictions']);lp=low_pooled_metrics(n,tables.get('low_predictions',pd.DataFrame()));tables['low_summary']=pd.concat([tables['low_summary'],lp],ignore_index=True,sort=False)
        # Pooled rows inherit the all-identical status; fold-only refit flag not applicable.
        verify_results(ctx,targets,stages,tables,audit,args.smoke_test)
        records=tables['stage_packages'].to_dict('records');audit.check('模型包输出指纹',all(sha256_file(stage/r['File'])==r['SHA256'] for r in records))
        tables['config']=pd.DataFrame([{'Key':k,'Value':jsonstr(v) if isinstance(v,(list,dict)) else v} for k,v in config.items() if k!='Parameter_Grid']+[{'Key':k,'Value':str(v)} for k,v in signature.items() if k!='Dependency_Versions']);tables['parameter_grid']=pd.DataFrame([{'Algorithm':a,'Candidate_ID':r['Candidate_ID'],'Params_JSON':jsonstr(r['Params'])} for a,items in grid.items() for r in items]);tables['checks']=pd.DataFrame(audit.rows)
        # Excel设置表不写入完整网格JSON（超过单元格长度）；完整网格独立表及清单中保存。
        figs=draw_figures(stage/'figures',tables,targets) if not args.no_figures else []
        LOG.info('[6/6] 写出Excel及读回验证');sheet_tables=_sheet_tables(tables);book=stage/WORKBOOK;n._write_workbook(book,sheet_tables);ctx['freeze'].verify_excel(book,sheet_tables)
        manifest={'Run_Status':'SMOKE_TEST' if args.smoke_test else 'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':utcnow(),'Config':config,'Config_Fingerprint':fingerprint(config),'Fingerprints':signature,'Input_Paths':{k:str(v) for k,v in ctx['paths'].items()},'Workbook_SHA256':sha256_file(book),'Output_Workbook':str(out/WORKBOOK),'Outer_Sample_Counts':{t:int(len(full[(full.Target==t)&(full.Model_Role=='Best_ML')])) for t in targets},'Stage_Sample_Counts':{t:int(len(tables['stage_predictions'][(tables['stage_predictions'].Target==t)&(tables['stage_predictions'].Stream=='Stage_start')&(tables['stage_predictions'].Model_Role=='Best_ML')])) for t in targets},'Initial_Fit_Count':counts[0],'Extra_Seed_Fit_Count':counts[1],'Final_Estimator_Fit_Count':counts[2],'Actual_Fit_Count':sum(counts),'Planned_Formal_Stage_Inner_Fits':171720,'Identical_Low_DO_Fold_Count':int(((tables['low_summary'].Outer_Fold>0)&tables['low_summary'].Status.eq('Identical_Training_Sets')).sum()),'Outer_Model_Refit_Count':0,'Model_Packages':records,'Worksheet_Rows':{name:len(d) for name,d in sheet_tables},'Check_Count':len(audit.rows),'Readback_Verified':True,'Readback_Scope':'headers and dimensions all sheets; all small sheets and endpoints/counts of large sheets; statistical and model reproduction checks before output','Dependency_Versions':versions,'Figures':figs,'Elapsed_Seconds':time.perf_counter()-begin,'Resume_Enabled':args.resume,'Resumed_Units':resumed,'Parallel_Jobs':args.jobs}
        (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        # 清单最后发布，失败不发布新SUCCESS；不清理其他历史文件。
        for rel in [WORKBOOK]+[r['File'] for r in records]+[r['file'] for r in figs]+[MANIFEST]:
            p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,p)
    LOG.info('完成 %s；拟合%d次；核查%d项；%s',manifest['Run_Status'],sum(counts),len(audit.rows),out);return manifest

def main():
    import multiprocessing
    multiprocessing.freeze_support();p=argparse.ArgumentParser(description='06 跨工况泛化与适用域');p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1));p.add_argument('--resume',action='store_true');p.add_argument('--no-figures',action='store_true');p.add_argument('--smoke-test',action='store_true');args=p.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout,force=True)
    try:require(args.jobs>=1,'--jobs必须为正整数');run(args)
    except Exception:LOG.exception('06运行失败，不发布新的SUCCESS清单');sys.exit(1)

if __name__=='__main__':main()
