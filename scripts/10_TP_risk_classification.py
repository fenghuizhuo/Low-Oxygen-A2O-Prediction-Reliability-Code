# -*- coding: utf-8 -*-
"""10 | TP exceedance classification and chronological probability calibration.
Python >=3.8. Run from the original project environment:
  python scripts/10_TP_risk_classification.py --jobs 4
  python scripts/10_TP_risk_classification.py --self-test
  python scripts/10_TP_risk_classification.py --smoke-test --detail-format csv.gz
  python scripts/10_TP_risk_classification.py --resume
Formal outputs use Parquet; smoke outputs are isolated and NEVER accepted by 11.
No upstream files are modified. No regression refits, no test-based tuning, no causal
or deployment claims. All joblib files must be trusted project-local files.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse
import hashlib
import importlib
import json
import logging
import math
import platform
import shutil
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from functools import cmp_to_key
from itertools import product
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.exceptions import ConvergenceWarning

VERSION='A2O_10_TP_risk_classification_v1.0.0'
INTERFACE_VERSION='A2O_TP_risk_classification_interface_v1'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'10_TP_risk_classification'
WORKBOOK='A2O_TP超限风险分类分析结果.xlsx'
MANIFEST='TP_risk_classification_manifest.json'
TARGET='eff.TP'; REF=.5
ID,DATE,DAY='样本序号','Date','Calendar_Day'
GROUPS=['F0','F1','F2','F3','H-only']; SINGLE='Inf.TP-only'
ALGORITHMS=['LogisticRegression','SVC','XGBoostClassifier']
SEEDS=[20261629,20268539,20276021,20283623,20291633]
REG='regression_threshold'; MAIN='main_classification'; PROB='calibrated_classification'
BEST='Best_Direct_Classifier'; SINGLE_ROLE='Inf.TP_only_Logistic'
BLOCKS=[7,14,28]; REPEATS=2000; SEED=20260620
TIE=1e-10; EPS=1e-6; MIN_CAL=30; MIN_CLASS=5; RECALL_TARGET=.90
THRESHOLDS=np.arange(1,20)/20.; DPI=600
TIME_STATUS='Unverified_date_only'; DEPLOYMENT_STATUS='Not_verified'
LOG=logging.getLogger('A2O.10')
KEY=['Outer_Fold','Sample_ID','Date','Calendar_Day']
META=['Stream_ID','Model_Role','Model_ID','Feature_Group','Algorithm','Candidate_ID','Outer_Fold']
RATE_METRICS=['Recall','FNR','Specificity','FPR','Precision','NPV','F1','Balanced_Accuracy','Accuracy']
BOOT_METRICS=['Recall','Specificity','Balanced_Accuracy','Precision','FNR','FPR','NPV','F1','Accuracy','ROC_AUC','AP','Brier_Score','Log_Loss']
LOWER_BETTER={'FNR','FPR','Brier_Score','Log_Loss'}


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
def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=tol,atol=tol,equal_nan=True))


class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append(dict(Check=name,Status='PASS' if bool(ok) else 'FAIL',Detail=str(detail)))
        require(ok,name+': '+str(detail))


def add(rows,key,d,**meta):
    d=d.copy() if isinstance(d,pd.DataFrame) else pd.DataFrame(d)
    for k,v in meta.items():d[k]=v
    if len(d):rows[key].append(d)


def collect(rows):return {k:pd.concat(v,ignore_index=True,sort=False) for k,v in rows.items() if v}


def check_dependencies(fmt):
    pkgs={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','statsmodels':'statsmodels','Pillow':'PIL'}
    if fmt=='parquet':pkgs['pyarrow']='pyarrow'
    out={'Python':platform.python_version()};bad=[]
    for p,m in pkgs.items():
        try:importlib.import_module(m);out[p]=version(p)
        except Exception as e:bad.append(p+': '+str(e))
    require(not bad,'依赖不可用；请保留原项目环境，不盲目升级：\n'+'\n'.join(bad)+'\n当前解释器 '+sys.executable)
    return out


def load_project_context(root,audit,versions,strict_environment=True):
    """Reuse 07's 01--06 lineage gate. 07--09 are integrity gates only.
    No upstream joblib deserialization and no use of SHAP/PDP/PI for selection.
    """
    root=Path(root).resolve();sys.path.insert(0,str(root/'scripts'))
    um=importlib.import_module('07_prediction_uncertainty')
    require(Path(um.__file__).resolve()==root/'scripts'/'07_prediction_uncertainty.py','07模块路径错误')
    require(um.INTERFACE_VERSION=='A2O_prediction_uncertainty_interface_v2','07接口版本错误')
    ctx=um.load_project_context(root,audit);ctx['um_module']=um
    stages=[('07_prediction_uncertainty','Prediction_Uncertainty','A2O_预测不确定性与预测区间分析结果.xlsx','prediction_uncertainty_manifest.json','A2O_prediction_uncertainty_interface_v2'),
            ('08_model_interpretation','Model_Interpretation','A2O_模型解释与特征贡献稳定性分析结果.xlsx','model_interpretation_manifest.json','A2O_model_interpretation_interface_v2'),
            ('09_conditional_response','Conditional_Response','A2O_条件响应分析结果.xlsx','conditional_response_manifest.json','A2O_conditional_response_interface_v2')]
    for directory,prefix,book,mname,iface in stages:
        d=root/'outputs'/directory
        paths={prefix+'_Script_SHA256':root/'scripts'/(directory+'.py'),prefix+'_Workbook_SHA256':d/book,prefix+'_Manifest_SHA256':d/mname}
        hashes={k:sha256_file(p) for k,p in paths.items()};m=read_json(d/mname)
        audit.check(directory+' 正式接口',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Interface_Version']==iface and m['Config']['Mode']=='FORMAL')
        audit.check(directory+' 自身指纹',fingerprint(m['Config'])==m['Config_Fingerprint'] and m['Workbook_SHA256']==hashes[prefix+'_Workbook_SHA256'] and m['Fingerprints'][prefix+'_Script_SHA256']==hashes[prefix+'_Script_SHA256'])
        # 09 records 08 detail hashes and inherited model hashes, not its own workbook hash.
        for k,v in ctx['hashes'].items():audit.check(directory+' 血缘 '+k,m['Fingerprints'].get(k)==v)
        for k,r in m.get('Detail_Files',{}).items():
            p=d/r['File'];h=sha256_file(p);audit.check(directory+' 明细 '+k,h==r['SHA256']);key=('08_Detail_' if directory.startswith('08') else '09_Detail_')+k;paths[key]=p;hashes[key]=h
        ctx['paths'].update(paths);ctx['hashes'].update(hashes)
        ctx[directory+'_manifest']=m
        # 08/09 also record frozen upstream model bytes. Check manifest identities, not load them.
        if directory.startswith('08'):
            for pfx,records in [('Outer_Model_',ctx['nm']['Model_Packages']),('Full_Model_',ctx['fm']['Model_Packages'])]:
                for r in records:
                    short={'eff.TP':'TP','eff.TN':'TN','eff.NH4+-N':'NH4','eff.COD':'COD'}[r['Target']]
                    k=pfx+short+('_'+str(r['Outer_Fold']) if pfx=='Outer_Model_' else '')
                    audit.check('08 冻结模型记录 '+k,m['Fingerprints'].get(k)==r['SHA256'])
                    ctx['hashes'][k]=r['SHA256']  # manifest-only identity; not actually loaded in 10
    for k in ['Python','numpy','pandas','scipy','scikit-learn','xgboost','joblib']:
        # Formal runs should preserve the environment used to compute the original preprocessor/AD.
        old=ctx['nm']['Dependency_Versions'].get(k)
        if old is not None:
            if strict_environment:audit.check('原环境 '+k,versions[k]==old,(versions[k],old))
            elif versions[k]!=old:LOG.warning('SMOKE环境差异 %s: %s != %s',k,versions[k],old)
    audit.check('03种子与10一致',ctx['n'].SEEDS==SEEDS)
    audit.check('07校准窗口一致',um.make_calibration_windows(ctx['days'],ctx['outer_windows'])==ctx['07_prediction_uncertainty_manifest']['Config']['Calibration_Windows'])
    return ctx


def build_tp_labels(frame):
    d=frame.copy().sort_values(DAY).reset_index(drop=True);y=d[TARGET].to_numpy(float)
    require(np.isfinite(y).all() and (y>0).all(),'TP标签无效')
    require(not d[ID].duplicated().any() and not d[DAY].duplicated().any() and not d[DATE].duplicated().any(),'样本身份重复')
    require(np.all(np.diff(d[DAY])>0),'日历顺序无效')
    d['Actual_Exceedance']=(y>REF).astype(np.int8)
    if TARGET+'_Exceedance' in d:require(np.array_equal(d['Actual_Exceedance'],d[TARGET+'_Exceedance']),'02标签不一致')
    for i in (1,2,3):require((d['Lag%d_Source_ID'%i]<d[ID]).all() and (pd.to_datetime(d['Lag%d_Source_Date'%i])<pd.to_datetime(d[DATE])).all(),'历史来源不是过去')
    return d


def labels(frame):return frame['Actual_Exceedance'].to_numpy(dtype=np.int8)
def identity_hash(frame):return fingerprint([[int(i),pd.Timestamp(d).date().isoformat(),int(k)] for i,d,k in frame[[ID,DATE,DAY]].itertuples(index=False,name=None)])


def build_classifier_grid(smoke=False):
    spaces={ALGORITHMS[0]:dict(C=[.01,.1,1,10,100],class_weight=[None,'balanced']),
            ALGORITHMS[1]:dict(C=[.3,1,3,10,30],gamma=['scale',.01,.1],class_weight=[None,'balanced']),
            ALGORITHMS[2]:dict(n_estimators=[100,200],max_depth=[2,3],learning_rate=[.03,.10],scale_pos_weight_mode=['Unweighted','Train_Class_Ratio'])}
    fixed={ALGORITHMS[0]:dict(penalty='l2',solver='lbfgs',max_iter=5000),ALGORITHMS[1]:dict(kernel='rbf',probability=False),ALGORITHMS[2]:dict(subsample=.8,colsample_bytree=.8,reg_lambda=1.,objective='binary:logistic',eval_metric='logloss',n_jobs=1,verbosity=0,tree_method='hist')}
    out={a:[dict(Algorithm=a,Candidate_ID=a+'_%03d'%i,Params={**dict(zip(s,v)),**fixed[a]}) for i,v in enumerate(product(*s.values()),1)] for a,s in spaces.items()}
    require([len(out[a]) for a in ALGORITHMS]==[10,30,16],'参数网格错误')
    return {a:v[:1] for a,v in out.items()} if smoke else out


def structures():return [(g,a) for g in GROUPS for a in ALGORITHMS]+[(SINGLE,ALGORITHMS[0])]


def build_classifier(candidate,y,seed=None):
    a=candidate['Algorithm'];p=dict(candidate['Params']);require(len(np.unique(y))==2,'训练单类别')
    if a==ALGORITHMS[0]:return LogisticRegression(**p),None
    if a==ALGORITHMS[1]:return SVC(**p),None
    require(a==ALGORITHMS[2] and seed in SEEDS,'XGB算法/种子错误')
    from xgboost import XGBClassifier
    mode=p.pop('scale_pos_weight_mode');require(mode in ('Unweighted','Train_Class_Ratio'),'类别权重策略错误')
    weight=float(np.sum(y==0)/np.sum(y==1)) if mode=='Train_Class_Ratio' else 1.
    return XGBClassifier(**p,scale_pos_weight=weight,random_state=int(seed)),weight


def _predict_estimator(est,a,x):
    require(np.array_equal(est.classes_,[0,1]),'类别顺序错误')
    if a=='SVC':p=np.asarray(est.decision_function(x),float).reshape(-1)
    else:p=np.asarray(est.predict_proba(x),float)[:,1];require(((p>=0)&(p<=1)).all(),'概率越界')
    require(len(p)==len(x) and np.isfinite(p).all(),'预测无效');return p


def _fit(candidate,seed,x,y,xv):
    """Worker returns a score, fit/warning status. Degenerate training is explicit."""
    a=candidate['Algorithm'];y=np.asarray(y,dtype=np.int8)
    if len(np.unique(y))==1:
        v=float(y[0]);s=v if a!='SVC' else 2*v-1
        return dict(Score=np.full(len(xv),s),Status='Single_class_constant',Warnings='',Actual_Weight=None,Fit_Attempt=0,Estimator=None)
    try:
        with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always');est,weight=build_classifier(candidate,y,seed);est.fit(x,y);s=_predict_estimator(est,a,xv)
        return dict(Score=s,Status='SUCCESS',Warnings=' | '.join(type(w.message).__name__+': '+str(w.message) for w in ws),Actual_Weight=weight,Fit_Attempt=1,Estimator=est)
    except Exception as e:
        return dict(Score=np.full(len(xv),np.nan),Status='FAILED',Warnings=type(e).__name__+': '+str(e),Actual_Weight=None,Fit_Attempt=1,Estimator=None)


def _inner_worker(candidate,seed,arrays):
    out=[]
    for x,y,xv in arrays:
        r=_fit(candidate,seed,x,y,xv);r.pop('Estimator');out.append(r)
    return out


def _native(score,algorithm):
    s=np.asarray(score,float);thr=0. if algorithm=='SVC' else .5
    return np.where(np.isfinite(s),(s>=thr).astype(float),np.nan)


def _safe_div(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));out=np.full(a.shape,np.nan);np.divide(a,b,out=out,where=b!=0);return out


def _counts_metrics(tn,fp,fn,tp):
    recall=_safe_div(tp,tp+fn);spec=_safe_div(tn,tn+fp)
    return dict(Recall=recall,FNR=_safe_div(fn,tp+fn),Specificity=spec,FPR=_safe_div(fp,tn+fp),Precision=_safe_div(tp,tp+fp),NPV=_safe_div(tn,tn+fn),F1=_safe_div(2*tp,2*tp+fp+fn),Balanced_Accuracy=(recall+spec)/2,Accuracy=_safe_div(tp+tn,tp+tn+fp+fn))


def calculate_classification_metrics(y,pred,score=None,probability=None):
    y=np.asarray(y,float);p=np.asarray(pred,float);s=np.full(len(y),np.nan) if score is None else np.asarray(score,float);q=np.full(len(y),np.nan) if probability is None else np.asarray(probability,float)
    require(y.ndim==1 and y.shape==p.shape==s.shape==q.shape and np.isin(y[np.isfinite(y)],[0,1]).all(),'分类指标输入错误')
    valid=np.isfinite(y)&np.isfinite(p);require(np.isin(p[valid],[0,1]).all(),'分类输出非法')
    tn=int(np.sum(valid&(y==0)&(p==0)));fp=int(np.sum(valid&(y==0)&(p==1)));fn=int(np.sum(valid&(y==1)&(p==0)));tp=int(np.sum(valid&(y==1)&(p==1)))
    vs=np.isfinite(y)&np.isfinite(s);vp=np.isfinite(y)&np.isfinite(q);require(((q[vp]>=0)&(q[vp]<=1)).all(),'概率非法')
    both=len(np.unique(y[vs]))==2
    # AP is deliberately NA for single-class windows, per protocol.
    auc=float(roc_auc_score(y[vs],s[vs])) if both else np.nan;ap=float(average_precision_score(y[vs],s[vs])) if both else np.nan
    yy=y[vp];qq=q[vp];clip=np.clip(qq,EPS,1-EPS)
    n=int(np.isfinite(y).sum());return dict(N=n,Valid_Class_N=int(valid.sum()),Valid_Score_N=int(vs.sum()),Valid_Probability_N=int(vp.sum()),Class_Coverage=float(valid.sum()/n) if n else np.nan,Probability_Coverage=float(vp.sum()/n) if n else np.nan,Actual_Positive_N=int((y==1).sum()),Actual_Negative_N=int((y==0).sum()),Actual_Prevalence=float(np.nanmean(y)) if n else np.nan,Score_Prevalence=float(np.mean(y[vs])) if vs.any() else np.nan,TN_cls=tn,FP=fp,FN=fn,TP_cls=tp,**{k:float(v) for k,v in _counts_metrics(tn,fp,fn,tp).items()},ROC_AUC=auc,AP=ap,Brier_Score=float(np.mean((qq-yy)**2)) if len(yy) else np.nan,Log_Loss=float(np.mean(-yy*np.log(clip)-(1-yy)*np.log1p(-clip))) if len(yy) else np.nan,Mean_Probability=float(np.mean(qq)) if len(qq) else np.nan,Probability_Prevalence=float(np.mean(yy)) if len(yy) else np.nan,Probability_Bias=float(np.mean(qq-yy)) if len(yy) else np.nan)


def rank_candidates(rows):
    def cmp(a,b):
        for k in ('Weighted_AUC','Weighted_AP'):
            if abs(a[k]-b[k])>TIE:return -1 if a[k]>b[k] else 1
        ka=(a['Feature_N'],a['Candidate_ID'],a['Feature_Group'],a['Algorithm']);kb=(b['Feature_N'],b['Candidate_ID'],b['Feature_Group'],b['Algorithm'])
        return (ka>kb)-(ka<kb)
    return sorted([r for r in rows if r['Eligible']],key=cmp_to_key(cmp))


def summarize_candidate(c,g,pn,results,ys):
    rows=[]
    for r,y in zip(results,ys):
        score=r['Score'];p=_native(score,c['Algorithm']);prob=score if c['Algorithm']!='SVC' else None
        m=calculate_classification_metrics(y,p,score,prob);m['Fit_Status']=r['Status'];rows.append(m)
    good=[m for m in rows if m['Fit_Status']=='SUCCESS' and np.isfinite(m['ROC_AUC']) and np.isfinite(m['AP'])]
    n=sum(m['Valid_Score_N'] for m in good);eligible=len(good)>=2 and all(r['Status']!='FAILED' for r in results)
    return dict(Feature_Group=g,Algorithm=c['Algorithm'],Candidate_ID=c['Candidate_ID'],Params_JSON=jsonstr(c['Params']),Feature_N=pn,Eligible=eligible,Evaluable_Folds=len(good),Evaluable_N=n,Weighted_AUC=sum(m['ROC_AUC']*m['Valid_Score_N'] for m in good)/n if n else np.nan,Weighted_AP=sum(m['AP']*m['Valid_Score_N'] for m in good)/n if n else np.nan),rows


def frame_identity(frame):
    return pd.DataFrame({'Sample_ID':frame[ID].astype(np.int64).to_numpy(),DATE:pd.to_datetime(frame[DATE]).to_numpy(),DAY:frame[DAY].astype(np.int64).to_numpy(),'Observed':frame[TARGET].to_numpy(float),'Actual_Exceedance':labels(frame)})


def record_preprocessor(rows,state,stream,fold,inner,train,va,pre):
    sc=state['scaler'];base=dict(Stream_ID=stream,Outer_Fold=fold,Inner_Fold=inner,Feature_Group=state['feature_group'],Training_Sample_Hash=identity_hash(train))
    add(rows,'preprocessing',pd.DataFrame({'Feature':state['feature_columns'],'Mean':sc.mean_,'Variance':sc.var_,'Scale':sc.scale_,'Training_Median':[state['medians'].get(c,np.nan) for c in state['feature_columns']]}),**base)
    for role,d in [('Train',train),('Validation_or_inference',va)]:
        z=pre.transform_split_data(d,state,training=role=='Train')
        add(rows,'imputation',z['imputation_summary'],**base,Data_Role=role)
        add(rows,'imputation_detail',z['audit'],**base,Data_Role=role)


def run_inner_classification_search(pre,frame,days,train_end,stream,fold,grid,jobs,rows,audit):
    prefix=frame[frame[DAY]<=train_end].copy().reset_index(drop=True);windows=pre.make_time_windows(days,train_end)
    splits=[pre.window_frames(prefix,w) for w in windows];ys=[labels(v) for _,v in splits];details=[];chosen=[];initial_count=extra_count=0
    for w,(tr,va) in zip(windows,splits):
        require(len(tr)>0 and len(va)>0 and tr[DAY].max()<va[DAY].min()<=train_end,'非法内层划分')
        add(rows,'windows',[dict(Stream_ID=stream,Outer_Fold=fold,Inner_Fold=w['Fold'],Scope='Inner',**{k:v for k,v in w.items() if k!='Fold'})])
        for part,d in [('Inner_Train',tr),('Inner_Validation',va)]:add(rows,'classes',[class_record(d,stream,fold,w['Fold'],part)])
    # Cache preprocessing once per group, reused by all algorithms/candidates.
    with Parallel(n_jobs=jobs,backend='loky') as pool:
        for g in GROUPS+[SINGLE]:
            arrays=[];pn=len(pre.get_feature_columns(TARGET,g))
            for w,(tr,va) in zip(windows,splits):
                st=pre.fit_split_preprocessor(tr,TARGET,g);zt=pre.transform_split_data(tr,st,training=True);zv=pre.transform_split_data(va,st)
                arrays.append((zt['X'].to_numpy(float),labels(tr),zv['X'].to_numpy(float)))
                record_preprocessor(rows,st,stream,fold,w['Fold'],tr,va,pre)
            for a in ([ALGORITHMS[0]] if g==SINGLE else ALGORITHMS):
                LOG.info('%s fold=%s %s %s inner grid=%s',stream,fold,g,a,len(grid[a]))
                candidates=grid[a];seed=SEEDS[0] if a==ALGORITHMS[2] else None
                initial=pool(delayed(_inner_worker)(c,seed,arrays) for c in candidates)
                sr=[];by_id={c['Candidate_ID']:(c,r) for c,r in zip(candidates,initial)}
                def emit(c,r,stage,member_seed):
                    nonlocal initial_count,extra_count
                    count=sum(x['Fit_Attempt'] for x in r)
                    if stage=='Initial':initial_count+=count
                    elif stage=='Extra_seed':extra_count+=count
                    summary,metrics=summarize_candidate(c,g,pn,r,ys)
                    mm=dict(Stream_ID=stream,Outer_Fold=fold,Feature_Group=g,Algorithm=a,Candidate_ID=c['Candidate_ID'],Stage=stage,Seed=str(member_seed),Feature_N=pn)
                    for w,(_,va),rr,m in zip(windows,splits,r,metrics):
                        add(rows,'inner_fold',[{**mm,**m,'Inner_Fold':w['Fold'],'Actual_Weight':rr['Actual_Weight'],'Fit_Attempt':rr['Fit_Attempt']}])
                        if rr['Warnings'] or rr['Status']!='SUCCESS':add(rows,'warnings',[{**mm,'Inner_Fold':w['Fold'],'Status':rr['Status'],'Warning':rr['Warnings']}])
                        d=frame_identity(va);d['Raw_Risk_Score']=rr['Score'];d['Predicted_Exceedance']=_native(rr['Score'],a);d['Fit_Status']=rr['Status'];d['Inner_Fold']=w['Fold']
                        for k,v in mm.items():d[k]=v
                        details.append(d)
                    add(rows,'inner_summary',[{**mm,**summary}]);return summary
                for c,r in zip(candidates,initial):sr.append(emit(c,r,'Initial',seed))
                if a==ALGORITHMS[2]:
                    top=rank_candidates(sr)[:3];final=[]
                    for rank,rr in enumerate(top,1):
                        c,first=by_id[rr['Candidate_ID']];add(rows,'shortlist',[{**rr,'Stream_ID':stream,'Outer_Fold':fold,'Initial_Rank':rank}])
                        extra=pool(delayed(_inner_worker)(c,s,arrays) for s in SEEDS[1:])
                        for s,r in zip(SEEDS[1:],extra):emit(c,r,'Extra_seed',s)
                        members=[first]+extra;ens=[]
                        for i in range(len(splits)):
                            rs=[v[i] for v in members];status='FAILED' if any(x['Status']=='FAILED' for x in rs) else ('Single_class_constant' if any(x['Status']!='SUCCESS' for x in rs) else 'SUCCESS')
                            ens.append(dict(Score=np.mean(np.stack([x['Score'] for x in rs]),axis=0),Status=status,Warnings='',Actual_Weight=rs[0]['Actual_Weight'],Fit_Attempt=0))
                        final.append(emit(c,ens,'Five_seed_ensemble','ensemble'))
                else:final=sr
                ranked=rank_candidates(final)
                # Single-class entire outer training: explicit fallback, never a ranked ML win.
                if not ranked and len(np.unique(labels(prefix)))==1:
                    selection={**final[0], 'Selection_Status':'Single_class_constant'} if final else dict(Feature_Group=g,Algorithm=a,Candidate_ID=candidates[0]['Candidate_ID'],Params_JSON=jsonstr(candidates[0]['Params']),Feature_N=pn,Eligible=False,Evaluable_Folds=0,Evaluable_N=0,Weighted_AUC=np.nan,Weighted_AP=np.nan,Selection_Status='Single_class_constant')
                else:
                    require(len(ranked)>0,f'无可排名配置 {stream}/{fold}/{g}/{a}；检查候选失败，不静默删除结构')
                    selection={**ranked[0],'Selection_Status':'SUCCESS'}
                selection.update(Stream_ID=stream,Outer_Fold=fold);chosen.append(selection)
    audit.check(f'{stream}/{fold} 16个结构',len(chosen)==16)
    add(rows,'selection',chosen)
    best=rank_candidates([r for r in chosen if r['Feature_Group']!=SINGLE]);single=next(r for r in chosen if r['Feature_Group']==SINGLE)
    if not best:
        require(len(np.unique(labels(prefix)))==1,'无正常最佳分类候选');best=[next(r for r in chosen if r['Feature_Group']=='F0' and r['Algorithm']==ALGORITHMS[0])]
    return chosen,best[0],single,pd.concat(details,ignore_index=True),initial_count,extra_count


def class_record(d,stream,fold,inner,part):
    y=labels(d);return dict(Stream_ID=stream,Outer_Fold=fold,Inner_Fold=inner,Data_Role=part,N=len(d),Positive_N=int(y.sum()),Negative_N=int(len(y)-y.sum()),Prevalence=float(y.mean()) if len(y) else np.nan,Sample_Hash=identity_hash(d))


def _model_id(selection):return '%s_TP_fold%02d_%s_%s'%(selection['Stream_ID'],selection['Outer_Fold'],selection['Feature_Group'],selection['Candidate_ID'])


def _array_hash(a):
    a=np.ascontiguousarray(np.asarray(a,dtype='<f8'));return dict(shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())


def ad_reference_id(state,training_hash):
    fields={k:_array_hash(state[k]) for k in ('Z','reference_ids','counts','constant','min','max','unique','mean','scale','loo') if k in state}
    return fingerprint(dict(kind=state['kind'],training=training_hash,columns=list(state['columns']),arrays=fields,evaluable=bool(state['evaluable']),thresholds={k:float(v) if np.isfinite(v) else None for k,v in state['thresholds'].items()}))


def fit_classifier_bundle(pre,ad,train,selection,rows=None):
    g=selection['Feature_Group'];a=selection['Algorithm'];st=pre.fit_split_preprocessor(train,TARGET,g);tr=pre.transform_split_data(train,st,training=True);x=tr['X'].to_numpy(float);y=labels(train)
    candidate=dict(Algorithm=a,Candidate_ID=selection['Candidate_ID'],Params=json.loads(selection['Params_JSON']));seeds=SEEDS if a==ALGORITHMS[2] else [None];estimators=[];constant=None;count=0
    for s in seeds:
        r=_fit(candidate,s,x,y,x[:1]);count+=r['Fit_Attempt']
        if rows is not None:add(rows,'final_fit',[dict(Stream_ID=selection['Stream_ID'],Outer_Fold=selection['Outer_Fold'],Model_ID=_model_id(selection),Feature_Group=g,Algorithm=a,Candidate_ID=candidate['Candidate_ID'],Seed=str(s),Fit_Status=r['Status'],Actual_Weight=r['Actual_Weight'],Fit_Attempt=r['Fit_Attempt'],Warning=r['Warnings'])])
        require(r['Status']!='FAILED','最终拟合失败 '+_model_id(selection)+' '+r['Warnings'])
        if r['Status']=='Single_class_constant':constant=float(r['Score'][0])
        else:estimators.append(r['Estimator'])
    oa=ad.fit_operation_ad(train);fa=ad.fit_feature_ad(tr['X'],st['feature_columns'],train[ID].to_numpy(),tr['X_unscaled']);th=identity_hash(train);mid=_model_id(selection)
    return dict(Target=TARGET,Model_ID=mid,Stream_ID=selection['Stream_ID'],Outer_Fold=selection['Outer_Fold'],Feature_Group=g,Algorithm=a,Candidate_ID=candidate['Candidate_ID'],Params=candidate['Params'],Feature_Columns=st['feature_columns'],Preprocessor_State=st,Estimators=estimators,Seeds=seeds,Constant_Score=constant,Fit_Status='SUCCESS' if constant is None else 'Single_class_constant',Training_Sample_Hash=th,Train_Sample_IDs=train[ID].astype(int).tolist(),Operation_AD=oa,Feature_AD=fa,Operation_AD_Reference_ID=ad_reference_id(oa,th),Model_AD_Reference_ID=ad_reference_id(fa,th),Preprocessor_ID=fingerprint(dict(Model_ID=mid,Training=th,Columns=st['feature_columns'],Medians=st['medians'],Mean=st['scaler'].mean_.tolist(),Scale=st['scaler'].scale_.tolist())),Fit_Count=count)


def predict_classifier_bundle(pre,bundle,frame,training=False,return_members=False):
    """No label needed for inference; uses frozen preprocessing and actual members."""
    z=pre.transform_split_data(frame,bundle['Preprocessor_State'],training=training);x=z['X'].to_numpy(float)
    if bundle['Constant_Score'] is not None:s=np.full((1,len(frame)),bundle['Constant_Score'])
    else:
        with threadpool_limits(limits=1):s=np.stack([_predict_estimator(e,bundle['Algorithm'],x) for e in bundle['Estimators']])
    p=s.mean(0);require(np.isfinite(p).all(),'非有限分类评分')
    return (p,s,z) if return_members else p


def calibration_score(raw,algorithm):
    a=np.asarray(raw,float);require(np.isfinite(a).all(),'校准分数非有限')
    if algorithm=='SVC':return a
    require(((a>=0)&(a<=1)).all(),'校准原始概率越界');p=np.clip(a,EPS,1-EPS);return np.log(p)-np.log1p(-p)


def fit_probability_calibrator(raw,y,algorithm):
    y=np.asarray(y,float);s=np.asarray(raw,float);require(y.shape==s.shape and y.ndim==1,'校准形状错误')
    valid=np.isfinite(y)&np.isfinite(s);y=y[valid];s=s[valid];require(np.isin(y,[0,1]).all(),'校准标签非法')
    result=dict(Status='SUCCESS',Calibration_N=len(y),Positive_N=int((y==1).sum()),Negative_N=int((y==0).sum()),Slope=np.nan,Intercept=np.nan,Warning='',Diagnostic='',Estimator=None)
    if len(y)<MIN_CAL or min(result['Positive_N'],result['Negative_N'])<MIN_CLASS:
        result['Status']='Insufficient_calibration';return result
    try:
        x=calibration_score(s,algorithm).reshape(-1,1)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always');est=LogisticRegression(penalty='l2',C=1.,class_weight=None,solver='lbfgs',max_iter=5000,fit_intercept=True);est.fit(x,y.astype(int))
        result['Warning']=' | '.join(type(w.message).__name__+': '+str(w.message) for w in ws)
        require(not any(issubclass(w.category,ConvergenceWarning) for w in ws),'Sigmoid未收敛')
        a,b=float(est.coef_[0,0]),float(est.intercept_[0]);require(np.isfinite([a,b]).all() and np.array_equal(est.classes_,[0,1]),'Sigmoid参数非法')
        result.update(Slope=a,Intercept=b,Estimator=est,Diagnostic='Negative_slope' if a< -TIE else ('Near_zero_slope' if abs(a)<=TIE else 'Positive_slope'))
    except Exception as e:result.update(Status='Calibration_failed',Warning=result['Warning']+' | '+str(e),Estimator=None)
    return result


def apply_probability_calibrator(calibrator,raw,algorithm):
    raw=np.asarray(raw,float);out=np.full(len(raw),np.nan);valid=np.isfinite(raw)
    if calibrator['Status']=='SUCCESS' and valid.any():
        p=calibrator['Estimator'].predict_proba(calibration_score(raw[valid],algorithm).reshape(-1,1))[:,1]
        require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'校准概率非法');out[valid]=p
    return out


def apply_classification_threshold(probability,threshold):
    p=np.asarray(probability,float);valid=np.isfinite(p);require(((p[valid]>=0)&(p[valid]<=1)).all(),'概率非法')
    return np.where(valid & np.isfinite(threshold),(p>=threshold).astype(float),np.nan)


def select_recall_threshold(probability,y):
    p=np.asarray(probability,float);y=np.asarray(y,float);require(p.shape==y.shape,'阈值样本不匹配');out=[]
    for t in THRESHOLDS:
        m=calculate_classification_metrics(y,apply_classification_threshold(p,t));ok=np.isfinite(m['Recall']) and m['Recall']+TIE>=RECALL_TARGET and np.isfinite(m['Specificity']) and m['Valid_Class_N']==len(y)
        out.append(dict(Threshold=float(t),Recall=m['Recall'],Specificity=m['Specificity'],FP=m['FP'],FN=m['FN'],TP_cls=m['TP_cls'],TN_cls=m['TN_cls'],Valid_N=m['Valid_Class_N'],Eligible=bool(ok)))
    good=[r for r in out if r['Eligible']]
    if not good:return dict(Status='Recall_Target_Unattainable' if np.isfinite(p).all() else 'Calibration_unavailable',Threshold=np.nan,Recall=np.nan,Specificity=np.nan),pd.DataFrame(out)
    mx=max(r['Specificity'] for r in good);r=max([r for r in good if r['Specificity']>=mx-TIE],key=lambda r:r['Threshold'])
    return {**r,'Status':'SUCCESS','Diagnostic':'Zero_specificity' if r['Specificity']==0 else 'Valid'},pd.DataFrame(out)

# ---------------------- frozen predictions / AD ----------------------
def method_name(stream,role,threshold):return '|'.join([stream,role,threshold])


def prediction_base(frame,stream,fold,role,algorithm,group,candidate,mid,window,th,ch='Not-applicable'):
    d=frame_identity(frame);d['Target']=TARGET;d['Stream_ID']=stream;d['Outer_Fold']=fold;d['Model_Role']=role;d['Algorithm']=algorithm;d['Feature_Group']=group;d['Candidate_ID']=candidate;d['Model_ID']=mid;d['Training_Sample_Hash']=th;d['Calibration_Sample_Hash']=ch
    d['Train_Start_Day']=window['Train_Start'];d['Train_End_Day']=window['Proper_End'] if stream==PROB else window['Train_End'];d['Calibration_Start_Day']=window['Calibration_Start'] if stream==PROB else np.nan;d['Calibration_End_Day']=window['Calibration_End'] if stream==PROB else np.nan;d['Test_Start_Day']=window['Test_Start'];d['Test_End_Day']=window['Test_End']
    for c in ['Aerobic_DO','Inf.TP','Operation_Block_ID','Operation_Combination_ID','Low_DO_Flag','Transition_3d','Transition_7d','Transition_14d','Lag1_Source_ID','Lag1_Source_Date','Lag1_Age_Days','Lag2_Source_ID','Lag2_Source_Date','Lag2_Age_Days','Lag3_Source_ID','Lag3_Source_Date','Lag3_Age_Days']:
        if c in frame:d[c]=frame[c].to_numpy()
    d['Lag1_Predicted']=frame[TARGET+'_lag1'].to_numpy(float);d['Roll3_Predicted']=frame[TARGET+'_roll3'].to_numpy(float)
    d['Time_Availability_Status']=TIME_STATUS;d['Deployment_Status']=DEPLOYMENT_STATUS;d['Evaluation_Scope']='Outer_Nested_Classification' if stream==MAIN else ('Outer_Chronological_Probability' if stream==PROB else 'Outer_Nested_Regression_Threshold')
    return d


def attach_ad(d,ad,frame,oa,fa,trans,th,mid,preprocessor_id):
    out=d.copy().reset_index(drop=True);op=ad.evaluate_operation_ad(frame,oa);out['Operation_AD_Reference_ID']=ad_reference_id(oa,th)
    for c in op:out['Op_'+c]=op[c].to_numpy()
    if fa is None:
        for c in ['P90','P95','P99']:out['Model_Support_'+c]='Not-applicable'
        out['Model_Distance']=np.nan;out['Model_Distance_Ratio']=np.nan;out['Model_Constant_Level_Novelty']=False;out['Model_AD_Reference_ID']='Not-applicable';out['Imputation_Flag']=0
    else:
        f=ad.evaluate_feature_ad(trans['X'],fa,trans['X_unscaled']);out['Model_AD_Reference_ID']=ad_reference_id(fa,th)
        for c in f:out['Model_'+c]=f[c].to_numpy()
        out['Imputation_Flag']=trans['imputation_flags']['Imputation_Flag'].to_numpy(int)
    out['Preprocessor_ID']=preprocessor_id;out['Op_AD_Flag']=~out.Op_Support_P95.isin(['Exact','Neighbor']);out['Model_AD_Flag']=~out.Model_Support_P95.isin(['In-AD','Not-applicable']);out['Constant_Level_Novelty']=out.Op_Constant_Level_Novelty|out.Model_Constant_Level_Novelty;out['AD_Low_Trust']=out.Op_AD_Flag|out.Model_AD_Flag|out.Constant_Level_Novelty
    out['Input_Imputed']=out.Imputation_Flag.gt(0)
    return out


def register_ad(rows,ad,bundle,train):
    md={k:bundle[k] for k in ['Stream_ID','Outer_Fold','Model_ID','Training_Sample_Hash','Preprocessor_ID']}
    for space,key,ref in [('Operation','Operation_AD','Operation_AD_Reference_ID'),('Full','Feature_AD','Model_AD_Reference_ID')]:
        state=bundle[key];add(rows,'ad_threshold',[ad.threshold_record(state,**md,Space=space,AD_Reference_ID=bundle[ref])])
        add(rows,'ad_loo',ad.loo_frame(state),**md,Space=space,AD_Reference_ID=bundle[ref])
    z=train['Inf.TP'].dropna().to_numpy(float);q=np.quantile(z,[1/3,2/3]) if len(z) else [np.nan,np.nan]
    add(rows,'training_reference',[{**md,'Inf_TP_Q1_3':q[0],'Inf_TP_Q2_3':q[1],'Inf_TP_Observed_N':len(z),'Training_N':len(train),'Training_Positive_N':int(labels(train).sum()),'Training_Prevalence':float(labels(train).mean())}])


def make_native(d,raw,algorithm,threshold_type='Native'):
    q=d.copy();a=np.asarray(raw,float);q['Threshold_Type']=threshold_type;q['Classification_Threshold']=0. if algorithm=='SVC' else .5;q['Threshold_Operator']='>=';q['Raw_Risk_Score']=a;q['Score_Type']='Decision_score' if algorithm=='SVC' else 'Native_probability';q['Raw_Probability']=np.nan if algorithm=='SVC' else a;q['Calibrated_Probability']=np.nan;q['Risk_Score']=a;q['Evaluation_Probability']=q.Raw_Probability;q['Predicted_Exceedance']=_native(a,algorithm);q['Calibration_Valid']=False;q['Calibration_Status']='Not-applied';q['Threshold_Status']='SUCCESS';q['Output_Abnormal']=~np.isfinite(a);q['Physical_Prediction_Flag']='Not-applicable';q['Predicted_Concentration']=np.nan
    return finalize_method(q)


def finalize_method(q):
    q=q.copy();require(q.Stream_ID.nunique()==q.Model_Role.nunique()==q.Threshold_Type.nunique()==1,'方法身份不唯一')
    q['Method']=method_name(q.Stream_ID.iloc[0],q.Model_Role.iloc[0],q.Threshold_Type.iloc[0]);q['Classification_Valid']=np.isfinite(q.Predicted_Exceedance);q['Probability_Valid']=np.isfinite(q.Evaluation_Probability);q['Retrospective_Conditional_Trust_Flag']=~q.AD_Low_Trust & ~q.Input_Imputed & ~q.Output_Abnormal & q.Classification_Valid
    return q


def make_calibrated(native,prob,cal,threshold,threshold_type,status):
    q=native.copy();p=np.asarray(prob,float);q['Threshold_Type']=threshold_type;q['Classification_Threshold']=threshold;q['Threshold_Operator']='>=';q['Calibrated_Probability']=p;q['Risk_Score']=p;q['Evaluation_Probability']=p;q['Predicted_Exceedance']=apply_classification_threshold(p,threshold);q['Score_Type']='Calibrated_probability';q['Calibration_Valid']=cal['Status']=='SUCCESS';q['Calibration_Status']=cal['Status'];q['Threshold_Status']=status;q['Output_Abnormal']=~np.isfinite(p);return finalize_method(q)


def build_regression_risk_predictions(ctx,frame,windows,rows,audit):
    pre,ad=ctx['pre'],ctx['ad'];out=[];roledata=ctx['preds']['27_外层角色预测'];base=ctx['preds']['18_外层基线预测']
    checks=pd.read_excel(ctx['paths']['Generalization_Workbook_SHA256'],sheet_name='10_逐样本AD结果',engine='openpyxl');checks=checks[(checks.Target==TARGET)&(checks.Space=='Full')]
    for w in windows:
        fold=w['Fold'];train,test=pre.window_frames(frame,w);th=identity_hash(train);oa=ad.fit_operation_ad(train)
        for role,source in [('Regression_Best_ML','Best_ML'),('Regression_Selected','Selected_Predictor'),('Lag1_Baseline','lag1'),('Roll3_Baseline','roll3')]:
            src=roledata if role.startswith('Regression') else base;sel=src.Model_Role.eq(source) if role.startswith('Regression') else src.Algorithm.eq(source)
            v=src[(src.Target==TARGET)&(src.Outer_Fold==fold)&sel].sort_values(DAY).reset_index(drop=True)
            audit.check(role+' '+str(fold)+' 03身份',len(v)==len(test) and ad.canonical_identity(v.rename(columns={'Sample_ID':ID})).equals(ad.canonical_identity(test)) and close(v.Observed,test[TARGET]) and np.array_equal(v.Actual_Exceedance,labels(test)))
            a,g,c,mid=[v[k].iloc[0] for k in ['Algorithm','Feature_Group','Candidate_ID','Model_ID']];raw=v.Predicted.to_numpy(float);require(np.isfinite(raw).all(),'03非有限预测')
            q=prediction_base(test,REG,fold,role,a,g,c,mid,w,th);fa=z=None;pid='Not-applicable'
            if a not in ('lag1','roll3'):
                st=pre.fit_split_preprocessor(train,TARGET,g);tr=pre.transform_split_data(train,st,training=True);z=pre.transform_split_data(test,st);fa=ad.fit_feature_ad(tr['X'],st['feature_columns'],train[ID].to_numpy(),tr['X_unscaled']);pid=fingerprint(dict(Model_ID=mid,Training=th,Columns=st['feature_columns'],Medians=st['medians'],Mean=st['scaler'].mean_.tolist(),Scale=st['scaler'].scale_.tolist()))
            q=attach_ad(q,ad,test,oa,fa,z,th,mid,pid)
            if fa is not None:
                v06=checks[(checks.Outer_Fold==fold)&(checks.Model_ID==mid)].sort_values(DAY).reset_index(drop=True)
                audit.check(role+' '+str(fold)+' 06输入AD复算',len(v06)==len(q) and np.array_equal(v06.Sample_ID,q.Sample_ID) and close(v06.Distance,q.Model_Distance) and np.array_equal(v06.Support_P95,q.Model_Support_P95))
                audit.check(role+' '+str(fold)+' 03插补复算',close(v.Imputation_Flag,q.Imputation_Flag))
            q['Threshold_Type']='Concentration_0.5';q['Classification_Threshold']=REF;q['Threshold_Operator']='>';q['Raw_Risk_Score']=raw;q['Risk_Score']=raw;q['Score_Type']='Concentration_mg_L';q['Raw_Probability']=np.nan;q['Calibrated_Probability']=np.nan;q['Evaluation_Probability']=np.nan;q['Predicted_Concentration']=raw;q['Predicted_Exceedance']=(raw>REF).astype(float);q['Calibration_Valid']=False;q['Calibration_Status']='Not-applicable';q['Threshold_Status']='SUCCESS';q['Output_Abnormal']=raw<0;q['Physical_Prediction_Flag']=np.where(raw<0,'Negative','Valid');q['Fit_Status']='Frozen_03_prediction'
            audit.check(role+' '+str(fold)+' 03阈值复算',np.array_equal(q.Predicted_Exceedance,v.Predicted_Exceedance));out.append(finalize_method(q))
        q=make_prevalence(ctx,test,train,w,REG);out.append(q)
    result=pd.concat(out,ignore_index=True);add(rows,'regression',result);return result


def make_prevalence(ctx,test,train,w,stream):
    th=identity_hash(train);fold=w['Fold'];ch='Not-applicable';role='Training_Majority' if stream==REG else 'Proper_Training_Prevalence'
    q=prediction_base(test,stream,fold,role,'Training_prevalence','Historical_Baseline','prevalence',f'{stream}_TP_fold{fold:02d}_prevalence',w,th,ch)
    q=attach_ad(q,ctx['ad'],test,ctx['ad'].fit_operation_ad(train),None,None,th,q.Model_ID.iloc[0],'Not-applicable');q['Fit_Status']='Rule';q=make_native(q,np.full(len(q),labels(train).mean()),'Training_prevalence','Native');q['Score_Type']='Training_prevalence';return q


def fit_unit(ctx,frame,w,stream,grid,jobs,smoke):
    pre,ad=ctx['pre'],ctx['ad'];rows=defaultdict(list);audit=Audit();fold=w['Fold'];cal=None
    if stream==MAIN:train,test=pre.window_frames(frame,w);end=w['Train_End']
    else:train,cal,test=ctx['um_module'].split_frames(frame,w);end=w['Proper_End']
    th=identity_hash(train);ch=identity_hash(cal) if cal is not None else 'Not-applicable'
    audit.check('训练测试边界',len(train)>0 and len(test)>0 and train[DAY].max()<test[DAY].min() and not set(train[ID])&set(test[ID]))
    if cal is not None:audit.check('校准时间身份',len(cal)>0 and train[DAY].max()<cal[DAY].min()<=cal[DAY].max()<test[DAY].min() and not set(cal[ID])&(set(train[ID])|set(test[ID])))
    add(rows,'windows',[dict(Stream_ID=stream,Outer_Fold=fold,Inner_Fold=0,Scope='Outer',**{k:v for k,v in w.items() if k!='Fold'})])
    for part,d in [('Proper_Train' if cal is not None else 'Outer_Train',train),('Outer_Test',test)]+([('Calibration',cal)] if cal is not None else []):add(rows,'classes',[class_record(d,stream,fold,0,part)])
    selections,best,single,detail,initial,extra=run_inner_classification_search(pre,frame,ctx['days'],end,stream,fold,grid,jobs,rows,audit)
    roles={BEST:_model_id(best),SINGLE_ROLE:_model_id(single)};models={};calibrators={};thresholds={};final_count=0;cal_count=0;recorded_groups=set()
    for selection in (selections if stream==MAIN else [best,single]):
        b=fit_classifier_bundle(pre,ad,train,selection,rows);mid=b['Model_ID'];models[mid]=b;final_count+=b['Fit_Count'];register_ad(rows,ad,b,train)
        # Preserve all final preprocessing states and evaluation imputation audits.
        if b['Feature_Group'] not in recorded_groups:
            record_preprocessor(rows,b['Preprocessor_State'],stream,fold,0,train,test,pre);recorded_groups.add(b['Feature_Group'])
        if cal is not None:
            zc=pre.transform_split_data(cal,b['Preprocessor_State']);add(rows,'imputation',zc['imputation_summary'],Stream_ID=stream,Outer_Fold=fold,Inner_Fold=0,Feature_Group=b['Feature_Group'],Training_Sample_Hash=th,Data_Role='Calibration');add(rows,'imputation_detail',zc['audit'],Stream_ID=stream,Outer_Fold=fold,Inner_Fold=0,Feature_Group=b['Feature_Group'],Training_Sample_Hash=th,Data_Role='Calibration')
        role=SINGLE_ROLE if b['Feature_Group']==SINGLE else 'Structure_'+b['Feature_Group']+'_'+b['Algorithm'];raw,mem,z=predict_classifier_bundle(pre,b,test,return_members=True)
        q=prediction_base(test,stream,fold,role,b['Algorithm'],b['Feature_Group'],b['Candidate_ID'],mid,w,th,ch);q=attach_ad(q,ad,test,b['Operation_AD'],b['Feature_AD'],z,th,mid,b['Preprocessor_ID']);q['Fit_Status']=b['Fit_Status'];q=make_native(q,raw,b['Algorithm'])
        if b['Algorithm']==ALGORITHMS[2] and b['Constant_Score'] is None:
            audit.check(mid+' 五种子平均',len(mem)==5 and close(mem.mean(0),raw));d=frame_identity(test)
            for s,values in zip(b['Seeds'],mem):add(rows,'members',d.assign(Raw_Probability=values),Stream_ID=stream,Outer_Fold=fold,Model_ID=mid,Seed=str(s),Data_Role='Test')
        if stream==MAIN:
            add(rows,'structure_predictions',q)
            if mid==roles[BEST]:add(rows,'risk',finalize_method(q.assign(Model_Role=BEST)))
            if mid==roles[SINGLE_ROLE]:add(rows,'risk',q)
        else:
            role=BEST if mid==roles[BEST] else SINGLE_ROLE;q=finalize_method(q.assign(Model_Role=role));add(rows,'risk',q)
            rc,mc,zc=predict_classifier_bundle(pre,b,cal,return_members=True);qc=prediction_base(cal,stream,fold,role,b['Algorithm'],b['Feature_Group'],b['Candidate_ID'],mid,w,th,ch);qc=attach_ad(qc,ad,cal,b['Operation_AD'],b['Feature_AD'],zc,th,mid,b['Preprocessor_ID']);qc['Fit_Status']=b['Fit_Status'];qc=make_native(qc,rc,b['Algorithm']);qc['Evaluation_Scope']='Calibration_development'
            if b['Algorithm']==ALGORITHMS[2] and b['Constant_Score'] is None:
                for s,values in zip(b['Seeds'],mc):add(rows,'members',frame_identity(cal).assign(Raw_Probability=values),Stream_ID=stream,Outer_Fold=fold,Model_ID=mid,Seed=str(s),Data_Role='Calibration')
            ca=fit_probability_calibrator(rc,labels(cal),b['Algorithm']) if b['Fit_Status']=='SUCCESS' else dict(Status='Degenerate_base_classifier',Calibration_N=len(cal),Positive_N=int(labels(cal).sum()),Negative_N=int((1-labels(cal)).sum()),Slope=np.nan,Intercept=np.nan,Warning='',Diagnostic='',Estimator=None)
            cal_count+=int(ca['Status'] in ('SUCCESS','Calibration_failed'));calibrators[mid]=ca;pc=apply_probability_calibrator(ca,rc,b['Algorithm']);pt=apply_probability_calibrator(ca,raw,b['Algorithm'])
            tr,grid_rows=select_recall_threshold(pc,labels(cal));thresholds[mid]=tr;md=dict(Stream_ID=stream,Outer_Fold=fold,Model_Role=role,Model_ID=mid,Training_Sample_Hash=th,Calibration_Sample_Hash=ch)
            add(rows,'cal_params',[{**md,**{k:v for k,v in ca.items() if k!='Estimator'},'Calibrator_C':1.,'Calibrator_Penalty':'l2','Probability_Clip':EPS}]);add(rows,'threshold_grid',grid_rows,**md);add(rows,'threshold_selection',[{**md,**tr,'Recall_Target':RECALL_TARGET}])
            qc['Calibrated_Probability']=pc;qc['Calibration_Valid']=ca['Status']=='SUCCESS';qc['Calibration_Status']=ca['Status'];qc['Calibrated_Class_0_5']=apply_classification_threshold(pc,.5);qc['Recall_Threshold']=tr['Threshold'];qc['Calibrated_Class_Recall']=apply_classification_threshold(pc,tr['Threshold']);add(rows,'cal_predictions',qc)
            for typ,t,status in [('Calibrated_0.5',.5,'SUCCESS' if ca['Status']=='SUCCESS' else 'Calibration_unavailable'),('Recall_Target',tr['Threshold'],tr['Status'])]:add(rows,'risk',make_calibrated(q,pt,ca,t,typ,status))
    if stream==PROB:add(rows,'risk',make_prevalence(ctx,test,train,w,stream))
    add(rows,'roles',[dict(Stream_ID=stream,Outer_Fold=fold,Model_Role=r,Model_ID=m,Training_Sample_Hash=th,Calibration_Sample_Hash=ch,Selection_Scope='Inner_only') for r,m in roles.items()])
    tables=collect(rows);pkg=dict(Interface_Version=INTERFACE_VERSION,Stream_ID=stream,Target=TARGET,Window=w,Training_Sample_Hash=th,Calibration_Sample_Hash=ch,Role_Mapping=roles,Models=models,Calibrators=calibrators,Thresholds=thresholds,Train_Sample_IDs=train[ID].astype(int).tolist(),Calibration_Sample_IDs=cal[ID].astype(int).tolist() if cal is not None else [],Test_Sample_IDs=test[ID].astype(int).tolist())
    if not smoke:
        audit.check('完整初筛拟合计数',initial==870,initial);audit.check('额外种子拟合计数',extra==180,extra)
    return dict(tables=tables,detail=detail,package=pkg,checks=audit.rows,counts=dict(Initial=initial,Extra=extra,Final=final_count,Calibration=cal_count))

# ---------------------- reporting and paired bootstrap ----------------------
def metrics_frame(d):return calculate_classification_metrics(d.Actual_Exceedance,d.Predicted_Exceedance,d.Risk_Score,d.Evaluation_Probability)


def summarize_predictions(d):
    fold=[];overall=[]
    for method,q in d.groupby('Method',sort=False):
        mr=[]
        for f,v in q.groupby('Outer_Fold',sort=True):
            m=metrics_frame(v);mr.append(m);fold.append(dict(Method=method,Stream_ID=v.Stream_ID.iloc[0],Model_Role=v.Model_Role.iloc[0],Threshold_Type=v.Threshold_Type.iloc[0],Outer_Fold=int(f),**m))
        # Never pool incomparable raw SVC / algorithm-dependent scores.
        m=metrics_frame(q);pooled_auc=m.pop('ROC_AUC');pooled_ap=m.pop('AP');ok=[r for r in mr if np.isfinite(r['ROC_AUC'])];n=sum(r['Valid_Score_N'] for r in ok)
        m.update(ROC_AUC=sum(r['ROC_AUC']*r['Valid_Score_N'] for r in ok)/n if n else np.nan,AP=sum(r['AP']*r['Valid_Score_N'] for r in ok)/n if n else np.nan,Ranking_Evaluable_Folds=len(ok),Ranking_Evaluable_N=n,Ranking_Scope='Fold_N_weighted')
        # Pooled ranking is secondary only on a common probability scale (calibrated or prevalence).
        calibrated=q.Threshold_Type.iloc[0] in ('Calibrated_0.5','Recall_Target');prevalence=q.Model_Role.iloc[0] in ('Training_Majority','Proper_Training_Prevalence')
        if calibrated or prevalence:m.update(Pooled_Probability_AUC=pooled_auc,Pooled_Probability_AP=pooled_ap)
        overall.append(dict(Method=method,Stream_ID=q.Stream_ID.iloc[0],Model_Role=q.Model_Role.iloc[0],Threshold_Type=q.Threshold_Type.iloc[0],Outer_Fold=0,**m))
    return pd.DataFrame(fold),pd.DataFrame(overall)


def reliability_table(d):
    out=[]
    for m,q in d.groupby('Method',sort=False):
        for fold,v in [(0,q)]+list(q.groupby('Outer_Fold')):
            p=v.Evaluation_Probability.to_numpy(float);y=v.Actual_Exceedance.to_numpy(int);ok=np.isfinite(p)
            # Retain zero-bin counts only for methods intended to output probabilities.
            if not ok.any() and not v.Threshold_Type.iloc[0].startswith('Calibrated'):continue
            for i in range(5):
                lo=i/5;hi=(i+1)/5;mask=ok&(p>=lo)&((p<hi) if i<4 else (p<=hi));n=int(mask.sum());out.append(dict(Method=m,Outer_Fold=int(fold),Bin=i+1,Lower=lo,Upper=hi,N=n,Expected_N=len(v),Valid_Probability_N=int(ok.sum()),Mean_Probability=float(p[mask].mean()) if n else np.nan,Observed_Prevalence=float(y[mask].mean()) if n else np.nan,Sparse_Bin=n<10))
    return pd.DataFrame(out)


def subgroup_table(d):
    out=[]
    for m,q in d.groupby('Method',sort=False):
        for column in ['Op_Support_P95','Model_Support_P95','AD_Low_Trust','Input_Imputed','Constant_Level_Novelty','Low_DO_Flag','Transition_7d']:
            for k,v in q.groupby(column,dropna=False):out.append(dict(Method=m,Dimension=column,Level=str(k),Evidence='Descriptive_small_N' if len(v)<10 else 'Descriptive',**metrics_frame(v)))
    return pd.DataFrame(out)


def severity_table(d):
    a=d.copy();a['Severity_Bin']=pd.cut(a.Observed,[-np.inf,.3,.5,.7,1.,np.inf],labels=['<=0.3','(0.3,0.5]','(0.5,0.7]','(0.7,1.0]','>1.0']);out=[]
    for method,q in a.groupby('Method',sort=False):
        for b,v in q.groupby('Severity_Bin',observed=False):out.append(dict(Method=method,Severity_Bin=str(b),Evidence='Descriptive_small_N' if len(v)<10 else 'Descriptive',**metrics_frame(v)))
    return pd.DataFrame(out),a[(a.Observed>1.)|((a.Actual_Exceedance==1)&(a.Predicted_Exceedance==0))].copy()


def _weighted_rank(y,score,W):
    """Exact ROC-AUC/AP for weighted repetitions, including score ties.
    W contains counts of calendar dates in each bootstrap draw, not probabilities.
    """
    n=W.shape[0];nan=np.full(n,np.nan)
    if len(y)==0:return nan.copy(),nan.copy(),np.zeros(n)
    order=np.argsort(-score,kind='mergesort');s=score[order];y=y[order];w=W[:,order].astype(float);starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    pos=np.add.reduceat(w*(y==1),starts,axis=1);neg=np.add.reduceat(w*(y==0),starts,axis=1);P=pos.sum(1);N=neg.sum(1);cp=np.cumsum(pos,axis=1);cn=np.cumsum(neg,axis=1)
    # descending score: positives outrank negatives in later groups, half-credit ties.
    auc=_safe_div((pos*(N[:,None]-cn+.5*neg)).sum(1),P*N)
    precision=np.nan_to_num(_safe_div(cp,cp+cn),nan=0.);ap=_safe_div((precision*pos).sum(1),P);ap[(P==0)|(N==0)]=np.nan
    return auc,ap,np.where((P>0)&(N>0),P+N,0.)


def weighted_metrics(y,p,s,q,fold,W,rank_common=None):
    y,p,s,q=np.asarray(y,float),np.asarray(p,float),np.asarray(s,float),np.asarray(q,float);W=np.asarray(W,float)
    vc=np.isfinite(y)&np.isfinite(p);vs=np.isfinite(y)&np.isfinite(s);vp=np.isfinite(y)&np.isfinite(q)
    def cnt(mask):return W@np.asarray(mask,float)
    tn=cnt(vc&(y==0)&(p==0));fp=cnt(vc&(y==0)&(p==1));fn=cnt(vc&(y==1)&(p==0));tp=cnt(vc&(y==1)&(p==1));out=_counts_metrics(tn,fp,fn,tp)
    an=np.zeros(len(W));apn=an.copy();den=an.copy()
    for f in np.unique(fold):
        v=vs&(fold==f)
        if rank_common is not None:v &= rank_common
        au,ap,n=_weighted_rank(y[v],s[v],W[:,v]);an+=np.nan_to_num(au)*n;apn+=np.nan_to_num(ap)*n;den+=n
    out['ROC_AUC']=_safe_div(an,den);out['AP']=_safe_div(apn,den)
    q1=q[vp];y1=y[vp];cl=np.clip(q1,EPS,1-EPS);w=W[:,vp];n=w.sum(1);out['Brier_Score']=_safe_div(w@((q1-y1)**2),n);out['Log_Loss']=_safe_div(w@(-y1*np.log(cl)-(1-y1)*np.log1p(-cl)),n)
    return out


def _calendar_arrays(d,first,last):
    v=d.set_index(DAY).reindex(np.arange(first,last+1));return [v[c].to_numpy(float) for c in ['Actual_Exceedance','Predicted_Exceedance','Risk_Score','Evaluation_Probability']]


def comparison_specs():
    mn=lambda r:method_name(MAIN,r,'Native');rg=lambda r:method_name(REG,r,'Concentration_0.5');pr=lambda r,t:method_name(PROB,r,t)
    out=[]
    for ref in [rg('Lag1_Baseline'),rg('Roll3_Baseline'),mn(SINGLE_ROLE),rg('Regression_Selected'),method_name(REG,'Training_Majority','Native')]:out.append((mn(BEST),ref,'Classification'))
    for r in [BEST,SINGLE_ROLE]:
        out.append((pr(r,'Calibrated_0.5'),pr(r,'Native'),'Calibration'))
        out.append((pr(r,'Recall_Target'),pr(r,'Calibrated_0.5'),'Threshold'))
    out.extend([(pr(BEST,'Calibrated_0.5'),pr(SINGLE_ROLE,'Calibrated_0.5'),'Probability'),(pr(BEST,'Recall_Target'),pr(SINGLE_ROLE,'Recall_Target'),'Threshold'),(pr(BEST,'Calibrated_0.5'),pr('Proper_Training_Prevalence','Native'),'Probability')])
    return out


def run_classification_bootstrap(ab,risk,windows,repeats,blocks,audit):
    first=windows[0]['Test_Start'];last=windows[-1]['Test_End'];lengths=[w['Test_End']-w['Test_Start']+1 for w in windows];fold=np.repeat([w['Fold'] for w in windows],lengths);N=len(fold)
    arrays={m:_calendar_arrays(d,first,last) for m,d in risk.groupby('Method',sort=False)};all_summary=[];rep_details=[];draws=[]
    # Compare common *valid outputs* per metric family. Native/cal comparison of probability
    # is automatically restricted to probability-capable LR/XGB folds, not SVC scores.
    def paired(a,b,kind):
        y,p,s,q=[v.copy() for v in a];yy,pp,ss,qq=[v.copy() for v in b];require(close(y,yy),'Bootstrap实际标签不一致')
        common_class=np.isfinite(p)&np.isfinite(pp);common_score=np.isfinite(s)&np.isfinite(ss);common_prob=np.isfinite(q)&np.isfinite(qq)
        if kind=='Calibration':
            # For true before/after probability comparison, require both probabilities.
            common_class &= common_prob;common_score &= common_prob
        if kind=='Threshold':common_score &= common_class;common_prob &= common_class
        for x,m in [(p,common_class),(pp,common_class),(s,common_score),(ss,common_score),(q,common_prob),(qq,common_prob)]:x[~m]=np.nan
        return (y,p,s,q),(yy,pp,ss,qq),dict(Common_Class_N=int(common_class.sum()),Common_Score_N=int(common_score.sum()),Common_Probability_N=int(common_prob.sum()),Expected_N=int(np.isfinite(y).sum()))
    def save(block,method,ref,kind,metric,point,vals,coverage):
        vals=np.asarray(vals,float);v=vals[np.isfinite(vals)];low,high=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan);md=dict(Block_Length=block,Method=method,Reference=ref,Comparison_Type=kind,Metric=metric,**coverage)
        all_summary.append(dict(**md,Point_Estimate=float(point),CI_Lower=float(low),CI_Upper=float(high),Valid_Repeats=len(v),Expected_Repeats=repeats,Direction='Positive_is_improvement' if ref else 'Metric_value'))
        rep_details.append(pd.DataFrame(dict(**md,Repeat=np.arange(1,repeats+1),Value=vals)))
    for block in blocks:
        idx,records=ab.generate_calendar_block_indices(lengths,int(block),repeats,SEED,first);draws.append(pd.DataFrame(records));W=np.zeros((repeats,N),dtype=np.int16);np.add.at(W,(np.repeat(np.arange(repeats),N),idx.ravel()),1);require((W.sum(1)==N).all(),'时间块计数错误')
        W=np.vstack([np.ones((1,N),dtype=np.int16),W]);audit.check(f'{block}天日历配对抽样',len(idx)==repeats and all(np.all((idx[:,sum(lengths[:i]):sum(lengths[:i+1])]>=sum(lengths[:i]))&(idx[:,sum(lengths[:i]):sum(lengths[:i+1])]<sum(lengths[:i+1]))) for i in range(len(lengths))))
        for m,a in arrays.items():
            v=weighted_metrics(*a,fold,W);cov=dict(Common_Class_N=int(np.isfinite(a[1]).sum()),Common_Score_N=int(np.isfinite(a[2]).sum()),Common_Probability_N=int(np.isfinite(a[3]).sum()),Expected_N=int(np.isfinite(a[0]).sum()))
            for metric in BOOT_METRICS:save(block,m,'','Absolute',metric,v[metric][0],v[metric][1:],cov)
        for m,r,kind in comparison_specs():
            a,b,cov=paired(arrays[m],arrays[r],kind);v=weighted_metrics(*a,fold,W);u=weighted_metrics(*b,fold,W)
            for metric in BOOT_METRICS:
                delta=(u[metric]-v[metric]) if metric in LOWER_BETTER else (v[metric]-u[metric]);save(block,m,r,kind,metric,delta[0],delta[1:],cov)
    return pd.DataFrame(all_summary),pd.concat(rep_details,ignore_index=True),pd.concat(draws,ignore_index=True)

# ---------------------- validation, serialization, plotting ----------------------
SHEETS={
 'config':'01_运行配置','samples':'02_分类样本清单','windows':'03_时间划分','classes':'04_类别分布','features':'05_特征定义','grid':'06_分类参数空间','preprocessing':'07_预处理参数','inner_summary':'08_内层候选汇总','inner_fold':'09_内层分折指标','selection':'10_结构最优配置','roles':'11_最终角色选择','regression':'12_回归阈值判别','structure_predictions':'13_外层分类预测','members':'14_外层单种子预测','best_main':'15_外层最佳分类','fold_metrics':'16_分类分折指标','overall_metrics':'17_分类总体指标','confusion':'18_分类混淆矩阵','cal_params':'19_概率校准参数','cal_predictions':'20_校准期预测','threshold_grid':'21_校准阈值搜索','threshold_selection':'22_阈值终选记录','prob_predictions':'23_外层概率预测','prob_metrics':'24_概率评价指标','reliability':'25_可靠性图数据','prob_threshold_metrics':'26_概率阈值评价','ad_threshold':'27_分类AD阈值','ad_detail':'28_分类AD明细','ad_subgroups':'29_分类AD分层性能','comparisons':'30_统计比较汇总','bootstrap':'31_Bootstrap区间','severity':'32_严重超限诊断','drift':'33_概率分布漂移','warnings':'34_训练警告与失败','risk':'35_TP分类风险接口','model_index':'36_模型包索引','audit':'37_全过程核查','figure_index':'38_图件数据索引','shortlist':'39_随机种子入围','final_fit':'40_最终成员拟合','imputation':'41_插补统计','imputation_detail':'42_插补追踪','ad_loo':'43_AD留一距离','training_reference':'44_训练进水分层参照','severity_detail':'45_高浓度及漏报明细','detail_index':'46_明细文件索引','common_probability':'47_共同概率样本比较','bootstrap_draws':'48_日历块抽样记录','roc_pr':'49_ROC与PR图数据'}


def _unit_name(stream,w):return '%s_fold%02d'%(stream,int(w['Fold']))


def save_detail(frame,path,fmt):
    if fmt=='parquet':frame.to_parquet(path,index=False,engine='pyarrow',compression='zstd')
    else:frame.to_csv(path,index=False,compression='gzip',encoding='utf-8')
    return verify_detail(path,fmt,len(frame),list(frame.columns))


def verify_detail(path,fmt,n,cols):
    if fmt=='parquet':
        import pyarrow.parquet as pq
        f=pq.ParquetFile(path);require(f.metadata.num_rows==n and f.schema_arrow.names==cols,'Parquet读回失败 '+str(path))
        types=[str(x.type) for x in f.schema_arrow]
        # Scan the file to detect corrupt row groups, not just footer metadata.
        require(sum(b.num_rows for b in f.iter_batches(batch_size=65536))==n,'Parquet行组读回失败')
    else:
        count=0;types=[]
        for chunk in pd.read_csv(path,compression='gzip',chunksize=65536):
            require(list(chunk.columns)==cols,'CSV读回字段错误');count+=len(chunk)
        require(count==n,'CSV读回行数错误')
    return dict(File=Path(path).name,Rows=int(n),Bytes=Path(path).stat().st_size,SHA256=sha256_file(path),Columns=cols,Data_Types=types,Readback_Verified=True)


def combine_details(paths,dest,fmt,expected,cols):
    if fmt=='parquet':
        import pyarrow.parquet as pq
        writer=None
        try:
            for p in paths:
                reader=pq.ParquetFile(p)
                for b in reader.iter_batches(batch_size=65536):
                    import pyarrow as pa
                    table=pa.Table.from_batches([b]);require(table.column_names==cols,'内层明细字段不一致')
                    if writer is None:writer=pq.ParquetWriter(dest,table.schema,compression='zstd')
                    writer.write_table(table.cast(writer.schema))
        finally:
            if writer is not None:writer.close()
    else:
        import gzip
        first=True
        with gzip.open(dest,'wt',encoding='utf-8',newline='') as out:
            for p in paths:
                for d in pd.read_csv(p,compression='gzip',chunksize=65536):
                    require(list(d.columns)==cols,'内层CSV字段不一致');d.to_csv(out,index=False,header=first);first=False
    return verify_detail(dest,fmt,expected,cols)


def atomic_json(path,obj):
    p=Path(path);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)


def unit_cache(directory,name,signature,fmt,resume,compute):
    """Trusted local checkpoint only. Hash every file before deserialization."""
    d=directory/name;d.mkdir(parents=True,exist_ok=True);j=d/'checkpoint.json';p=d/'unit.joblib';detail=d/('inner.'+fmt)
    if resume and j.is_file() and p.is_file() and detail.is_file():
        try:
            m=read_json(j);require(m['Signature']==signature and m['Unit']==name,'checkpoint signature');require(sha256_file(p)==m['Unit_SHA256'] and sha256_file(detail)==m['Detail']['SHA256'],'checkpoint hash')
            r=joblib.load(p);require(r['package']['Interface_Version']==INTERFACE_VERSION,'checkpoint interface');return r,detail,m['Detail'],True
        except Exception as e:LOG.warning('忽略无效断点 %s: %s',name,e)
    r=compute();df=r.pop('detail');tmp=detail.with_name('tmp_'+detail.name);meta=save_detail(df,tmp,fmt);os.replace(tmp,detail);meta['File']=detail.name
    pt=p.with_name('tmp_'+p.name);joblib.dump(r,pt,compress=3);os.replace(pt,p);atomic_json(j,dict(Signature=signature,Unit=name,Unit_SHA256=sha256_file(p),Detail=meta));return r,detail,meta,False


def verify_package(ctx,pkg,tables,frame,audit):
    stream=pkg['Stream_ID'];w=pkg['Window'];fold=w['Fold'];pre=ctx['pre']
    if stream==MAIN:train,test=pre.window_frames(frame,w);cal=None
    else:train,cal,test=ctx['um_module'].split_frames(frame,w)
    audit.check('读回 '+stream+str(fold)+' 样本身份',pkg['Training_Sample_Hash']==identity_hash(train) and pkg['Train_Sample_IDs']==train[ID].astype(int).tolist() and pkg['Test_Sample_IDs']==test[ID].astype(int).tolist() and (cal is None or pkg['Calibration_Sample_Hash']==identity_hash(cal) and pkg['Calibration_Sample_IDs']==cal[ID].astype(int).tolist()))
    for mid,b in pkg['Models'].items():
        q=tables['structure_predictions'] if stream==MAIN else tables['risk'];q=q[(q.Model_ID==mid)&(q.Threshold_Type=='Native')].sort_values(DAY)
        raw,mem,z=predict_classifier_bundle(pre,b,test,return_members=True)
        audit.check(mid+' 读回原始评分',len(q)==len(test) and np.array_equal(q.Sample_ID,test[ID]) and close(q.Raw_Risk_Score,raw) and close(q.Predicted_Exceedance,_native(raw,b['Algorithm'])))
        audit.check(mid+' AD参照身份',b['Operation_AD_Reference_ID']==ad_reference_id(b['Operation_AD'],identity_hash(train)) and b['Model_AD_Reference_ID']==ad_reference_id(b['Feature_AD'],identity_hash(train)) and q.Operation_AD_Reference_ID.eq(b['Operation_AD_Reference_ID']).all() and q.Model_AD_Reference_ID.eq(b['Model_AD_Reference_ID']).all())
        if b['Algorithm']==ALGORITHMS[2] and b['Constant_Score'] is None:
            v=tables['members'];v=v[(v.Model_ID==mid)&(v.Data_Role=='Test')];audit.check(mid+' 读回集成成员',all(close(v[v.Seed==str(s)].sort_values(DAY).Raw_Probability,p) for s,p in zip(b['Seeds'],mem)))
        if stream==PROB:
            cc=pkg['Calibrators'][mid];tr=pkg['Thresholds'][mid];pc=apply_probability_calibrator(cc,predict_classifier_bundle(pre,b,cal),b['Algorithm']);p=apply_probability_calibrator(cc,raw,b['Algorithm']);calq=tables['cal_predictions'];calq=calq[calq.Model_ID==mid].sort_values(DAY)
            audit.check(mid+' 校准读回',len(calq)==len(cal) and close(pc,calq.Calibrated_Probability))
            verify,_=select_recall_threshold(pc,labels(cal));audit.check(mid+' 阈值读回复算',verify['Status']==tr['Status'] and close([verify['Threshold']],[tr['Threshold']]))
            for typ,t in [('Calibrated_0.5',.5),('Recall_Target',tr['Threshold'])]:
                v=tables['risk'];v=v[(v.Model_ID==mid)&(v.Threshold_Type==typ)].sort_values(DAY)
                audit.check(mid+' '+typ+' 概率/判别复现',len(v)==len(test) and close(p,v.Calibrated_Probability) and close(v.Predicted_Exceedance,apply_classification_threshold(p,t)))


def validate_risk_interface(risk,frame,windows,audit):
    expected=frame[frame[DAY].between(windows[0]['Test_Start'],windows[-1]['Test_End'])].sort_values(DAY);keys=KEY+['Method'];audit.check('风险接口键唯一',not risk.duplicated(keys).any())
    for m,q in risk.groupby('Method'):
        q=q.sort_values(DAY);audit.check(m+' 完整外层身份',len(q)==len(expected) and np.array_equal(q.Sample_ID,expected[ID]) and np.array_equal(q[DAY],expected[DAY]) and np.array_equal(pd.to_datetime(q[DATE]),pd.to_datetime(expected[DATE])) and close(q.Observed,expected[TARGET]) and np.array_equal(q.Actual_Exceedance,labels(expected)))
        audit.check(m+' 分类状态',np.isin(q.Predicted_Exceedance.dropna(),[0,1]).all() and np.array_equal(q.Classification_Valid,np.isfinite(q.Predicted_Exceedance)))
        for c in ['Raw_Probability','Calibrated_Probability','Evaluation_Probability']:audit.check(m+' '+c+'范围',q[c].dropna().between(0,1).all())
        audit.check(m+' 部署证据不虚构',q.Time_Availability_Status.eq(TIME_STATUS).all() and q.Deployment_Status.eq(DEPLOYMENT_STATUS).all())
    audit.check('正式风险方法集合',risk.Method.nunique()==14,risk.Method.unique().tolist())


def common_probability_table(risk):
    arr=[]
    for m,r,kind in comparison_specs():
        if kind not in ('Calibration','Probability','Threshold'):continue
        a=risk[risk.Method==m];b=risk[risk.Method==r];v=a.merge(b,on=KEY,validate='one_to_one',suffixes=('_A','_B'));require(close(v.Actual_Exceedance_A,v.Actual_Exceedance_B),'共同概率标签不一致');ok=v.Evaluation_Probability_A.notna()&v.Evaluation_Probability_B.notna()
        if kind=='Threshold':ok &= v.Predicted_Exceedance_A.notna()&v.Predicted_Exceedance_B.notna()
        for tag,method in [('A',m),('B',r)]:
            for f,q in [(0,v)]+list(v.groupby('Outer_Fold')):
                ix=ok.loc[q.index];d=q.loc[ix];metrics=calculate_classification_metrics(d['Actual_Exceedance_'+tag],d['Predicted_Exceedance_'+tag],d['Risk_Score_'+tag],d['Evaluation_Probability_'+tag]);arr.append(dict(Comparison=m+' vs '+r,Side=tag,Method=method,Outer_Fold=int(f),Expected_N=len(q),Common_N=len(d),Common_Coverage=len(d)/len(q) if len(q) else np.nan,Ranking_Scope='Pooled_probability_secondary' if f==0 else 'Fold',**metrics))
    return pd.DataFrame(arr)


def roc_pr_data(risk):
    from sklearn.metrics import roc_curve,precision_recall_curve
    out=[]
    for (m,f),v in risk.groupby(['Method','Outer_Fold']):
        v=v[v.Risk_Score.notna()];y=v.Actual_Exceedance.to_numpy(int);s=v.Risk_Score.to_numpy(float)
        if len(np.unique(y))!=2:continue
        x,z,t=roc_curve(y,s);out.append(pd.DataFrame(dict(Method=m,Outer_Fold=f,Curve='ROC',X=x,Y=z,Threshold=np.where(np.isfinite(t),t,np.nan),Prevalence=y.mean())))
        z,x,t=precision_recall_curve(y,s);out.append(pd.DataFrame(dict(Method=m,Outer_Fold=f,Curve='PR',X=x,Y=z,Threshold=np.r_[t,np.nan],Prevalence=y.mean())))
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=['Method','Outer_Fold','Curve','X','Y','Threshold','Prevalence'])


def draw_figures(directory,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    out=directory/'figures';out.mkdir(exist_ok=True);records=[]
    def save(fig,name,source):
        path=out/name;fig.tight_layout();fig.savefig(path,dpi=DPI,facecolor='white',bbox_inches='tight');plt.close(fig);records.append(dict(File='figures/'+name,SHA256=sha256_file(path),Source=source,DPI=DPI))
    m=tables['overall_metrics'];d=tables['risk'];main=[method_name(REG,'Regression_Selected','Concentration_0.5'),method_name(REG,'Lag1_Baseline','Concentration_0.5'),method_name(REG,'Roll3_Baseline','Concentration_0.5'),method_name(MAIN,SINGLE_ROLE,'Native'),method_name(MAIN,BEST,'Native')];names=['Regression','lag1','roll3','Influent TP LR','Direct ML'];q=m.set_index('Method').loc[main]
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(len(q));width=.25
    for j,c in enumerate(['Recall','Specificity','Balanced_Accuracy']):ax.bar(x+(j-1)*width,q[c],width,label=c.replace('_',' '))
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=15);ax.set_ylim(0,1.05);ax.legend();ax.set_ylabel('Classification metric');save(fig,'classification_baseline_comparison.png','17_分类总体指标')
    struct=tables['structure_predictions'];_,st=summarize_predictions(struct);st=st[st.Model_Role.str.startswith('Structure_')];fig,ax=plt.subplots(figsize=(8,4));x=np.arange(5)
    for j,a in enumerate(ALGORITHMS):
        vals=[st.loc[st.Model_Role.eq('Structure_'+g+'_'+a),'ROC_AUC'].iloc[0] for g in GROUPS];ax.bar(x+(j-1)*.24,vals,.24,label=a)
    ax.set_xticks(x);ax.set_xticklabels(GROUPS);ax.set_ylim(0,1.05);ax.set_ylabel('Fold-weighted ROC-AUC');ax.legend();save(fig,'classification_structure_comparison.png','13_外层分类预测')
    fig,axes=plt.subplots(1,len(main),figsize=(14,3))
    for ax,(_,r),name in zip(axes,q.iterrows(),names):
        mat=np.array([[r.TN_cls,r.FP],[r.FN,r.TP_cls]],float);ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(1,mat.max()));ax.set_title(name,fontsize=9);ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.set_xlabel('Predicted');
        for i in range(2):
            for j in range(2):ax.text(j,i,str(int(mat[i,j])),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    axes[0].set_ylabel('Observed');save(fig,'tp_confusion_matrices.png','18_分类混淆矩阵')
    for typ in ['ROC','PR']:
        fig,axes=plt.subplots(1,5,figsize=(15,3.3),sharex=True,sharey=True);r=tables['roc_pr']
        for f,ax in enumerate(axes,1):
            for method,name in zip(main,names):
                v=r[(r.Method==method)&(r.Outer_Fold==f)&(r.Curve==typ)];ax.plot(v.X,v.Y,label=name,lw=1.2)
            if typ=='ROC':ax.plot([0,1],[0,1],'--',color='gray',lw=.7)
            else:
                p=r.loc[(r.Outer_Fold==f)&(r.Curve==typ),'Prevalence'];
                if len(p):ax.axhline(p.iloc[0],ls='--',color='gray',lw=.7)
            ax.set_title('Fold '+str(f));ax.set_xlim(0,1);ax.set_ylim(0,1.04);ax.set_xlabel('FPR' if typ=='ROC' else 'Recall')
        axes[0].set_ylabel('TPR' if typ=='ROC' else 'Precision');axes[-1].legend(fontsize=6,loc='best');save(fig,'tp_'+typ.lower()+'_curves.png','49_ROC与PR图数据')
    # Matched raw/calibrated probability bins: compare on common probability-capable folds only.
    fig,axes=plt.subplots(1,2,figsize=(8,4),sharex=True,sharey=True)
    for ax,role in zip(axes,[BEST,SINGLE_ROLE]):
        a=d[(d.Stream_ID==PROB)&(d.Model_Role==role)&(d.Threshold_Type=='Native')];b=d[(d.Stream_ID==PROB)&(d.Model_Role==role)&(d.Threshold_Type=='Calibrated_0.5')];v=a.merge(b,on=KEY,validate='one_to_one',suffixes=('_raw','_cal'));v=v[v.Evaluation_Probability_raw.notna()&v.Evaluation_Probability_cal.notna()]
        for suffix,title in [('raw','Native'),('cal','Calibrated')]:
            p=v['Evaluation_Probability_'+suffix];y=v.Actual_Exceedance_raw;xb=[];yb=[];sizes=[]
            for i in range(5):
                ix=(p>=i/5)&((p<(i+1)/5) if i<4 else (p<=1));
                if ix.any():xb.append(p[ix].mean());yb.append(y[ix].mean());sizes.append(int(ix.sum()))
            ax.plot(xb,yb,'o-',label=title)
            for x0,y0,n in zip(xb,yb,sizes):ax.annotate(str(n),(x0,y0),fontsize=7)
        ax.plot([0,1],[0,1],'--',color='gray');ax.set_title(('Direct ML' if role==BEST else 'Influent TP LR')+'; n='+str(len(v)));ax.set_xlabel('Predicted probability');ax.legend(fontsize=8);ax.set_xlim(0,1);ax.set_ylim(0,1)
    axes[0].set_ylabel('Observed exceedance fraction');save(fig,'tp_probability_calibration.png','35_TP分类风险接口（共同有效概率）')
    fig,axes=plt.subplots(1,2,figsize=(9,4));tg=tables['threshold_grid'];tsel=tables['threshold_selection']
    for ax,role in zip(axes,[BEST,SINGLE_ROLE]):
        for f,v in tg[tg.Model_Role==role].groupby('Outer_Fold'):
            ax.plot(v.Specificity,v.Recall,label='Fold '+str(f));r=tsel[(tsel.Model_Role==role)&(tsel.Outer_Fold==f)]
            if len(r) and r.Status.iloc[0]=='SUCCESS':ax.scatter(r.Specificity,r.Recall,s=22)
        ax.axhline(.9,ls='--',color='gray');ax.set_title(role);ax.set_xlabel('Calibration specificity');ax.set_ylabel('Calibration recall');ax.set_xlim(0,1.03);ax.set_ylim(0,1.03);ax.legend(fontsize=7)
    save(fig,'tp_threshold_tradeoff.png','21_校准阈值搜索;22_阈值终选记录')
    fig,ax=plt.subplots(figsize=(8,4));f=tables['fold_metrics']
    for method,name in zip(main,names):v=f[f.Method==method];ax.plot(v.Outer_Fold,v.Balanced_Accuracy,'o-',label=name)
    ax.set_xticks(range(1,6));ax.set_ylim(0,1.05);ax.set_xlabel('Outer fold');ax.set_ylabel('Balanced accuracy');ax.legend(fontsize=8);save(fig,'tp_foldwise_classification.png','16_分类分折指标')
    fig,ax=plt.subplots(figsize=(10,4));s=tables['severity'];bins=['<=0.3','(0.3,0.5]','(0.5,0.7]','(0.7,1.0]','>1.0'];x=np.arange(len(bins))
    for j,(method,name) in enumerate(zip(main,names)):
        v=s[s.Method==method].set_index('Severity_Bin').reindex(bins);ax.bar(x+(j-2)*.15,v.FN+v.FP,.15,label=name)
    ax.set_xticks(x);ax.set_xticklabels(bins);ax.set_ylabel('False classifications (count)');ax.set_xlabel('Observed TP (mg/L)');ax.legend(fontsize=7);save(fig,'tp_severe_exceedance_diagnostics.png','32_严重超限诊断')
    fig,ax=plt.subplots(figsize=(8,4));sub=tables['ad_subgroups'];v=sub[(sub.Method==method_name(MAIN,BEST,'Native'))&(sub.Dimension=='AD_Low_Trust')];ax.bar(v.Level.astype(str),v.Balanced_Accuracy);ax.set_ylim(0,1.05);ax.set_xlabel('AD low trust');ax.set_ylabel('Balanced accuracy');
    for i,(_,r) in enumerate(v.iterrows()):
        if np.isfinite(r.Balanced_Accuracy):ax.text(i,r.Balanced_Accuracy,'n='+str(r.N),ha='center',va='bottom')
    save(fig,'tp_classification_ad.png','29_分类AD分层性能')
    fig,ax=plt.subplots(figsize=(9,4));bs=tables['comparisons'];v=bs[(bs.Block_Length==14)&(bs.Metric=='Balanced_Accuracy')&(bs.Comparison_Type=='Classification')];yy=np.arange(len(v));ax.axvline(0,ls='--',color='gray')
    for i,(_,r) in enumerate(v.iterrows()):ax.plot([r.CI_Lower,r.CI_Upper],[i,i],'-',color='steelblue');ax.scatter(r.Point_Estimate,i,color='steelblue')
    ax.set_yticks(yy);ax.set_yticklabels([x.split('|')[1] for x in v.Reference]);ax.set_xlabel('Direct ML minus reference balanced accuracy');save(fig,'tp_classification_bootstrap.png','30_统计比较汇总')
    return records


def write_workbook(path,tables):
    with pd.ExcelWriter(path,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        for key,sheet in SHEETS.items():
            d=tables.get(key,pd.DataFrame(columns=['No_records']))
            if not len(d.columns):d=pd.DataFrame(columns=['No_records'])
            require(len(d)<=1048575,'Excel超过行限制 '+sheet)
            d.to_excel(writer,sheet_name=sheet,index=False);ws=writer.sheets[sheet];ws.freeze_panes(1,0);ws.autofilter(0,0,len(d),len(d.columns)-1)
            ws.set_column(0,len(d.columns)-1,18)
            for j,c in enumerate(d.columns):
                if c in ('Model_ID','Method','Reference','Check','Warning','Detail','Params_JSON','Config_Value'):ws.set_column(j,j,45)


def verify_workbook(path,tables):
    from openpyxl import load_workbook
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        require(wb.sheetnames==list(SHEETS.values()),'Excel工作表身份错误')
        for k,s in SHEETS.items():
            ws=wb[s];d=tables.get(k,pd.DataFrame(columns=['No_records']));cols=list(d.columns) or ['No_records'];require(list(next(ws.iter_rows(min_row=1,max_row=1,values_only=True)))==cols and ws.max_row==len(d)+1,'Excel读回行列错误 '+s)
    finally:wb.close()
    v=pd.read_excel(path,sheet_name=SHEETS['risk'],engine='openpyxl');d=tables['risk']
    require(len(v)==len(d) and np.array_equal(v.Sample_ID,d.Sample_ID) and np.array_equal(v.Method,d.Method) and close(v.Actual_Exceedance,d.Actual_Exceedance) and close(v.Predicted_Exceedance,d.Predicted_Exceedance) and close(v.Evaluation_Probability,d.Evaluation_Probability),'风险接口Excel数值读回错误')
    f,o=summarize_predictions(v);orig=tables['overall_metrics'].set_index('Method').loc[o.Method]
    require(all(close(o[c],orig[c]) for c in ['Recall','Specificity','Balanced_Accuracy','ROC_AUC','AP','Brier_Score','Log_Loss','TP_cls','TN_cls','FP','FN']),'Excel总体指标复算不一致')


def load_classification_results(output_dir=OUTPUT_DIR,load_tables=True,verify_details=False,verify_models=False):
    d=Path(output_dir);m=read_json(d/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Interface_Version']==INTERFACE_VERSION and m['Script_Version']==VERSION and m['Config']['Mode']=='FORMAL','10尚未正式发布')
    require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'] and sha256_file(__file__)==m['Fingerprints']['TP_Risk_Classification_Script_SHA256'],'10文件或配置指纹错误')
    if verify_details:
        for r in m['Detail_Files'].values():require(sha256_file(d/r['File'])==r['SHA256'],'10明细指纹错误 '+r['File'])
    if verify_models:
        for r in m['Model_Packages']:require(sha256_file(d/r['File'])==r['SHA256'],'10模型指纹错误 '+r['File'])
    if not load_tables:return m
    return pd.read_excel(d/WORKBOOK,sheet_name=[SHEETS[k] for k in ['risk','overall_metrics','fold_metrics','bootstrap','training_reference','ad_threshold','cal_params','threshold_selection','common_probability']],engine='openpyxl'),m


def load_classification_package(stream,outer_fold,output_dir=OUTPUT_DIR,manifest=None):
    d=Path(output_dir);m=manifest if manifest is not None else load_classification_results(d,load_tables=False);require(m['Run_Status']=='SUCCESS' and m['Config']['Mode']=='FORMAL','非正式模型包')
    rs=[r for r in m['Model_Packages'] if r['Stream_ID']==stream and r['Outer_Fold']==outer_fold];require(len(rs)==1,'模型包身份不唯一');r=rs[0];p=d/r['File'];require(sha256_file(p)==r['SHA256'],'模型包指纹错误');pkg=joblib.load(p)
    require(pkg['Interface_Version']==INTERFACE_VERSION and pkg['Stream_ID']==stream and pkg['Window']['Fold']==outer_fold,'模型包身份错误');return pkg


def self_tests(audit):
    audit.check('正式网格290',sum(len(build_classifier_grid()[a]) for g,a in structures())==290)
    y=np.array([0,0,1,1]);p=np.array([0,1,0,1]);s=np.array([.1,.8,.2,.9]);m=calculate_classification_metrics(y,p,s,s)
    audit.check('混淆矩阵正类约定',m['TN_cls']==m['FP']==m['FN']==m['TP_cls']==1 and close(m['Recall'],.5) and close(m['Balanced_Accuracy'],.5))
    m=calculate_classification_metrics([0,0],[0,0],[0,0]);audit.check('单类/分母为零',np.isnan(m['Recall']) and np.isnan(m['Precision']) and np.isnan(m['ROC_AUC']) and np.isnan(m['AP']) and np.isnan(m['Balanced_Accuracy']))
    audit.check('浓度阈值与概率阈值边界',not (.5>REF) and apply_classification_threshold([.5],.5)[0]==1 and _native([0.],'SVC')[0]==1)
    ca=fit_probability_calibrator(np.linspace(.1,.9,20),np.r_[np.zeros(10),np.ones(10)],ALGORITHMS[0]);audit.check('校准样本不足',ca['Status']=='Insufficient_calibration' and np.isnan(apply_probability_calibrator(ca,[.2,.8],ALGORITHMS[0])).all())
    y=np.r_[np.zeros(20),np.ones(20)];p=np.r_[np.linspace(.1,.35,20),np.linspace(.65,.95,20)];ca=fit_probability_calibrator(p,y,ALGORITHMS[0]);q=apply_probability_calibrator(ca,p,ALGORITHMS[0]);audit.check('Sigmoid单调及范围',ca['Status']=='SUCCESS' and ca['Slope']>0 and np.all(np.diff(q)>0) and ((q>=0)&(q<=1)).all())
    tr,grid=select_recall_threshold(p,y);audit.check('阈值并列选高',tr['Status']=='SUCCESS' and tr['Recall']>=.9 and tr['Threshold']==max(grid.loc[grid.Eligible&grid.Specificity.eq(tr['Specificity']),'Threshold']))
    tr,_=select_recall_threshold(np.zeros(len(y)),y);audit.check('Recall阈值不可达',tr['Status']=='Recall_Target_Unattainable' and np.isnan(tr['Threshold']))
    audit.check('校准器无效类别',fit_probability_calibrator(np.full(40,.1),np.r_[np.zeros(36),np.ones(4)],ALGORITHMS[0])['Status']=='Insufficient_calibration')
    audit.check('SVC无原始概率',close(calibration_score([-1.,2.],'SVC'),[-1.,2.]))
    rng=np.random.default_rng(5);y=np.array([0,1,1,0,1,0,0,1]);s=np.array([.2,.2,.6,.8,.3,.2,.6,.3]);W=rng.integers(0,4,(15,len(y)));a,b,n=_weighted_rank(y,s,W)
    for i,w in enumerate(W):
        ix=np.repeat(np.arange(len(y)),w);both=len(np.unique(y[ix]))==2
        audit.check('加权ROC/AP与逐样本复算 '+str(i),close(a[i],roc_auc_score(y[ix],s[ix]) if both else np.nan) and close(b[i],average_precision_score(y[ix],s[ix]) if both else np.nan))
    r=_fit(build_classifier_grid()[ALGORITHMS[0]][0],None,np.ones((5,1)),np.zeros(5,dtype=int),np.ones((2,1)));audit.check('单类别训练不拟合',r['Status']=='Single_class_constant' and r['Fit_Attempt']==0 and (r['Score']==0).all())
    c=build_classifier_grid()[ALGORITHMS[2]][1];_,weight=build_classifier(c,np.array([0,0,0,1]),SEEDS[0]);audit.check('XGB类别权重仅训练',weight==3.)


def run(args):
    started=time.time();fmt=args.detail_format;require(args.jobs>=1,'jobs必须为正');require(args.smoke_test or args.self_test or fmt=='parquet','正式运行必须使用Parquet明细')
    versions=check_dependencies(fmt);audit=Audit();self_tests(audit)
    if args.self_test:
        with tempfile.TemporaryDirectory() as t:
            save_detail(pd.DataFrame({'ID':[1,2],'Value':[.2,np.nan]}),Path(t)/('test.'+fmt),fmt)
        LOG.info('SELF_TEST PASS: %d checks',len(audit.rows));return
    root=Path(args.root).resolve();ctx=load_project_context(root,audit,versions,strict_environment=not args.smoke_test);frame=build_tp_labels(ctx['data'][TARGET]);outer=ctx['outer_windows'];calwins=ctx['um_module'].make_calibration_windows(ctx['days'],outer)
    expected=frame[frame[DAY]>=349];audit.check('634/340及真实标签',len(frame)==634 and len(expected)==340 and labels(expected).sum()==194)
    smoke=args.smoke_test;grid=build_classifier_grid(smoke);repeats=20 if smoke else REPEATS;blocks=BLOCKS
    config=dict(Mode='SMOKE_TEST' if smoke else 'FORMAL',Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Target=TARGET,Reference_mg_L=REF,Calendar_Days=ctx['days'],Outer_Windows=outer,Calibration_Windows=calwins,Feature_Groups={g:ctx['pre'].get_feature_columns(TARGET,g) for g in GROUPS+[SINGLE]},Classifier_Grid=grid,Random_Seeds=SEEDS,Shortlist_N=3,Selection='Within-fold ROC-AUC weighted by valid N; AP then feature count Candidate_ID group algorithm; >=2 evaluable two-class folds; failed candidate excluded',Tie_Tolerance=TIE,Main_Native_Threshold='LR/XGB >=0.5; SVC >=0; concentration >0.5',Probability_Calibration='Separate proper training; fixed L2 sigmoid C=1 unweighted; logit clipped probability or SVC score',Probability_Clip=EPS,Minimum_Calibration_N=MIN_CAL,Minimum_Class_N=MIN_CLASS,Recall_Target=RECALL_TARGET,Threshold_Grid=THRESHOLDS.tolist(),Threshold_Rule='maximize specificity subject to calibration recall >=0.90; tie higher threshold',Block_Lengths=blocks,Main_Block=14,Bootstrap_Repeats=repeats,Bootstrap_Seed=SEED,Bootstrap='04 noncircular within-fold calendar blocks; fixed predictions; paired common valid outputs per metric family; no refit; exploratory percentile intervals',AD='06 corresponding train only, P95 main; no exclusion from primary metrics',Time_Availability_Status=TIME_STATUS,Deployment_Status=DEPLOYMENT_STATUS,Detail_Format=fmt,Figures_Enabled=not args.no_figures,Jobs=args.jobs,Upstream_Regression_Refit_Count=0,Formal_Outer_Test_Used_For_Selection=False,No_SMOTE=True)
    hashes=dict(ctx['hashes'],TP_Risk_Classification_Script_SHA256=sha256_file(__file__));signature=fingerprint(dict(Config=config,Fingerprints=hashes,Dependency_Versions=versions))
    destination=root/'outputs'/('10_TP_risk_classification_smoke' if smoke else '10_TP_risk_classification');destination.parent.mkdir(parents=True,exist_ok=True)
    cache=destination/'checkpoints';cache.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=destination.name+'_staging_',dir=str(destination.parent)));rows=defaultdict(list);paths=[];inner_meta=[];packages=[];counts=defaultdict(int);resumed=[]
    try:
        (stage/'models').mkdir();reg=build_regression_risk_predictions(ctx,frame,outer,rows,audit);add(rows,'risk',reg)
        for stream,windows in [(MAIN,outer),(PROB,calwins)]:
            for w in windows:
                name=_unit_name(stream,w);r,p,m,reused=unit_cache(cache,name,signature,fmt,args.resume,lambda:fit_unit(ctx,frame,w,stream,grid,args.jobs,smoke));paths.append(p);inner_meta.append(m)
                if reused:resumed.append(name)
                for k,v in r['tables'].items():add(rows,k,v)
                for k,v in r['counts'].items():counts[k]+=v
                for a in r['checks']:audit.check(name+' '+a['Check'],a['Status']=='PASS',a['Detail'])
                pkg=r['package'];pkg['Run_Fingerprint']=signature;pkg['Fingerprints']=hashes;pkg['Dependency_Versions']=versions
                model=stage/'models'/(name+'.joblib');joblib.dump(pkg,model,compress=3);loaded=joblib.load(model);verify_package(ctx,loaded,r['tables'],frame,audit)
                packages.append(dict(Stream_ID=stream,Outer_Fold=w['Fold'],File='models/'+model.name,SHA256=sha256_file(model),Model_Count=len(pkg['Models']),Training_Sample_Hash=pkg['Training_Sample_Hash'],Calibration_Sample_Hash=pkg['Calibration_Sample_Hash'],Readback_Verified=True))
        tables=collect(rows);risk=tables['risk'];validate_risk_interface(risk,frame,outer,audit)
        tables['samples']=frame_identity(frame);tables['samples']['Lag1_Source_ID']=frame.Lag1_Source_ID.to_numpy();tables['samples']['Lag1_Age_Days']=frame.Lag1_Age_Days.to_numpy()
        tables['config']=pd.DataFrame([dict(Config_Key=k,Config_Value=jsonstr(v)) for k,v in config.items()]);tables['features']=pd.DataFrame([dict(Feature_Group=g,Feature_Index=i,Feature=c) for g,cols in config['Feature_Groups'].items() for i,c in enumerate(cols,1)]);tables['grid']=pd.DataFrame([dict(Algorithm=a,Candidate_ID=c['Candidate_ID'],Params_JSON=jsonstr(c['Params'])) for a,cs in grid.items() for c in cs]);tables['model_index']=pd.DataFrame(packages)
        tables['best_main']=risk[(risk.Stream_ID==MAIN)&(risk.Model_Role==BEST)].copy();tables['prob_predictions']=risk[risk.Stream_ID==PROB].copy();tables['ad_detail']=risk[KEY+['Method','Stream_ID','Model_ID','Training_Sample_Hash','Calibration_Sample_Hash','Preprocessor_ID','Operation_AD_Reference_ID','Model_AD_Reference_ID']+[c for c in risk if c.startswith(('Op_','Model_Distance','Model_Support','Model_Constant','Model_Out','Model_Neighbor','Model_Nearest'))]+['Imputation_Flag','AD_Low_Trust','Constant_Level_Novelty']].copy()
        # Structure and role metrics both persisted; avoid duplicate single-model alias.
        combined=pd.concat([risk,tables['structure_predictions'][tables['structure_predictions'].Model_Role!=SINGLE_ROLE]],ignore_index=True,sort=False)
        tables['fold_metrics'],tables['overall_metrics']=summarize_predictions(combined)
        allm=pd.concat([tables['fold_metrics'],tables['overall_metrics']],ignore_index=True,sort=False);tables['confusion']=allm[['Method','Outer_Fold','N','Valid_Class_N','TP_cls','TN_cls','FP','FN']].copy();tables['prob_metrics']=allm[allm.Stream_ID==PROB].copy();tables['prob_threshold_metrics']=tables['prob_metrics'][tables['prob_metrics'].Threshold_Type.isin(['Calibrated_0.5','Recall_Target'])].copy()
        tables['reliability']=reliability_table(risk);tables['ad_subgroups']=subgroup_table(risk);tables['severity'],tables['severity_detail']=severity_table(risk);tables['roc_pr']=roc_pr_data(risk);tables['common_probability']=common_probability_table(risk)
        drift=tables['prob_metrics'][(tables['prob_metrics'].Threshold_Type=='Calibrated_0.5')&(tables['prob_metrics'].Outer_Fold>0)].copy();drift=drift.merge(tables['classes'].query("Stream_ID == @PROB and Data_Role == 'Calibration'")[['Outer_Fold','Prevalence']].rename(columns={'Prevalence':'Calibration_Prevalence'}),on='Outer_Fold',validate='many_to_one');drift=drift.merge(tables['classes'].query("Stream_ID == @PROB and Data_Role == 'Proper_Train'")[['Outer_Fold','Prevalence']].rename(columns={'Prevalence':'Proper_Prevalence'}),on='Outer_Fold',validate='many_to_one');tables['drift']=drift
        bs,bd,draws=run_classification_bootstrap(ctx['ab'],risk,outer,repeats,blocks,audit);tables['bootstrap']=bs;tables['comparisons']=bs[bs.Reference.ne('')].copy();tables['bootstrap_draws']=draws
        detail_files={};detail_files['inner']=combine_details(paths,stage/('classification_inner_predictions.'+fmt),fmt,sum(m['Rows'] for m in inner_meta),inner_meta[0]['Columns']);detail_files['bootstrap']=save_detail(bd,stage/('classification_bootstrap_detail.'+fmt),fmt)
        # Independent point/CI checks for saved summary and per-repetition detail.
        for (block,method,ref,kind,metric),v in bd.groupby(['Block_Length','Method','Reference','Comparison_Type','Metric'],dropna=False):
            q=bs[(bs.Block_Length==block)&(bs.Method==method)&(bs.Reference==ref)&(bs.Comparison_Type==kind)&(bs.Metric==metric)];a=v.Value.dropna();bounds=np.quantile(a,[.025,.975]) if len(a) else [np.nan,np.nan];require(len(q)==1 and q.Valid_Repeats.iloc[0]==len(a) and close(bounds,q[['CI_Lower','CI_Upper']].iloc[0]),'Bootstrap汇总复算错误')
        audit.check('全部Bootstrap经验区间复算',True,len(bs))
        for _,r in bs[(bs.Reference=='')&(bs.Block_Length==14)].iterrows():
            q=tables['overall_metrics'][tables['overall_metrics'].Method==r.Method];require(len(q)==1 and close(r.Point_Estimate,q[r.Metric].iloc[0]),'Bootstrap原始点估计不一致 '+str(r.Method)+' '+str(r.Metric))
        audit.check('Bootstrap点估计与总体分类指标一致',True)
        if not smoke:audit.check('正式160个结构终选',len(tables['selection'])==160);audit.check('正式训练规模',counts['Initial']==8700 and counts['Extra']==1800,counts)
        figures=[] if args.no_figures else draw_figures(stage,tables);tables['figure_index']=pd.DataFrame(figures,columns=['File','SHA256','Source','DPI']);tables['detail_index']=pd.DataFrame([{**r,'Dataset':k,'Columns':jsonstr(r['Columns']),'Data_Types':jsonstr(r['Data_Types'])} for k,r in detail_files.items()]);audit.check('所有输入文件未改变',all(sha256_file(p)==ctx['hashes'][k] for k,p in ctx['paths'].items()));tables['audit']=pd.DataFrame(audit.rows)
        book=stage/WORKBOOK;write_workbook(book,tables);verify_workbook(book,tables)
        manifest=dict(Run_Status='SMOKE_TEST' if smoke else 'SUCCESS',Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Run_UTC=datetime.now(timezone.utc).isoformat(),Config=config,Config_Fingerprint=fingerprint(config),Fingerprints=hashes,Input_Paths={k:str(v) for k,v in ctx['paths'].items()},Run_Fingerprint=signature,Dependency_Versions=versions,Workbook_SHA256=sha256_file(book),Output_Workbook=str(destination/WORKBOOK),Structure_Selection_Count=len(tables['selection']),Initial_Fit_Count=counts['Initial'],Extra_Seed_Fit_Count=counts['Extra'],Final_Estimator_Fit_Count=counts['Final'],Calibration_Fit_Count=counts['Calibration'],Actual_Fit_Count=sum(counts.values()),Regression_Refit_Count=0,TP_Risk_Interface_Count=len(risk),Outer_Sample_Count=len(expected),Risk_Method_Count=risk.Method.nunique(),Model_Packages=packages,Detail_Files=detail_files,Figures=figures,Worksheet_Rows={SHEETS[k]:len(tables.get(k,[])) for k in SHEETS},Check_Count=len(audit.rows),Readback_Verified=True,Readback_Scope='Model scores and calibrated probabilities, AD identity, Excel risk interface and metrics, detail schema and row counts, bootstrap summary',Resume_Enabled=args.resume,Resumed_Units=resumed,Checkpoint_Directory=str(cache),Elapsed_Seconds=time.time()-started)
        atomic_json(stage/MANIFEST,manifest)
        # Publish only a verified complete run; carry checkpoints into the new output directory.
        # If publication fails, restore both the previous results and the checkpoints.
        backup=destination.with_name(destination.name+'_backup_'+datetime.now().strftime('%Y%m%d%H%M%S%f'))
        if destination.exists():os.replace(destination,backup)
        checkpoint_moved=False
        try:
            os.replace(backup/'checkpoints',stage/'checkpoints');checkpoint_moved=True
            os.replace(stage,destination)
        except Exception:
            if checkpoint_moved:os.replace(stage/'checkpoints',backup/'checkpoints')
            if backup.exists():os.replace(backup,destination)
            raise
        # On a first run the backup contained only checkpoints, so no empty backup is needed.
        if backup.exists() and not any(backup.iterdir()):backup.rmdir()
        LOG.info('Published %s (%s), fit count %s',destination,manifest['Run_Status'],dict(counts));LOG.info('Previous results, if any, preserved at %s',backup)
    except Exception:
        LOG.exception('10未发布正式结果，暂存目录保留：%s；有效断点：%s',stage,cache);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--jobs',type=int,default=4);parser.add_argument('--resume',action='store_true');parser.add_argument('--no-figures',action='store_true');parser.add_argument('--smoke-test',action='store_true');parser.add_argument('--self-test',action='store_true');parser.add_argument('--detail-format',choices=['parquet','csv.gz'],default='parquet');args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    run(args)

if __name__=='__main__':main()
