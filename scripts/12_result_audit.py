# -*- coding: utf-8 -*-
"""A2O 12: independent result audit and manuscript evidence consolidation.
Python 3.8+. Run only against trusted, locally generated 01--11 files.
Public distribution omits internal manuscript-preparation tables.
No fitting, parameter/threshold reselection, or upstream writes. Formal mode
requires all registered files, including models and Parquet. --review-flat is
an explicitly incomplete attachment review, never a formal release.
"""
from __future__ import annotations
import argparse, hashlib, json, logging, math, os, platform, shutil, sys, tempfile, time
from pathlib import Path, PureWindowsPath
from datetime import datetime, timezone
from collections import OrderedDict
from functools import cmp_to_key
import importlib.util
import importlib.metadata
for _env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_env,'1')
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, average_precision_score

VERSION='A2O_12_result_audit_v1.0.1-public'
INTERFACE_VERSION='A2O_result_audit_interface_v1'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUT='12_result_audit'; BOOK='A2O_全流程审计与论文结果汇总.xlsx'; MANIFEST='result_audit_manifest.json'
TARGETS=['eff.TP','eff.TN','eff.NH4+-N','eff.COD']; SHORT=dict(zip(TARGETS,['TP','TN','NH4','COD'])); LIMITS=dict(zip(TARGETS,[.5,15.,5.,50.]))
ID='样本序号'; DAY='Calendar_Day'; TP=TARGETS[0]; OP=['Aerobic_DO','Anaerobic_Feed_Fraction','HRT','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
WINDOWS=[(348,349,417),(417,418,487),(487,488,557),(557,558,626),(626,627,696)]
PROPER=[278,333,389,445,500]; LENGTHS=[69,70,70,69,70]; DAYS=np.arange(349,697); FOLDS=np.repeat(np.arange(1,6),LENGTHS)
SEED=20260620; BLOCKS=[7,14,28]; REPEATS=2000; TOL=1e-9; PRED_TOL=1e-10; DPI=600
REGISTRY=[('01_data_audit','audit','A2O_数据审计与工况分析结果.xlsx','Audit'),('02_preprocessing','preprocessing','A2O_动态数据与特征构建结果.xlsx','Preprocessing'),('03_nested_validation','nested_validation','A2O_嵌套时间验证结果.xlsx','Nested'),('04_ablation_baseline','ablation_baseline','A2O_特征消融与基线统计检验结果.xlsx','Ablation'),('05_model_freeze','model_freeze','A2O_最终模型固化与复现结果.xlsx','Model_Freeze'),('06_generalization_ad','generalization_ad','A2O_跨工况泛化与适用域分析结果.xlsx','Generalization'),('07_prediction_uncertainty','prediction_uncertainty','A2O_预测不确定性与预测区间分析结果.xlsx','Prediction_Uncertainty'),('08_model_interpretation','model_interpretation','A2O_模型解释与特征贡献稳定性分析结果.xlsx','Model_Interpretation'),('09_conditional_response','conditional_response','A2O_条件响应分析结果.xlsx','Conditional_Response'),('10_TP_risk_classification','TP_risk_classification','A2O_TP超限风险分类分析结果.xlsx','TP_Risk_Classification'),('11_risk_stratification','risk_stratification','A2O_风险分层与综合验证结果.xlsx','Risk_Stratification')]
CONTRASTS={'Delta_M0':{'F0':1,'F1':-1},'Delta_M1':{'F2':1,'F3':-1},'Delta_H0':{'F0':1,'F2':-1},'Delta_H1':{'F1':1,'F3':-1},'I':{'F1':1,'F2':1,'F0':-1,'F3':-1},'Delta_Raw':{'H-only':1,'F2':-1},'Delta_Hist_Lag1':{'lag1':1,'H-only':-1},'Delta_Hist_Roll3':{'roll3':1,'H-only':-1},'ML_vs_lag1':{'lag1':1,'Best_ML':-1},'ML_vs_roll3':{'roll3':1,'Best_ML':-1}}
LOG=logging.getLogger('A2O12')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def js(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def fp(x):return hashlib.sha256(js(x).encode('utf-8')).hexdigest()
def close(a,b,tol=TOL):
    try:
        a,b=np.asarray(a,float),np.asarray(b,float)
        return a.shape==b.shape and np.allclose(a,b,atol=tol,rtol=tol,equal_nan=True)
    except (ValueError,TypeError):return False
def div(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
def finite_quantile(x,q):
    a=np.asarray(x,float);a=a[np.isfinite(a)];return np.quantile(a,q) if len(a) else np.full(np.asarray(q).shape,np.nan)
def bools(x):
    s=pd.Series(x);assert s.dropna().isin([True,False,0,1]).all(),'invalid boolean';return s.fillna(False).astype(bool).to_numpy()
def require(ok,msg):
    if not bool(ok):raise ValueError(msg)
def keys(d,cs):return [tuple(x) for x in d[cs].itertuples(index=False,name=None)]
def identity_frame(d):
    return d.rename(columns={ID:'Sample_ID'}).assign(Date=lambda x:pd.to_datetime(x.Date))[['Sample_ID','Date',DAY]].sort_values(DAY).reset_index(drop=True)
def same_identity(a,b):return identity_frame(a).equals(identity_frame(b))
def clean_text(x):return '' if pd.isna(x) else str(x)
def arr(x):return np.asarray(x,float)
class Audit:
    def __init__(self):self.rows=[];self.numbers=[];self.files=[];self.packages=[];self.details=[];self.lineage=[];self.figures=[];self.source_tables=[]
    def add(self,m,name,status,detail='',critical=True):
        self.rows.append(dict(Module=str(m),Check=name,Status=status,Critical=critical,Detail=str(detail)[:4000]))
        if status in ['FAIL','NOT_RUN']:LOG.warning('%s %s %s: %s',m,status,name,str(detail)[:300])
    def check(self,m,name,ok,detail='',critical=True):self.add(m,name,'PASS' if bool(ok) else 'FAIL',detail,critical)
    def number(self,m,name,expected,actual,tol=TOL):
        a,b=arr(expected),arr(actual);ok=close(a,b,tol);delta=np.abs(a-b) if a.shape==b.shape else np.array([np.nan]);v=delta[np.isfinite(delta)]
        self.numbers.append(dict(Module=str(m),Check=name,N=int(a.size),Max_Abs_Diff=float(v.max()) if len(v) else np.nan,Tolerance=tol,Status='PASS' if ok else 'FAIL'))
        self.check(m,name,ok,'numeric elements='+str(a.size))
    def task(self,m,name,fun):
        LOG.info('%s %s',m,name)
        try:fun()
        except Exception as e:self.add(m,name,'FAIL',type(e).__name__+': '+str(e))
    def compare(self,m,name,saved,calc,ks,cols,tol=TOL):
        require(not saved.duplicated(ks).any() and not calc.duplicated(ks).any(),name+' duplicate keys')
        c=[v for v in cols if v in saved and v in calc];require(c,name+' no comparable fields')
        j=saved[ks+c].merge(calc[ks+c],on=ks,how='outer',indicator=True,suffixes=('_saved','_calc'),validate='one_to_one')
        self.check(m,name+' keys',j._merge.eq('both').all(),f'{len(saved)} vs {len(calc)}')
        q=j[j._merge=='both'];require(len(q)>0,name+' no matched rows');self.number(m,name,q[[v+'_saved' for v in c]],q[[v+'_calc' for v in c]],tol)
    def status(self,review=False):
        if review:return 'REVIEW_FAILED' if any(r['Status']=='FAIL' and r['Critical'] for r in self.rows) else 'REVIEW_INCOMPLETE'
        if any(r['Critical'] and r['Status'] in ['FAIL','NOT_RUN'] for r in self.rows):return 'FAIL'
        return 'PASS_WITH_LIMITATIONS'

class Project:
    def __init__(self,root,audit,review=False):
        self.root=Path(root).resolve();self.a=audit;self.review=review;self.paths={};self.m={};self.h={};self.cache={};self.books={};self.mods={};self.detail_paths={};self.raw=self.root/'数据总表.xlsx';self.frames={};self.data={};self.ready={}
        for i,(dirname,stem,book,prefix) in enumerate(REGISTRY,1):
            d=self.root if review else self.root/'outputs'/dirname
            mp=d/(stem+'_manifest.json');sp=(self.root if review else self.root/'scripts')/(dirname+'.py')
            if review and i==10:sp=self.root/'modified_10'/sp.name
            wp=d/book
            if review and mp.exists():
                manifest=json.loads(mp.read_text(encoding='utf-8'));want=manifest.get('Workbook_SHA256')
                for p in [wp,wp.with_name(wp.stem+'(1)'+wp.suffix)]:
                    if p.exists() and sha(p)==want:wp=p;break
            self.paths[i]={'dir':d,'manifest':mp,'script':sp,'book':wp,'prefix':prefix}
    def digest(self,p):
        p=Path(p)
        if p not in self.h:self.h[p]=sha(p)
        return self.h[p]
    def file(self,i,kind,p,expected,mandatory=True):
        p=Path(p);exists=p.is_file();actual=self.digest(p) if exists else '';ok=exists and bool(expected) and actual==expected
        status='PASS' if ok else ('NOT_RUN' if not exists and self.review else 'FAIL')
        self.a.files.append(dict(Module=i,File_Type=kind,Path=str(p),Expected_SHA256=expected,Actual_SHA256=actual,Status=status))
        self.a.add(i,'file '+kind+' '+p.name,status,critical=mandatory)
        return ok
    def getpath(self,i,rel):
        p=self.paths[i]['dir']/Path(str(rel).replace('\\','/'));require(p.resolve().is_relative_to(self.paths[i]['dir'].resolve()) if sys.version_info>=(3,9) else os.path.commonpath([str(p.resolve()),str(self.paths[i]['dir'].resolve())])==str(self.paths[i]['dir'].resolve()),'manifest path escapes module directory')
        if self.review and not p.exists():p=self.root/PureWindowsPath(str(rel)).name
        return p
    def sheet(self,i,n,cols=None,cache=True):
        k=(i,n,tuple(cols or []))
        if k in self.cache:return self.cache[k]
        if i not in self.books:self.books[i]=pd.ExcelFile(self.paths[i]['book'],engine='openpyxl')
        names=[s for s in self.books[i].sheet_names if s.startswith(str(n).zfill(2)+'_')]
        require(len(names)==1,f'{i} sheet {n} absent or ambiguous');d=pd.read_excel(self.books[i],sheet_name=names[0],usecols=cols)
        if cache:self.cache[k]=d
        return d
    def release(self,i):
        for k in list(self.cache):
            if k[0]==i:del self.cache[k]
        if i in self.books:self.books.pop(i).close()
    def source(self,i,n):
        if i not in self.books:self.books[i]=pd.ExcelFile(self.paths[i]['book'],engine='openpyxl')
        return next(s for s in self.books[i].sheet_names if s.startswith(str(n).zfill(2)+'_'))
    def module(self,i):
        if i in self.mods:return self.mods[i]
        require(self.ready.get(i,False),f'unsafe script {i} not verified');p=self.paths[i]['script'];spec=importlib.util.spec_from_file_location('a2o12_stage_'+str(i),str(p));m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
        # Older modules use lazy numpy/pandas imports.
        if getattr(m,'np',np) is None:m.np=np
        if getattr(m,'pd',pd) is None:m.pd=pd
        self.mods[i]=m;return m
    def detail(self,i,k,columns=None):
        import pyarrow.parquet as pq
        r=self.m[i]['Detail_Files'][k];p=self.detail_paths[(i,k)];cols=columns or r['Columns'];filters=[(r['Dataset_Column'],'=',r['Dataset_Value'])] if r.get('Dataset_Column') else None
        return pq.read_table(p,columns=cols,filters=filters).to_pandas()
    def gate(self):
        import openpyxl
        # Registry first: all paths are derived from local root, not arbitrary manifest paths.
        for i,p in self.paths.items():
            try:
                m=json.loads(p['manifest'].read_text(encoding='utf-8'));self.digest(p['manifest']);self.m[i]=m;self.a.check(i,'formal status',m['Run_Status']=='SUCCESS' and m.get('Readback_Verified') is True and m['Config'].get('Mode','FORMAL')=='FORMAL')
                self.a.check(i,'config fingerprint',fp(m['Config'])==m['Config_Fingerprint'])
                sf=m.get('Script_SHA256') or m.get('Fingerprints',{}).get('Script_SHA256' if i==3 else p['prefix']+'_Script_SHA256')
                s=self.file(i,'Script',p['script'],sf);w=self.file(i,'Workbook',p['book'],m['Workbook_SHA256']);self.ready[i]=s and w
                if not self.ready[i]:continue
                book=openpyxl.load_workbook(p['book'],read_only=True,data_only=True)
                try:
                    rows=m.get('Worksheet_Rows',{});self.a.check(i,'worksheet row counts',all(k in book.sheetnames and book[k].max_row==v+1 for k,v in rows.items()),str(len(rows)))
                finally:book.close()
                for r in m.get('Model_Packages',[]):self.file(i,'Frozen model',self.getpath(i,r['File']),r['SHA256'])
                for r in m.get('Figures',[]):
                    name=r.get('File',r.get('file',r.get('Figure')));self.file(i,'Figure',self.getpath(i,name),r['SHA256'])
                for k,r in m.get('Detail_Files',{}).items():
                    f=self.getpath(i,r['File']);self.detail_paths[(i,k)]=f;self.file(i,'Detail '+k,f,r['SHA256'])
                if 'Inner_Predictions_File' in m:
                    f=self.getpath(i,m['Inner_Predictions_File']);self.detail_paths[(i,'inner')]=f;self.file(i,'Inner predictions',f,m['Inner_Predictions_SHA256'])
            except Exception as e:self.a.add(i,'manifest/registry','FAIL',repr(e))
        self.file(1,'Raw data',self.raw,self.m[1]['Raw_Data_SHA256'])
        # Resolve all hash references, including nested 03/05 model identities.
        known={'Raw_Data_SHA256':self.raw,'Script_SHA256':self.paths[3]['script']}
        for i,p in self.paths.items():
            for typ,field in [('Script','script'),('Workbook','book'),('Manifest','manifest')]:known[p['prefix']+'_'+typ+'_SHA256']=p[field]
            for r in self.m.get(i,{}).get('Model_Packages',[]):
                if i==3:known['Outer_Model_'+SHORT[r['Target']]+'_'+str(r['Outer_Fold'])]=self.getpath(i,r['File'])
                if i==5:known['Full_Model_'+SHORT[r['Target']]]=self.getpath(i,r['File'])
            for j,r in enumerate(self.m.get(i,{}).get('Model_Packages',[]),1):
                if i==10:known['10_Model_'+str(j)]=self.getpath(i,r['File'])
            for k in self.m.get(i,{}).get('Detail_Files',{}):known[f'{i:02d}_Detail_'+k]=self.detail_paths[(i,k)]
        for i,m in self.m.items():
            fs=dict(m.get('Fingerprints',m.get('Input_Fingerprints',{})))
            if i==2:fs.update({k:m[k] for k in ['Audit_Workbook_SHA256','Audit_Manifest_SHA256','Audit_Script_SHA256','Raw_Data_SHA256']})
            for k,v in fs.items():
                if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):continue
                if k in ['Config_Fingerprint','Time_Window_Fingerprint']:continue
                p=known.get(k)
                if p is None and k in m.get('Input_Paths',{}):
                    original=PureWindowsPath(m['Input_Paths'][k]);parts=original.parts
                    if 'outputs' in parts:p=self.root.joinpath(*parts[parts.index('outputs'):])
                    elif 'scripts' in parts:p=self.root/'scripts'/original.name
                    if self.review:p=self.root/original.name
                ok=p is not None and p.is_file() and self.digest(p)==v
                stat='PASS' if ok else ('NOT_RUN' if self.review and (p is None or not p.exists()) else 'FAIL')
                self.a.lineage.append(dict(Module=i,Reference=k,Expected_SHA256=v,Actual_Path=str(p),Status=stat));self.a.add(i,'lineage '+k,stat)
        if not self.review:
            self.a.check(11,'latest 11 interface',self.m[11]['Interface_Version']=='A2O_risk_stratification_interface_v2' and len({r['File'] for r in self.m[11]['Detail_Files'].values()})==1 and all(r.get('Dataset_Column')=='Detail_Dataset' for r in self.m[11]['Detail_Files'].values()))
            self.a.check(11,'PNG-only',len(self.m[11]['Figures'])==10 and all(r['Figure'].endswith('.png') for r in self.m[11]['Figures']))
        self.a.check(12,'frozen package count',sum(len(m.get('Model_Packages',[])) for m in self.m.values())==90)
        # Check exact input bytes before any trusted joblib load; a formal failure blocks computations.
        if not self.review:require(not any(r['Status']=='FAIL' and r['Critical'] for r in self.a.rows),'input lineage failed; see audit report')
    def scan_details(self):
        try:import pyarrow.parquet as pq
        except ImportError:
            self.a.add(12,'Parquet parsing','NOT_RUN','pyarrow missing');return
        for (i,k),p in self.detail_paths.items():
            if not p.exists():continue
            try:
                m=self.m[i];r=m.get('Detail_Files',{}).get(k)
                f=pq.ParquetFile(p);n=f.metadata.num_rows
                if r is not None and r.get('Dataset_Column'):
                    d=pq.read_table(p,columns=[r['Dataset_Column']],filters=[(r['Dataset_Column'],'=',r['Dataset_Value'])]);n=len(d)
                expected=r['Rows'] if r is not None else m['Inner_Predictions_Rows'];self.a.check(i,k+' Parquet rows',n==expected)
                if r and 'Columns' in r:self.a.check(i,k+' Parquet schema',all(c in f.schema_arrow.names for c in r['Columns']))
                if r and 'Data_Types' in r:self.a.check(i,k+' Arrow types',[str(f.schema_arrow.field(c).type) for c in r['Columns']]==r['Data_Types'])
                self.a.details.append(dict(Module=i,Dataset=k,Path=str(p),Rows=n,Expected_Rows=expected,Status='PASS' if n==expected else 'FAIL'))
            except Exception as e:self.a.add(i,'Parquet '+k,'FAIL',repr(e))

# Independent numerical primitives. No upstream metrics are called.
def regression(y,p):
    y,p=arr(y),arr(p);mask=np.isfinite(y)&np.isfinite(p);e=p[mask]-y[mask];yy=y[mask];n=len(e);sse=np.sum(e**2);sae=np.sum(abs(e));sst=np.sum((yy-yy.mean())**2) if n else 0
    return dict(N=len(y),Valid_Prediction_N=n,Prediction_Coverage=n/len(y) if len(y) else np.nan,Negative_Prediction_N=int((p[mask]<0).sum()),RMSE=float(np.sqrt(div(sse,n))),MAE=float(div(sae,n)),R2=1-sse/sst if n>1 and sst>0 else np.nan,Bias=e.mean() if n else np.nan,SSE=sse,SAE=sae)
def intervals(y,l,u,level):
    y,l,u=map(arr,(y,l,u));valid=np.isfinite(y)&np.isfinite(l)&np.isfinite(u)&(l<=u);y,l,u=y[valid],l[valid],u[valid];w=u-l;low=y<l;high=y>u;covered=~(low|high);sc=w+200/(100-level)*(np.maximum(l-y,0)+np.maximum(y-u,0));return dict(N=len(valid),Valid_Interval_N=len(y),Interval_Availability=valid.mean(),PICP=covered.mean(),Coverage_Gap=covered.mean()-level/100,MPIW=w.mean(),Median_Width=np.median(w) if len(w) else np.nan,Width_P95=finite_quantile(w,.95),Mean_Interval_Score=sc.mean(),Covered_N=covered.sum(),Lower_Miss_N=low.sum(),Upper_Miss_N=high.sum(),Lower_Miss_Rate=low.mean(),Upper_Miss_Rate=high.mean())
def count_metrics(tn,fp_,fn,tp):
    r=div(tp,tp+fn);s=div(tn,tn+fp_);return dict(Recall=r,FNR=div(fn,tp+fn),Specificity=s,FPR=div(fp_,tn+fp_),Precision=div(tp,tp+fp_),NPV=div(tn,tn+fn),F1=div(2*tp,2*tp+fp_+fn),Balanced_Accuracy=(r+s)/2,Accuracy=div(tp+tn,tn+fp_+fn+tp))
def weighted_binary(a,fold,w):
    y,p,s,q=map(arr,a);v=np.isfinite(y)&np.isfinite(p);cs=[w@((y==yy)&(p==pp)&v).astype(float) for yy,pp in [(0,0),(0,1),(1,0),(1,1)]];out=count_metrics(*cs);out.update(dict(zip(['TN_cls','FP','FN','TP_cls'],cs)))
    an=np.zeros(len(w));pn=an.copy();den=an.copy()
    for f in np.unique(fold):
        mask=np.isfinite(y)&np.isfinite(s)&(fold==f);yy=y[mask];ss=s[mask];ww=w[:,mask]
        if len(yy)==0:continue
        order=np.argsort(-ss,kind='mergesort');ss=ss[order];yy=yy[order];ww=ww[:,order];start=np.r_[0,np.where(np.diff(ss)!=0)[0]+1];pos=np.add.reduceat(ww*(yy==1),start,axis=1);neg=np.add.reduceat(ww*(yy==0),start,axis=1);P=pos.sum(1);N=neg.sum(1);good=(P>0)&(N>0);cumP=pos.cumsum(1);cumN=neg.cumsum(1);auc=div((pos*(N[:,None]-cumN+.5*neg)).sum(1),P*N);ap=div((np.nan_to_num(div(cumP,cumP+cumN))*pos).sum(1),P);n=np.where(good,P+N,0);an+=np.nan_to_num(auc)*n;pn+=np.nan_to_num(ap)*n;den+=n
    out.update(ROC_AUC=div(an,den),AP=div(pn,den),Ranking_Evaluable_N=den)
    v=np.isfinite(y)&np.isfinite(q);cl=np.clip(q[v],1e-6,1-1e-6);ww=w[:,v];n=ww.sum(1);out.update(Brier_Score=div(ww@((q[v]-y[v])**2),n),Log_Loss=div(ww@(-y[v]*np.log(cl)-(1-y[v])*np.log1p(-cl)),n));return out
def classification(g):
    a=[g[c].to_numpy(float) for c in ['Actual_Exceedance','Predicted_Exceedance','Risk_Score','Evaluation_Probability']];m=weighted_binary(a,g.Outer_Fold.to_numpy(),np.ones((1,len(g))));return {k:float(v[0]) for k,v in m.items()}
def risk_counts(y,c):return np.column_stack([(y==yy)&(c==cc) for cc in ['Low','High','Uncertain'] for yy in [0,1]]).astype(float)
def risk_metrics(c):
    a,b,d,e,f,g=np.moveaxis(arr(c),-1,0);lo=a+b;hi=d+e;unc=f+g;pos=b+e+g;neg=a+d+f;n=pos+neg;det=lo+hi
    return dict(Low_Actual_Within_N=a,False_Safe_N=b,False_Alarm_N=d,High_Actual_Exceedance_N=e,Uncertain_Actual_Within_N=f,Uncertain_Actual_Exceedance_N=g,N=n,Actual_Exceedance_N=pos,Actual_Within_N=neg,Actual_Exceedance_Rate=div(pos,n),Low_Risk_N=lo,High_Risk_N=hi,Uncertain_N=unc,Determinate_N=det,Low_Risk_Rate=div(lo,n),High_Risk_Rate=div(hi,n),Determinate_Coverage=div(det,n),Uncertain_Rate=div(unc,n),False_Safe_Rate=div(b,lo),Exceedance_Assigned_Low_Rate=div(b,pos),High_Risk_Precision=div(e,hi),High_Risk_Recall=div(e,pos),Exceedance_Uncertain_Rate=div(g,pos),Uncertain_Actual_Exceedance_Rate=div(g,unc),False_Alarm_Rate=div(d,neg),High_Risk_Actual_Within_Rate=div(d,hi),Correct_Determinate_Yield=div(a+e,n),Selective_Accuracy=div(a+e,det),Low_Risk_Actual_Within_Rate=div(a,lo))
def group_metrics(d,ks,fn):
    rows=[]
    for key,g in d.groupby(ks,dropna=False,sort=False):rows.append({**dict(zip(ks,key if isinstance(key,tuple) else (key,))),**fn(g)})
    return pd.DataFrame(rows)
def draws(block,repeats=REPEATS):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,block]));indices=[];starts_all={};off=0
    for f,n in enumerate(LENGTHS,1):
        k=math.ceil(n/block);starts=rng.integers(0,n-block+1,size=(repeats,k));starts_all[f]=starts+off+349;indices.append((starts[:,:,None]+np.arange(block)).reshape(repeats,-1)[:,:n]+off);off+=n
    ix=np.concatenate(indices,axis=1);W=np.vstack([np.ones(len(DAYS)),np.stack([np.bincount(row,minlength=len(DAYS)) for row in ix])]);return W,starts_all

def verify_draws(ctx,i,sheet):
    d=ctx.sheet(i,sheet);out={}
    for block in BLOCKS:
        w,s=draws(block);q=d[d.Block_Length==block];ok=len(q)==REPEATS*5
        for f,st in s.items():
            g=q[q.Outer_Fold==f].sort_values('Repeat');ok &= len(g)==REPEATS and np.array_equal(np.asarray([json.loads(x) for x in g.Start_Days_JSON]),st)
        ctx.a.check(i,'independent calendar seed replay '+str(block),ok);out[block]=w
    return out

def check_ci(a,i,name,r,vals,point,point_field='Point_Estimate',lo_field='CI_Lower',hi_field='CI_Upper',count_field='Valid_Replicates'):
    v=np.asarray(vals,float);n=int(np.isfinite(v).sum());lo,hi=finite_quantile(v,[.025,.975]);expected=[r[point_field],r[lo_field],r[hi_field],r[count_field]];a.number(i,name,expected,[point,lo,hi,n]);return [point,lo,hi,n]

def audit_data(c):
    a=c.a;raw=pd.read_excel(c.raw,sheet_name=c.m[1]['Input_Sheet']);clean=c.sheet(1,4);raw=raw.sort_values(ID).reset_index(drop=True);clean=clean.sort_values(ID).reset_index(drop=True)
    a.check(1,'raw identity and chronological dates',len(raw)==696 and raw[ID].is_unique and pd.to_datetime(raw.Date).is_monotonic_increasing and raw[ID].tolist()==clean[ID].tolist() and pd.to_datetime(raw.Date).equals(pd.to_datetime(clean.Date)))
    ranges={'Inf.TP':10,'eff.TP':5,'Inf.COD':300,'eff.COD':60,'Inf.NH4+-N':100,'eff.NH4+-N':10,'Inf.TN':100,'eff.TN':20}
    for col,hi in ranges.items():
        x=pd.to_numeric(raw[col],errors='coerce');expected=x.where((x>0)&(x<=hi));a.number(1,'physical cleaning '+col,clean[col],expected)
    a.number(1,'operation values',clean[OP],raw[OP]);a.number(1,'flow conversion',clean.Q_L_h,57.6/raw.HRT)
    a.check(1,'operation physical validity',((clean.Aerobic_DO>=0)&(clean.Aerobic_DO<=5)&(clean.HRT>0)&clean.Anaerobic_Feed_Fraction.between(0,1)&clean.Anaerobic_Volume_Fraction.between(0,1)&clean.Anoxic_Volume_Fraction.between(0,1)&((clean.Anaerobic_Volume_Fraction+clean.Anoxic_Volume_Fraction)<1)).all())
    ref=c.sheet(1,12)
    for r in ref.to_dict('records'):
        y=clean[r['Target']].dropna();a.number(1,'reference distribution '+r['Target'],[r[k] for k in ['N_valid','N_missing','Within_N','Exceed_N','Min','Mean','Median','Max']],[len(y),len(clean)-len(y),sum(y<=r['Reference_mg_L']),sum(y>r['Reference_mg_L']),y.min(),y.mean(),y.median(),y.max()])
    clean[DAY]=(pd.to_datetime(clean.Date)-pd.to_datetime(clean.Date).min()).dt.days+1;c.data['clean']=clean
    for j,t in enumerate(TARGETS,4):
        d=c.sheet(2,j);d['Date']=pd.to_datetime(d.Date);d=d.sort_values(DAY).reset_index(drop=True);valid=clean[clean[t].notna()].copy();eligible=valid.iloc[3:];eligible=eligible[bools(eligible.Operation_Valid)];a.check(2,t+' eligible identity',same_identity(d,eligible));v=valid.set_index(ID);expected={int(r[ID]):valid.iloc[k-3:k] for k,(_,r) in enumerate(valid.iterrows()) if k>=3};
        for z in [1,2,3]:
            src=[expected[int(s)].iloc[-z] for s in d[ID]];a.number(2,t+' lag '+str(z)+' IDs',d[f'Lag{z}_Source_ID'],[r[ID] for r in src]);a.number(2,t+' lag values '+str(z),d[f'Lag{z}_Source_Value'],[r[t] for r in src]);a.check(2,t+' lag dates '+str(z),np.array_equal(pd.to_datetime(d[f'Lag{z}_Source_Date']),pd.to_datetime([r.Date for r in src])) and (pd.to_datetime(d[f'Lag{z}_Source_Date'])<d.Date).all());a.number(2,t+' lag ages '+str(z),d[f'Lag{z}_Age_Days'],(d.Date-pd.to_datetime(d[f'Lag{z}_Source_Date'])).dt.days)
        a.number(2,t+' history features',d[[t+'_lag1',t+'_lag2',t+'_roll3']],np.column_stack([d.Lag1_Source_Value,d.Lag2_Source_Value,d[['Lag1_Source_Value','Lag2_Source_Value','Lag3_Source_Value']].mean(axis=1)]));a.number(2,t+' observed',d[t],v.loc[d[ID],t]);c.frames[t]=d
    d=c.sheet(2,13,cols=['Experiment_ID','Target','Scenario','Repeat','Method','Variable','Observed','Recovered']);s=c.sheet(2,14);ks=['Experiment_ID','Target','Scenario','Repeat','Method','Variable'];g=group_metrics(d,ks,lambda x:regression(x.Observed,x.Recovered));a.compare(2,'masked variable errors',s,g,ks,['RMSE','MAE']);g=s.copy();a.number(2,'normalized masking errors',g[['NRMSE','NMAE']],g[['RMSE','MAE']].to_numpy()/g.Scale_P95_P5.to_numpy()[:,None]);
    g=group_metrics(s,ks[:-1],lambda x:dict(Mean_NRMSE=x.NRMSE.mean(),Mean_NMAE=x.NMAE.mean(),Composite_Error=(x.NRMSE.mean()+x.NMAE.mean())/2));a.compare(2,'mask composite',c.sheet(2,15),g,ks[:-1],['Mean_NRMSE','Mean_NMAE','Composite_Error'])
    c.data['description']=c.sheet(1,11);c.data['reference']=ref

def audit_temporal(c):
    a=c.a;win=c.sheet(3,3);s=c.sheet(3,4);a.check(3,'all outer/inner disjoint calendar bounds',(win.Train_End_Day<win.Test_Start_Day).all());
    for r in win.to_dict('records'):
        t,f,j=r['Target'],int(r['Outer_Fold']),int(r['Inner_Fold']);d=c.frames[t];q=s[(s.Target==t)&(s.Outer_Fold==f)&(s.Inner_Fold==j)];tr=d[d[DAY].between(r['Train_Start_Day'],r['Train_End_Day'])];te=d[d[DAY].between(r['Test_Start_Day'],r['Test_End_Day'])];a.check(3,f'{t}/{f}/{j} time sample membership',len(tr)==r['Train_N'] and len(te)==r['Test_N'] and same_identity(q[q.Role=='Train'],tr) and same_identity(q[q.Role!='Train'],te) and not q.Sample_ID.duplicated().any())
    # Confirm train-only scaler arithmetic from persisted split rows, not refitting estimators.
    a.add(2,'actual laboratory availability','WARNING','Dates only; no lab reporting timestamps.',False)

def audit_regression(c):
    a=c.a;d=pd.concat([c.sheet(3,j) for j in [16,18,27]],ignore_index=True);d['Comparison_ID']=np.where(d.Model_Role.isin(['Structure_Best','Historical_Baseline']),d.Feature_Group+'|'+d.Algorithm,d.Model_Role);ks=['Target','Model_Role','Comparison_ID'];met=['N','Valid_Prediction_N','RMSE','MAE','R2','Bias','SSE','SAE'];
    for (t,f,mid),g in d.groupby(['Target','Outer_Fold','Comparison_ID']):
        _,lo,hi=WINDOWS[int(f)-1];test=c.frames[t][c.frames[t][DAY].between(lo,hi)];a.check(3,f'{t}/{f}/{mid} test identity',same_identity(g,test) and close(g.sort_values(DAY).Observed,test[t]))
    fn=lambda g:regression(g.Observed,g.Predicted);a.compare(3,'all pooled regression metrics',c.sheet(3,21),group_metrics(d,ks,fn),ks,met);a.compare(3,'all fold regression metrics',c.sheet(3,20),group_metrics(d,ks+['Outer_Fold'],fn),ks+['Outer_Fold'],met)
    mem=c.sheet(3,17,cols=['Model_ID','Sample_ID','Predicted']);m=mem.groupby(['Model_ID','Sample_ID']).Predicted.agg(['mean','size']).reset_index();z=c.sheet(3,16,cols=['Model_ID','Sample_ID','Predicted']).merge(m,on=['Model_ID','Sample_ID']);a.check(3,'five seed member count',z['size'].eq(5).all());a.number(3,'ensemble arithmetic',z.Predicted,z['mean']);c.data['outer']=d
    # Inner ranking from stored candidate scores, deterministic tolerance groups.
    initial=c.sheet(3,9);rev=c.sheet(3,12);rev=rev[rev.Inner_Fold==0];sel=c.sheet(3,13);ks=['Target','Outer_Fold','Feature_Group','Algorithm'];valid=pd.concat([initial[~initial.Algorithm.isin(['RandomForest','XGBoost','MLP'])],rev]);
    def winner(g):
        q=g[g.Metric_Status=='SUCCESS'];require(len(q)>0,'empty ranked group');q=q[q.RMSE<=q.RMSE.min()+1e-10];return q.sort_values(['MAE','Feature_N','Candidate_ID','Algorithm','Feature_Group']).iloc[0]
    actual={key:winner(g).Candidate_ID for key,g in valid.groupby(ks)};a.check(3,'structure winners',len(actual)==len(sel) and all(actual[tuple(r[k] for k in ks)]==r['Candidate_ID'] for r in sel.to_dict('records')))
    roles=c.sheet(3,15);base=c.sheet(3,14);base=base[base.Inner_Fold==0]
    for (t,f),g in sel.groupby(['Target','Outer_Fold']):
        q=roles[(roles.Target==t)&(roles.Outer_Fold==f)].set_index('Model_Role');b=base[(base.Target==t)&(base.Outer_Fold==f)].set_index('Algorithm');lag=b.loc['lag1'];roll=b.loc['roll3'];hist=lag if lag.RMSE<=roll.RMSE+1e-10 else roll;ml=winner(g);chosen=hist if hist.RMSE<=1.01*min(ml.RMSE,lag.RMSE,roll.RMSE) else ml
        a.check(3,f'{t}/{f} predictor selection',q.loc['Best_ML','Model_ID']==ml.Model_ID and q.loc['Selected_Predictor','Model_ID']==chosen.Model_ID)
    c.data['reg_metrics']=c.sheet(3,21);c.data['reg_roles']=c.sheet(3,19)

def audit_04(c):
    a=c.a;d=c.sheet(4,4);summ=pd.concat([c.sheet(4,17),c.sheet(4,20)],ignore_index=True).drop_duplicates(['Target','Block_Length','Contrast_ID']);# sensitivity table includes same main block
    W=verify_draws(c,4,14);re=[];pvalues=[]
    for t,g in d.groupby('Target'):
        g=g.set_index(DAY).reindex(DAYS);y=g.Observed.to_numpy(float);valid=np.isfinite(y);methods=list(dict.fromkeys(k for cc in CONTRASTS.values() for k in cc));p=g[methods].to_numpy(float);require(np.isfinite(p[valid]).all(),'04 invalid common prediction');e=np.where(valid[:,None],p-y[:,None],0.)
        for block,w in W.items():
            n=w@valid.astype(float);rm=np.sqrt((w@(e**2))/n[:,None]);ma=(w@abs(e))/n[:,None];mse=rm**2
            for cid,co in CONTRASTS.items():
                v=np.array([co.get(k,0) for k in methods]);dr=rm@v;dm=ma@v;ds=mse@v
                q=summ[(summ.Target==t)&(summ.Block_Length==block)&(summ.Contrast_ID==cid)];require(len(q)==1,'04 missing contrast');r=q.iloc[0];a.number(4,f'{t}/{block}/{cid} interval',[r.Point_Delta_RMSE,r.RMSE_P025,r.RMSE_P975,r.Point_Delta_MAE,r.MAE_P025,r.MAE_P975],[dr[0],*np.quantile(dr[1:],[.025,.975]),dm[0],*np.quantile(dm[1:],[.025,.975])]);
                if cid.startswith('ML_vs_'):
                    pval=(1+np.sum(abs(ds[1:]-ds[0])>=abs(ds[0])))/(len(ds));pvalues.append(dict(Target=t,Block_Length=block,Contrast_ID=cid,P_Raw=pval))
    pv=pd.DataFrame(pvalues);a.compare(4,'centered loss tests',c.sheet(4,18),pv,['Target','Block_Length','Contrast_ID'],['P_Raw']);z=pv[pv.Block_Length==14].copy();p=z.P_Raw.to_numpy();o=np.argsort(p,kind='stable');adj=np.empty(len(p));adj[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)));z['P_Holm']=adj;a.compare(4,'Holm eight tests',c.sheet(4,19),z,['Target','Block_Length','Contrast_ID'],['P_Raw','P_Holm']);c.data['contrasts']=summ;c.data['holm']=c.sheet(4,19)

def audit_05(c):
    a=c.a;d=c.sheet(5,20);s=c.sheet(5,19);a.compare(5,'full fit descriptive metrics',s,group_metrics(d,['Target','Model_ID'],lambda g:regression(g.Observed,g.Predicted)),['Target','Model_ID'],['N','RMSE','MAE','R2','Bias']);
    for (t,mid),g in d.groupby(['Target','Model_ID']):a.check(5,mid+' full reference identity',same_identity(g,c.frames[t]) and close(g.sort_values(DAY).Observed,c.frames[t][t]))
    c.data['full_roles']=c.sheet(5,15);c.data['full_metrics']=s

def audit_06(c):
    a=c.a;d=c.sheet(6,3).copy();d['Model_Range_Group']=np.where(d.Model_Out_of_Range_Count.isna(),'Not-applicable',np.where(d.Model_Out_of_Range_Count>0,'Out_of_range','Within_range'));d['Op_Range_Group']=np.where(d.Op_Out_of_Range_Count>0,'Out_of_range','Within_range');s=c.sheet(6,12);z=c.sheet(6,13);g=d.groupby(['Target','Model_Role']);
    for r in pd.concat([s,z]).to_dict('records'):
        q=g.get_group((r['Target'],r['Model_Role']));dim=r['Dimension'];lev=r['Level'];
        if dim!='All':
            require(dim in q.columns,'unknown subgroup '+dim);q=q[q[dim].astype(str)==str(lev)]
        m=regression(q.Observed,q.Predicted);a.number(6,f"{r['Target']}/{r['Model_Role']}/{dim}/{lev}",[r[k] for k in ['N','RMSE','MAE','Bias']],[m[k] for k in ['N','RMSE','MAE','Bias']])
    # Rebuild unique-operation LOO nearest-neighbour distances and test labels independently.
    th=c.sheet(6,6);loo=c.sheet(6,7);oth=c.sheet(6,8);oloo=c.sheet(6,9);ad=c.sheet(6,10)
    for (t,f),q in d.groupby(['Target','Outer_Fold']):
        tr=c.frames[t][c.frames[t][DAY]<=WINDOWS[f-1][0]];u=np.unique(np.round(tr[OP].to_numpy(float),8),axis=0);k=np.ptp(u,axis=0)>0;mu=u.mean(0);sd=u.std(0);v=(u[:,k]-mu[k])/sd[k];dist=cdist(v,v);np.fill_diagonal(dist,np.inf);r=dist.min(1);tt=th[(th.Target==t)&(th.Outer_Fold==f)].iloc[0];a.number(6,f'{t}/{f} operation thresholds',[tt.P90,tt.P95,tt.Max],np.quantile(r,[.90,.95,1.]));q=q.drop_duplicates('Sample_ID');test=np.round(q[OP].to_numpy(float),8);tz=(test[:,k]-mu[k])/sd[k];ds=cdist(tz,v).min(1);exact=np.array([any(np.all(u==x,axis=1)) for x in test]);novel=np.any(test[:,~k]!=u[0,~k],axis=1);lab=np.where(exact,'Exact',np.where(novel|(ds>tt.P95),'Low','Neighbor'));a.number(6,f'{t}/{f} operation distance',q.Op_Distance,ds);a.check(6,f'{t}/{f} operation label',np.array_equal(q.Op_Support_P95,lab));
    for r in oth.to_dict('records'):
        q=oloo[(oloo.Target==r['Target'])&(oloo.Outer_Fold==r['Outer_Fold'])&(oloo.Model_ID==r['Model_ID'])&(oloo.Space==r['Space'])];x=q.LOO_Distance.dropna().to_numpy();p=[r[k] for k in ['P90','P95','P99']];a.number(6,'model AD quantile '+r['Model_ID']+'/'+r['Space'],p,np.quantile(x,[.9,.95,.99]) if r['Evaluable'] else [np.nan]*3)
        q=ad[(ad.Target==r['Target'])&(ad.Outer_Fold==r['Outer_Fold'])&(ad.Model_ID==r['Model_ID'])&(ad.Space==r['Space'])];expected=np.where(q.Distance<=r['P95'],'In-AD','Out-of-AD') if r['Evaluable'] and r['P95']>0 else np.full(len(q),'Not-evaluable');a.check(6,'model AD label '+r['Model_ID']+'/'+r['Space'],np.array_equal(q.Support_P95,expected))
    st=c.sheet(6,23);ss=c.sheet(6,24);calc=[]
    for r in ss.to_dict('records'):
        q=st[(st.Target==r['Target'])&(st.Stream==r['Stream'])&(st.Model_Role==r['Model_Role'])];q=q[q.Unit_ID==r['Level']] if r['Scope']=='Stage' else q[q.Seen_Operation==r['Level']] if r['Scope']=='Seen_Operation' else q;m=regression(q.Observed,q.Predicted);m['R2']=m['R2'] if len(q)>=10 else np.nan;a.number(6,f"stage {r['Target']}/{r['Model_Role']}/{r['Scope']}/{r['Level']}",[r[k] for k in ['N','RMSE','MAE','R2','Bias']],[m[k] for k in ['N','RMSE','MAE','R2','Bias']]);
    c.data['generalization']=s;c.data['ad_performance']=z;c.data['stage_summary']=ss

def interval_arrays(g,level):
    d=g.set_index(DAY).reindex(DAYS);y,l,u,p=[d[k].to_numpy(float) for k in ['Observed','Lower_Raw','Upper_Raw','Predicted']];valid=np.isfinite(y)&np.isfinite(l)&np.isfinite(u)&(l<=u);return y,l,u,p,valid

def audit_07(c):
    a=c.a;cal=c.sheet(7,15);pars=c.sheet(7,17);d=c.sheet(7,19);pk=['Target','Outer_Fold','Method'];
    for r in pars.to_dict('records'):
        g=cal[(cal.Target==r['Target'])&(cal.Outer_Fold==r['Outer_Fold'])&(cal.Method==r['Method'])];e=(g.Observed-g.Predicted).dropna().to_numpy();n=len(e);lev=int(r['Level']);k=((n+1)*lev+99)//100;ok=n>=30 and (r['Interval_Form']!='Symmetric' or k<=n)
        lo,hi=([-np.sort(abs(e))[k-1],np.sort(abs(e))[k-1]] if r['Interval_Form']=='Symmetric' else np.quantile(e,[(100-lev)/200,1-(100-lev)/200])) if ok else [np.nan,np.nan]
        a.number(7,'calibration '+str(tuple(r[k_] for k_ in pk+['Interval_Form','Level'])),[r['Calibration_N'],r['Offset_Lower'],r['Offset_Upper']],[n,lo,hi]);q=d[(d.Target==r['Target'])&(d.Outer_Fold==r['Outer_Fold'])&(d.Method==r['Method'])&(d.Interval_Form==r['Interval_Form'])&(d.Level==lev)];a.number(7,'raw bounds '+str(tuple(r[k_] for k_ in pk+['Interval_Form','Level'])),q[['Lower_Raw','Upper_Raw']],np.column_stack([q.Predicted+lo,q.Predicted+hi]));f=int(r['Outer_Fold']);a.check(7,'calibration test separation '+str(tuple(r[k_] for k_ in pk+['Interval_Form','Level'])),g[DAY].between(PROPER[f-1]+1,WINDOWS[f-1][0]).all() and q[DAY].between(*WINDOWS[f-1][1:]).all())
    ks=['Target','Method','Interval_Form','Level'];s=c.sheet(7,21);calc=group_metrics(d,ks,lambda g:intervals(g.Observed,g.Lower_Raw,g.Upper_Raw,g.Level.iloc[0]));a.compare(7,'all interval metrics',s,calc,ks,list(calc.columns[len(ks):]));
    # Independent interval categorical labels: raw and full support policy, no lab-time claim.
    ri=c.sheet(7,27);valid=bools(ri.Interval_Valid)&~bools(ri.Output_Abnormal)&(ri.Predicted>=0)&(ri.Upper_Raw>=0);raw=np.select([valid&(ri.Upper_Raw<=.5),valid&(ri.Lower_Raw>.5)],['Low','High'],default='Uncertain');full=valid&ri.Op_Support_P95.isin(['Exact','Neighbor'])&((ri.Algorithm.isin(['lag1','roll3'])&ri.Model_Support_P95.eq('Not-applicable'))|(~ri.Algorithm.isin(['lag1','roll3'])&ri.Model_Support_P95.eq('In-AD')))&~bools(ri.Op_Constant_Level_Novelty)&~bools(ri.Model_Constant_Level_Novelty)&ri.Imputation_Flag.eq(0);a.check(7,'TP raw interval labels',np.array_equal(raw,ri.Raw_Risk_Class));a.check(7,'TP conditional interval labels',np.array_equal(np.where(full,raw,'Uncertain'),ri.Conditional_Risk_Class));
    W=verify_draws(c,7,28);bs=c.sheet(7,32);points=c.sheet(7,18);calc=group_metrics(points,['Target','Method','Outer_Fold'],lambda q:regression(q.Observed,q.Predicted));calc=pd.concat([calc,group_metrics(points,['Target','Method'],lambda q:regression(q.Observed,q.Predicted)).assign(Outer_Fold=0)]);a.compare(7,'interval point RMSE',c.sheet(7,45),calc,['Target','Method','Outer_Fold'],['RMSE','MAE','R2','Bias'])
    for (t,form,lev),g in d.groupby(['Target','Interval_Form','Level']):
        A=interval_arrays(g[g.Method=='Selected_Predictor'],lev);B=interval_arrays(g[g.Method=='roll3'],lev);mask=A[-1]&B[-1];require(close(A[0],B[0]),'07 paired y');
        def vals(a,w):
            y,l,u,p,_=a;n=w@mask.astype(float);cov=(y>=l)&(y<=u);wid=u-l;score=wid+200/(100-lev)*(np.maximum(l-y,0)+np.maximum(y-u,0));return {'PICP':div(w@np.where(mask,cov,0.),n),'MPIW':div(w@np.where(mask,wid,0.),n),'IS':div(w@np.where(mask,score,0.),n),'Upper_Miss_Rate':div(w@np.where(mask,y>u,0.),n),'RMSE':np.sqrt(div(w@np.where(mask,(p-y)**2,0.),n))}
        for block,w in W.items():
            x=vals(A,w);y=vals(B,w);met={**{'Selected_'+k:v for k,v in x.items()},**{'Roll3_'+k:v for k,v in y.items()}};met.update({'Delta_'+k:(x[k]-y[k] if k=='PICP' else y[k]-x[k]) for k in x});met['Delta_PICP_pp']=100*met['Delta_PICP'];
            for r in bs[(bs.Target==t)&(bs.Interval_Form==form)&(bs.Level==lev)&(bs.Block_Length==block)].to_dict('records'):
                v=met[r['Metric']];check_ci(a,7,f"{t}/{form}/{lev}/{block}/{r['Metric']}",r,v[1:],v[0],count_field='Valid_Repeats')
    c.data['interval_summary']=s;c.data['intervals']=d;c.data['risk07']=ri;c.data['interval_boot']=bs

def audit_08(c):
    a=c.a;s=c.sheet(8,7);gs=c.sheet(8,8);pi=c.sheet(8,27);rep=c.sheet(8,26);ks=['Target','Interpretation_Role','PI_Type','PI_Key','Perturbation_Mode','Pool_Scope'];
    groups=rep.groupby(ks,dropna=False)
    for r in pi.to_dict('records'):
        key=tuple(r[k] for k in ks)
        if r['Repeat_N']==0:continue
        g=groups.get_group(key)
        for m in ['Delta_RMSE','Delta_MAE','Delta_R2']:a.number(8,'PI pooled '+str(key)+' '+m,[r[m+'_Mean'],r[m+'_P025'],r[m+'_P975'],r['Repeat_N']],[g[m].mean(),*finite_quantile(g[m],[.025,.975]),len(g)])
    # SHAP group totals reconstructed from feature-level summaries (including zero allocations only as defined).
    for eid,g in gs.groupby('Experiment_ID'):
        f=s[s.Experiment_ID==eid].set_index('Feature').Mean_Abs_SHAP;tot=f.sum()
        for r in g.to_dict('records'):
            ms=json.loads(r['Members_JSON']);v=f.reindex(ms).dropna().sum();a.number(8,'SHAP group '+str(eid)+'/'+r['Information_Group'],[r['Abs_SHAP_Total'],r['Contribution_pct']],[v if ms else np.nan,100*v/tot if ms and tot>1e-12 else np.nan])
    # Actual parquet detail, not only derived Excel summaries. Read narrow columns, one shard at a time.
    if importlib.util.find_spec('pyarrow') is not None:
        sh=c.detail(8,'shap',['Experiment_ID','Sample_ID','Feature','SHAP','Base_Value','Predicted','SHAP_Method']);a.check(8,'SHAP unique explanation feature',not sh.duplicated(['Experiment_ID','Sample_ID','Feature']).any());g=sh.groupby(['Experiment_ID','Sample_ID']);loc=g.SHAP.sum()+g.Base_Value.first()-g.Predicted.first();tol=np.where(g.SHAP_Method.first().eq('Tree_SHAP'),2e-5,1e-9);a.check(8,'SHAP additivity detail',(abs(loc)<=tol*(1+abs(g.Predicted.first()))).all(),'max='+str(np.max(abs(loc))));p=sh.assign(absval=abs(sh.SHAP)).groupby(['Experiment_ID','Feature']).absval.mean().rename('Mean_Abs_SHAP').reset_index();a.compare(8,'SHAP detail mean absolute',s,p,['Experiment_ID','Feature'],['Mean_Abs_SHAP']);del sh
        keys_=['Target','Outer_Fold','Model_ID','PI_Type','PI_Key','Perturbation_Mode','Repeat'];parts=[]
        for name in ['pi_part01','pi_part02']:
            x=c.detail(8,name,keys_+['Sample_ID','Observed','Original_Predicted','Permuted_Predicted']);a.check(8,name+' unique rows',not x.duplicated(keys_+['Sample_ID']).any());x['Original_SSE']=(x.Original_Predicted-x.Observed)**2;x['Permuted_SSE']=(x.Permuted_Predicted-x.Observed)**2;x['Original_SAE']=abs(x.Original_Predicted-x.Observed);x['Permuted_SAE']=abs(x.Permuted_Predicted-x.Observed);x['N']=1;parts.append(x.groupby(keys_)[['N','Original_SSE','Permuted_SSE','Original_SAE','Permuted_SAE']].sum().reset_index());del x
        p=pd.concat(parts).groupby(keys_).sum().reset_index();a.compare(8,'PI repeat detail losses',c.sheet(8,24),p,keys_,['N','Original_SSE','Permuted_SSE','Original_SAE','Permuted_SAE']);
    else:a.add(8,'SHAP and PI row-level detail','NOT_RUN','requires PyArrow')
    c.data['shap_features']=s;c.data['shap_groups']=gs;c.data['outer_shap']=c.sheet(8,18);c.data['pi']=pi;c.data['interpretation_evidence']=c.sheet(8,32)

def audit_09(c):
    a=c.a;s=pd.concat([c.sheet(9,8),c.sheet(9,21)],ignore_index=True);d=pd.concat([c.sheet(9,7),c.sheet(9,19)],ignore_index=True);ks=['Experiment_ID','Curve_Scope'];groups=d.groupby(ks)
    # The original membership sheet is very large; select only identity fields.
    mem=c.sheet(9,12,cols=ks+['Sample_ID','Calendar_Day','Included']);mg=mem.groupby(ks);masks={}
    for r in s.to_dict('records'):
        key=tuple(r[k] for k in ks);g=groups.get_group(key);q=mg.get_group(key);ids=q.loc[bools(q.Included),'Sample_ID'].astype(int).tolist();a.check(9,'reference '+str(key),len(ids)==r['Common_N'] and len(ids)==len(set(ids)) and fp(ids)==r['Reference_Set_SHA256'] and len(g)==r['Grid_N']);masks[key]=set(ids)
        amp=np.ptp(g.Centered_PDP) if r['Numerical_Curve_Valid'] and r['Grid_Variation_Valid'] else np.nan;a.number(9,'curve amplitude '+str(key),[r['Amplitude']],[amp]);
        if 'Support' in r['Curve_Scope'] and r['Response_Evaluable']:a.check(9,'min common support '+str(key),r['Common_N']>=30)
    if importlib.util.find_spec('pyarrow') is not None:
        lookup={k:g for k,g in d.groupby(['Experiment_ID','Grid_Index'])};seen=set()
        for name in ['response_part01','response_part02']:
            x=c.detail(9,name,['Experiment_ID','Grid_Index','Sample_ID','Base_Predicted','Predicted','Centered_Response','Physical_Valid','Joint_AD_P95','Base_Joint_AD_P95']);
            a.number(9,name+' centered raw response',x.Centered_Response,x.Predicted-x.Base_Predicted)
            for k,g in x.groupby(['Experiment_ID','Grid_Index']):
                require(k not in seen,'response split inside grid');seen.add(k)
                for r in lookup[k].to_dict('records'):
                    ids=masks[(k[0],r['Curve_Scope'])];q=g[g.Sample_ID.isin(ids)];a.check(9,'scenario reference '+str(k)+'/'+r['Curve_Scope'],len(q)==r['Common_N'] and q.Sample_ID.is_unique)
                    if r['Status']=='OK':
                        a.number(9,'scenario PDP '+str(k)+'/'+r['Curve_Scope'],[r['PDP'],r['Centered_PDP']],[q.Predicted.mean(),q.Centered_Response.mean()]);a.check(9,'scenario physical/support '+str(k)+'/'+r['Curve_Scope'],bools(q.Physical_Valid).all() and ('Support' not in r['Curve_Scope'] or (bools(q.Joint_AD_P95)&bools(q.Base_Joint_AD_P95)).all()))
            del x
        a.check(9,'all scenario grids',seen==set(lookup))
        x=c.detail(9,'boot',['Experiment_ID','Curve_Scope','Block_Length','Repeat','Grid_Index','Amplitude']);g=x.groupby(['Experiment_ID','Curve_Scope','Block_Length','Repeat']).Amplitude.first().reset_index();del x;gs=g.groupby(ks+['Block_Length']);
        for r in pd.concat([c.sheet(9,14),c.sheet(9,23)]).to_dict('records'):
            k=tuple(r[j] for j in ks+['Block_Length']);v=gs.get_group(k).Amplitude;a.number(9,'response bootstrap '+str(k),[r['Amplitude_Lower'],r['Amplitude_Upper'],r['Amplitude_Valid_Repeats']],[*finite_quantile(v,[.025,.975]),v.notna().sum()])
    else:a.add(9,'response/Bootstrap row-level detail','NOT_RUN','requires PyArrow')
    c.data['response_summary']=s;c.data['response_curves']=d;c.data['surface_support']=c.sheet(9,37)

def audit_10(c):
    a=c.a;allp=pd.concat([c.sheet(10,13),c.sheet(10,35)],ignore_index=True);# 35 includes role methods, 13 includes all structures; duplicate single logistic is handled by method/sample identity.
    allp=allp.drop_duplicates(['Method','Sample_ID']);s=c.sheet(10,17);g=group_metrics(allp,['Method'],classification);a.compare(10,'all pooled classification',s,g,['Method'],['TN_cls','FP','FN','TP_cls','Recall','FNR','Specificity','Precision','NPV','F1','Balanced_Accuracy','Accuracy','ROC_AUC','AP','Brier_Score','Log_Loss','Ranking_Evaluable_N']);risk=c.sheet(10,35);cal=c.sheet(10,20);params=c.sheet(10,19);threshold=c.sheet(10,22)
    for r in params.to_dict('records'):
        mid=r['Model_ID'];q=cal[cal.Model_ID==mid];z=risk[risk.Model_ID==mid];
        for label,d in [('cal',q),('test',z)]:
            d=d[d.Calibrated_Probability.notna()];p=d.Raw_Risk_Score.to_numpy(float);p=np.clip(p,1e-6,1-1e-6) if d.Algorithm.iloc[0]!='SVC' else p;p=np.log(p/(1-p)) if d.Algorithm.iloc[0]!='SVC' else p;a.number(10,mid+' '+label+' sigmoid',d.Calibrated_Probability,expit(r['Slope']*p+r['Intercept']))
        if r['Status']=='SUCCESS':
            p=q.Calibrated_Probability.to_numpy();y=q.Actual_Exceedance.to_numpy();cands=[]
            for t in np.arange(1,20)/20:
                x=p>=t;rec=(x&(y==1)).sum()/(y==1).sum();sp=(~x&(y==0)).sum()/(y==0).sum()
                if rec>=.9:cands.append((sp,t,rec))
            tr=threshold[threshold.Model_ID==mid].iloc[0];best=max(cands) if cands else (np.nan,np.nan,np.nan);a.number(10,mid+' frozen recall target',[tr.Specificity,tr.Threshold,tr.Recall],best)
    ss=c.sheet(10,8);ff=c.sheet(10,9);ks=['Stream_ID','Outer_Fold','Feature_Group','Algorithm','Candidate_ID','Stage','Seed'];g=ff[(ff.Fit_Status=='SUCCESS')&ff.ROC_AUC.notna()&ff.AP.notna()].copy();g['AN']=g.ROC_AUC*g.Valid_Score_N;g['PN']=g.AP*g.Valid_Score_N;z=g.groupby(ks,dropna=False).agg(n=('Valid_Score_N','sum'),auc=('AN','sum'),ap=('PN','sum')).reset_index();z['Weighted_AUC']=z.auc/z.n;z['Weighted_AP']=z.ap/z.n;a.compare(10,'inner score aggregation',ss,z,ks,['Weighted_AUC','Weighted_AP'])
    sel=c.sheet(10,10);ks0=ks[:4]
    def cmp(x,y):
        for k in ['Weighted_AUC','Weighted_AP']:
            if abs(x[k]-y[k])>1e-10:return -1 if x[k]>y[k] else 1
        u=(x['Feature_N'],x['Candidate_ID'],x['Feature_Group'],x['Algorithm']);v=(y['Feature_N'],y['Candidate_ID'],y['Feature_Group'],y['Algorithm']);return (u>v)-(u<v)
    for k,g in ss.groupby(ks0):
        g=g[bools(g.Eligible)];g=g[g.Stage=='Ensemble'] if k[-1]=='XGBoostClassifier' else g[g.Stage=='Initial'];
        # Stage names verified against actual saved workbook; use ensemble stage when present.
        if len(g)==0:
            orig=ss[(ss.Stream_ID==k[0])&(ss.Outer_Fold==k[1])&(ss.Feature_Group==k[2])&(ss.Algorithm==k[3])];eligible=orig[bools(orig.Eligible)];g=eligible[eligible.Stage.str.contains('ensemble',case=False)] if k[-1]=='XGBoostClassifier' else eligible[eligible.Stage.str.contains('initial',case=False)]
        require(len(g)>0,'no eligible classifier structure '+str(k))
        best=sorted(g.to_dict('records'),key=cmp_to_key(cmp))[0];q=sel[(sel.Stream_ID==k[0])&(sel.Outer_Fold==k[1])&(sel.Feature_Group==k[2])&(sel.Algorithm==k[3])];a.check(10,'classifier structure '+str(k),len(q)==1 and q.Candidate_ID.iloc[0]==best['Candidate_ID'])
    rr=c.sheet(10,11)
    for (stream,fold),g in sel.groupby(['Stream_ID','Outer_Fold']):
        best=sorted(g[g.Feature_Group!='Inf.TP-only'].to_dict('records'),key=cmp_to_key(cmp))[0];single=g[g.Feature_Group=='Inf.TP-only'].iloc[0];q=rr[(rr.Stream_ID==stream)&(rr.Outer_Fold==fold)].set_index('Model_Role');make_id=lambda v:f"{stream}_TP_fold{int(fold):02d}_{v['Feature_Group']}_{v['Candidate_ID']}";a.check(10,'classifier role '+str((stream,fold)),q.loc['Best_Direct_Classifier','Model_ID']==make_id(best) and q.loc['Inf.TP_only_Logistic','Model_ID']==make_id(single))
    W=verify_draws(c,10,48);summary=c.sheet(10,31);arrays={m:[q.set_index(DAY).reindex(DAYS)[k].to_numpy(float) for k in ['Actual_Exceedance','Predicted_Exceedance','Risk_Score','Evaluation_Probability']] for m,q in risk.groupby('Method')};lower={'FNR','FPR','Brier_Score','Log_Loss'}
    for block,w in W.items():
        for (m,ref,kind),g in summary[summary.Block_Length==block].fillna({'Reference':''}).groupby(['Method','Reference','Comparison_Type']):
            A=[x.copy() for x in arrays[m]]
            if ref:
                B=[x.copy() for x in arrays[ref]];common=[np.isfinite(x)&np.isfinite(y) for x,y in zip(A,B)];
                if kind=='Calibration':common[1]&=common[3];common[2]&=common[3]
                if kind=='Threshold':common[2]&=common[1];common[3]&=common[1]
                for j in [1,2,3]:A[j][~common[j]]=np.nan;B[j][~common[j]]=np.nan
                u=weighted_binary(A,FOLDS,w);v=weighted_binary(B,FOLDS,w);met={k:(v[k]-u[k] if k in lower else u[k]-v[k]) for k in u}
            else:met=weighted_binary(A,FOLDS,w)
            for r in g.to_dict('records'):
                x=met[r['Metric']];check_ci(a,10,f'{block}/{m}/{ref}/{r["Metric"]}',r,x[1:],x[0],count_field='Valid_Repeats')
    if importlib.util.find_spec('pyarrow') is not None:
        b=c.detail(10,'bootstrap',['Block_Length','Method','Reference','Comparison_Type','Metric','Repeat','Value']);b.Reference=b.Reference.fillna('');ks=['Block_Length','Method','Reference','Comparison_Type','Metric'];rows=[]
        for k,g in b.groupby(ks,dropna=False):rows.append(dict(zip(ks,k),CI_Lower=finite_quantile(g.Value,.025),CI_Upper=finite_quantile(g.Value,.975),Valid_Repeats=g.Value.notna().sum()))
        a.compare(10,'classification parquet quantiles',summary.fillna({'Reference':''}),pd.DataFrame(rows),ks,['CI_Lower','CI_Upper','Valid_Repeats'])
    else:a.add(10,'classification Parquet bootstrap details','NOT_RUN','requires PyArrow')
    c.data['class_summary']=s;c.data['class_prob']=c.sheet(10,24);c.data['class_boot']=summary;c.data['risk10']=risk

def audit_11(c):
    a=c.a;master=c.sheet(11,3);base=c.frames[TP];test=base[base[DAY]>=349];a.check(11,'TP outer master',same_identity(master,test) and close(master.sort_values(DAY).Observed,test[TP]) and np.array_equal(master.Actual_Exceedance,(master.Observed>.5).astype(int)));ref=c.sheet(11,4)
    for r in ref.to_dict('records'):
        tr=base[base[DAY].between(r['Train_Start'],r['Train_End'])];v=tr['Inf.TP'].dropna();a.number(11,'training tertiles '+str(r['Reference_Scope'])+'/'+str(r['Outer_Fold']),[r['Training_N'],r['Observed_Train_N'],r['Q1'],r['Q2']],[len(tr),len(v),*v.quantile([1/3,2/3])])
    if importlib.util.find_spec('pyarrow') is not None:risk=c.detail(11,'risk_sample_detail')
    else:risk=pd.concat([c.sheet(11,13),c.sheet(11,20)],ignore_index=True);a.add(11,'sensitivity/merged detail rows','NOT_RUN','using Excel primary-policy rows only; pyarrow missing')
    keys_=['Risk_Method_ID','Policy'];s=c.sheet(11,17);sens=c.sheet(11,47);gg=risk.groupby(keys_);rows=[]
    for k,g in gg:
        a.check(11,'risk identity '+str(k),same_identity(g,master) and np.array_equal(g.sort_values(DAY).Actual_Exceedance,master.sort_values(DAY).Actual_Exceedance));rows.append({**dict(zip(keys_,k)),**risk_metrics(risk_counts(g.Actual_Exceedance.to_numpy(),g.Decision_Code.to_numpy()).sum(0))})
        a.check(11,'abstention logic '+str(k),np.array_equal(g.Decision_Code,np.where(bools(g.Policy_Pass)&bools(g.Output_Valid_For_Judgment),g.Raw_Decision_Code,'Uncertain')))
    ss=pd.concat([s,sens]);calc=pd.DataFrame(rows);ss=ss[ss.Policy.isin(calc.Policy.unique())];a.compare(11,'all risk-policy metrics',ss,calc,keys_,list(calc.columns[2:]));
    # Exact inherited risk labels and scores, by method identity, before any new comparison.
    r7=c.data.get('risk07',c.sheet(7,27));r10=c.data.get('risk10',c.sheet(10,35));
    for (method,level),q in r7.groupby(['Method','Level']):
        mid='interval_regression|'+method+'|'+str(level);g=gg.get_group((mid,'Raw')).sort_values(DAY);h=gg.get_group((mid,'Full_Conditional')).sort_values(DAY);q=q.sort_values(DAY);a.check(11,mid+' inherited risk',same_identity(q,g) and np.array_equal(q.Raw_Risk_Class,g.Decision_Code) and np.array_equal(q.Conditional_Risk_Class,h.Decision_Code));a.number(11,mid+' inherited bounds',q[['Predicted','Lower_Raw','Upper_Raw']],g[['Point_Prediction','Lower_Raw','Upper_Raw']])
    for mid,q in r10.groupby('Method'):
        g=gg.get_group((mid,'Raw')).sort_values(DAY);h=gg.get_group((mid,'Full_Conditional')).sort_values(DAY);q=q.sort_values(DAY);v=np.where(bools(q.Classification_Valid)&~bools(q.Output_Abnormal),np.where(q.Predicted_Exceedance==1,'High','Low'),'Uncertain');a.check(11,mid+' inherited classifier decision',np.array_equal(v,g.Decision_Code) and np.array_equal(np.where(bools(q.Retrospective_Conditional_Trust_Flag),v,'Uncertain'),h.Decision_Code));a.number(11,mid+' inherited risk score',q.Risk_Score,g.Risk_Score)
    W=verify_draws(c,11,41);b=c.sheet(11,25);de=c.sheet(11,26);arrays={};parq=None
    if importlib.util.find_spec('pyarrow') is not None:
        parq=c.detail(11,'risk_bootstrap_detail');a.check(11,'risk bootstrap detail keys',not parq.duplicated(['Record_Type','Risk_Method_ID','Policy','Block_Length','Repeat','Comparison_ID']).any())
    for k,g in gg:
        q=g.set_index(DAY).reindex(DAYS);arrays[k]=risk_counts(q.Actual_Exceedance.to_numpy(),q.Decision_Code.to_numpy())
    for block,w in W.items():
        met={k:risk_metrics(w@v) for k,v in arrays.items()}
        if parq is not None:
            for (mid,pol),q in parq[(parq.Block_Length==block)&(parq.Record_Type=='Method')].groupby(['Risk_Method_ID','Policy']):
                q=q.sort_values('Repeat');a.check(11,'stored risk bootstrap repeats '+str((block,mid,pol)),np.array_equal(q.Repeat,np.arange(1,REPEATS+1)));fields=[k for k in met[(mid,pol)] if k in q];a.number(11,'stored method replicate values '+str((block,mid,pol)),q[fields],np.column_stack([met[(mid,pol)][k][1:] for k in fields]))
            pairs=de[de.Block_Length==block].drop_duplicates('Comparison_ID').set_index('Comparison_ID')
            for cid,q in parq[(parq.Block_Length==block)&(parq.Record_Type=='Paired_difference')].groupby('Comparison_ID'):
                r=pairs.loc[cid];u=met[(r.Method_A,r.Policy_A)];v=met[(r.Method_B,r.Policy_B)];q=q.sort_values('Repeat');fields=[k for k in u if k in set(b.Metric)];a.check(11,'stored paired repeats '+str((block,cid)),np.array_equal(q.Repeat,np.arange(1,REPEATS+1)));a.number(11,'stored paired replicate values '+str((block,cid)),q[fields],np.column_stack([(u[k]-v[k])[1:] for k in fields]))
        for r in b[b.Block_Length==block].to_dict('records'):
            x=met[(r['Risk_Method_ID'],r['Policy'])][r['Metric']];check_ci(a,11,f"{block}/{r['Risk_Method_ID']}/{r['Policy']}/{r['Metric']}",r,x[1:],x[0])
        for r in de[de.Block_Length==block].to_dict('records'):
            x=met[(r['Method_A'],r['Policy_A'])][r['Metric']]-met[(r['Method_B'],r['Policy_B'])][r['Metric']];check_ci(a,11,f"{block}/{r['Comparison_ID']}/{r['Metric']}",r,x[1:],x[0])
    c.data['risk_summary']=s;c.data['risk_delta']=de;c.data['risk_master']=master;c.data['risk_observed']=c.sheet(11,6);c.data['risk_class_strata']=c.sheet(11,11);c.data['risk_wide']=c.sheet(11,37);c.data['severe']=c.sheet(11,29);c.data['boundary']=c.sheet(11,33);c.data['distribution']=c.sheet(11,31);c.data['outer_distribution']=c.sheet(11,32);c.data['common']=c.sheet(11,23)

def training_identity(frame):return fp([[int(i),pd.Timestamp(d).date().isoformat(),int(k)] for i,d,k in frame[[ID,'Date',DAY]].itertuples(index=False,name=None)])
def verify_preprocessor(c,i,mid,b,train):
    a=c.a;st=b.get('Preprocessor_State');a.check(i,mid+' train IDs',list(b['Train_Sample_IDs'])==train[ID].astype(int).tolist())
    if st is None:return
    a.check(i,mid+' preprocessor sample identity',list(st['train_ids'])==train[ID].tolist() and list(st['train_dates'])==[str(v.date()) for v in pd.to_datetime(train.Date)])
    a.check(i,mid+' input feature order',list(st['feature_columns'])==list(b['Feature_Columns']))
    for k,v in st['medians'].items():a.number(i,mid+' training median '+k,[v],[train[k].median()],PRED_TOL)
    pre=c.module(2);x=pre.transform_split_data(train,st,training=True)['X_unscaled'].to_numpy(float);sc=st['scaler'];a.number(i,mid+' training scaler mean',sc.mean_,x.mean(0),PRED_TOL);a.number(i,mid+' training scaler variance',sc.var_,x.var(0),PRED_TOL)
    a.check(i,mid+' scaler samples',np.all(np.asarray(sc.n_samples_seen_)==len(train)))
def feature_ad_replay(c,i,mid,b,train,test,q,state=None):
    if state is None and b.get('Preprocessor_State') is None:return
    a=c.a;pre=c.module(2);st=b['Preprocessor_State'];x=pre.transform_split_data(train,st,training=True);z=pre.transform_split_data(test,st,training=False);u=np.unique(x['X'].to_numpy(float),axis=0);p=cdist(u,u);np.fill_diagonal(p,np.inf);loo=np.sort(p,axis=1)[:,:5].mean(1) if len(u)>5 else np.full(len(u),np.nan);thr=np.quantile(loo,[.90,.95,.99]) if len(u)>5 else np.full(3,np.nan)
    if state is not None:
        expected=[state['thresholds'][k] for k in ['P90','P95','P99']];a.number(i,mid+' frozen AD train thresholds',expected,thr if state['evaluable'] else [np.nan]*3,1e-8);a.check(i,mid+' frozen AD unique count',len(state['Z'])==len(u))
    if len(u)>5 and np.isfinite(thr[1]) and thr[1]>0:
        dist=np.sort(cdist(z['X'].to_numpy(float),u),axis=1)[:,:5].mean(1)
        if 'Model_Distance' in q:a.number(i,mid+' recomputed feature AD distance',q.Model_Distance,dist,1e-8)
        if 'Model_Support_P95' in q:a.check(i,mid+' feature AD classification',np.array_equal(q.Model_Support_P95,np.where(dist<=thr[1],'In-AD','Out-of-AD')))

def select_outer_ad_reference(mid,rolemap,ad_roles,role_rows,full_rows,test,prediction_roles=None):
    """06 Full-space AD exists only for nonbaseline models assigned an AD role.
    Other roles (including Best_H_only_ML) can legitimately be Not-requested.
    Never treat Not-requested as a numerical observation, and never silently
    skip a requested reference because its records are missing or incomplete.
    The caller supplies only nonbaseline models, with a frozen preprocessor.
    """
    requested={role for role in ad_roles if rolemap[role]==mid}
    q=full_rows[full_rows.Model_ID==mid].sort_values(DAY).copy()
    r=role_rows[role_rows.Model_ID==mid]
    actual=set(r.Model_Role.unique())
    # 03 also stores per-feature-group winning roles (Best_F0, etc.),
    # which 06 deliberately does not include in its role-level table.
    if prediction_roles is None:prediction_roles=['Best_ML','Best_Raw_ML','Best_H_only_ML','Best_Historical_Baseline','Selected_Predictor','lag1','roll3']
    expected={role for role in prediction_roles if rolemap.get(role)==mid}
    require(actual==expected,mid+' 06 role identity mismatch')
    for role,g in r.groupby('Model_Role'):
        g=g.sort_values(DAY)
        require(same_identity(g,test),mid+' 06 '+role+' sample identity mismatch')
        if role not in requested:
            require(g.Model_Support_P95.eq('Not-requested').all() and g.Model_Distance.isna().all(),mid+' unexpected AD values for '+role)
    if not requested:
        require(q.empty,mid+' unexpected 06 Full-space AD reference')
        return None
    require(same_identity(q,test),mid+' requested 06 Full-space AD reference missing or incomplete')
    q=q.rename(columns={'Distance':'Model_Distance','Support_P95':'Model_Support_P95'})
    require(q.Model_Support_P95.isin(['In-AD','Out-of-AD','Not-evaluable']).all(),mid+' invalid Full-space AD labels')
    for role in sorted(requested):
        g=r[r.Model_Role==role].sort_values(DAY)
        require(close(g.Model_Distance,q.Model_Distance,1e-8) and np.array_equal(g.Model_Support_P95,q.Model_Support_P95),mid+' 06 Full-space/role AD mismatch '+role)
    return q

def reproduce_packages(c):
    a=c.a
    if c.review:
        a.add(12,'all 90 frozen package reproductions','NOT_RUN','Attachment review does not deserialize models');return
    pre=c.module(2);n=c.module(3);freeze=c.module(5);ad=c.module(6);unc=c.module(7);cl=c.module(10);total=0
    outer=pd.concat([c.sheet(3,16),c.sheet(3,18)],ignore_index=True);full=c.sheet(5,20);stage=c.sheet(6,23);cal7=c.sheet(7,15);test7=c.sheet(7,18);int7=c.sheet(7,19);main10=c.sheet(10,13);cal10=c.sheet(10,20);risk10=c.sheet(10,35)
    ad6=c.sheet(6,3);ad6_full=c.sheet(6,10);ad6_full=ad6_full[ad6_full.Space.eq('Full')];ad_roles=c.m[6]['Config']['Model_AD_Roles'];prediction_roles=c.m[6]['Config']['Prediction_Roles'];require(set(ad_roles)==set(ad.AD_ROLES) and set(prediction_roles)==set(ad.ROLES),'06 AD role configuration mismatch')
    def reg_bundle(i,mid,b,train,test,q,training=False):
        q=q.sort_values(DAY).drop_duplicates('Sample_ID');require(same_identity(q,test),mid+' test identity mismatch');verify_preprocessor(c,i,mid,b,train);p=n.predict_model_bundle(pre,b,test,training=training);a.number(i,mid+' frozen prediction',q.Predicted,p,1e-11);return float(np.max(abs(arr(q.Predicted)-arr(p))))
    for i,table in [(3,outer),(5,full),(6,stage),(7,test7),(10,main10)]:
        for r in c.m[i]['Model_Packages']:
            fname=r['File'];start=len(a.rows);n_models=0;diff=[]
            try:
                f=int(r.get('Outer_Fold',0));t=r.get('Target',TP);frame=c.frames[t];directory=c.paths[i]['dir'];m=c.m[i]
                if i==3:
                    pkg=n.load_fold_package(t,f,directory,m);end,lo,hi=WINDOWS[f-1];tr=frame[frame[DAY]<=end];te=frame[frame[DAY].between(lo,hi)];
                    for mid,b in pkg['Models'].items():
                        q=table[table.Model_ID==mid];diff.append(reg_bundle(i,mid,b,tr,te,q));n_models+=1
                        if b.get('Preprocessor_State') is not None:
                            q=select_outer_ad_reference(mid,pkg['Role_Mapping'],ad_roles,ad6,ad6_full,te,prediction_roles)
                            if q is not None:feature_ad_replay(c,i,mid,b,tr,te,q)
                            else:a.check(i,mid+' feature AD scope (not requested by 06)',True,'No Full-space AD required for these roles; frozen prediction still reproduced')
                elif i==5:
                    pkg=freeze.load_final_package(t,directory,m)
                    for mid,b in pkg['Models'].items():diff.append(reg_bundle(i,mid,b,frame,frame,table[table.Model_ID==mid],True));n_models+=1
                elif i==6:
                    pkg=ad.load_stage_package(t,r['Unit_ID'],directory,stream=r['Stream'],manifest=m);w=pkg['Window'];tr=frame[frame[DAY].between(w['Train_Start'],w['Train_End'])];te=frame[frame[DAY].between(w['Test_Start'],w['Test_End'])];
                    if r['Stream']!='Stage_start':tr=tr[tr.Aerobic_DO<=2];te=te[te.Aerobic_DO<=2]
                    for mid,b in pkg['Models'].items():diff.append(reg_bundle(i,mid,b,tr,te,table[table.Model_ID==mid]));n_models+=1
                elif i==7:
                    pkg=unc.load_interval_package(t,f,directory,m);end,lo,hi=WINDOWS[f-1];tr=frame[frame[DAY]<=PROPER[f-1]];ca=frame[frame[DAY].between(PROPER[f-1]+1,end)];te=frame[frame[DAY].between(lo,hi)];a.check(i,f'{t}/{f} proper/cal identity',pkg['Proper_Sample_IDs']==tr[ID].tolist() and pkg['Calibration_Sample_IDs']==ca[ID].tolist() and pkg['Training_Sample_Hash']==training_identity(tr) and pkg['Calibration_Sample_Hash']==training_identity(ca))
                    for mid,b in pkg['Models'].items():
                        q=table[table.Model_ID==mid].sort_values(DAY).drop_duplicates('Sample_ID');diff.append(reg_bundle(i,mid,b,tr,te,q));z=cal7[cal7.Model_ID==mid].sort_values(DAY).drop_duplicates('Sample_ID');require(same_identity(z,ca),mid+' cal identity');p=n.predict_model_bundle(pre,b,ca);a.number(i,mid+' frozen calibration prediction',z.Predicted,p,PRED_TOL);n_models+=1
                        if mid in pkg['Feature_AD']:feature_ad_replay(c,i,mid,b,tr,te,q,pkg['Feature_AD'][mid])
                    for method in pkg['Role_Mapping']:
                        for lev in [90,95]:
                            for form in ['Symmetric','Asymmetric']:
                                p=unc.predict_interval_bundle(pre,n,ad,pkg,te,method,lev,form);q=int7[(int7.Target==t)&(int7.Outer_Fold==f)&(int7.Method==method)&(int7.Level==lev)&(int7.Interval_Form==form)].sort_values(DAY);a.number(i,f'{t}/{f}/{method}/{lev}/{form} frozen interval',q[['Lower_Raw','Upper_Raw']],p[['Lower_Raw','Upper_Raw']],PRED_TOL)
                else:
                    stream=r['Stream_ID'];pkg=cl.load_classification_package(stream,f,directory,m);end,lo,hi=WINDOWS[f-1];endtr=end if stream=='main_classification' else PROPER[f-1];tr=frame[frame[DAY]<=endtr];te=frame[frame[DAY].between(lo,hi)];ca=frame[frame[DAY].between(endtr+1,end)];a.check(i,stream+str(f)+' train/test identities',pkg['Train_Sample_IDs']==tr[ID].tolist() and pkg['Test_Sample_IDs']==te[ID].tolist() and pkg['Training_Sample_Hash']==training_identity(tr))
                    if stream!='main_classification':a.check(i,stream+str(f)+' calibration identities',pkg['Calibration_Sample_IDs']==ca[ID].tolist() and pkg['Calibration_Sample_Hash']==training_identity(ca))
                    for mid,b in pkg['Models'].items():
                        verify_preprocessor(c,i,mid,b,tr);table_=main10 if stream=='main_classification' else risk10;q=table_[(table_.Model_ID==mid)&(table_.Threshold_Type=='Native')].sort_values(DAY).drop_duplicates('Sample_ID');require(same_identity(q,te),mid+' classifier identity');raw=cl.predict_classifier_bundle(pre,b,te);a.number(i,mid+' raw classifier score',q.Raw_Risk_Score,raw,PRED_TOL);diff.append(float(np.max(abs(arr(q.Raw_Risk_Score)-raw))));n_models+=1;feature_ad_replay(c,i,mid,b,tr,te,q,b['Feature_AD'])
                        if stream!='main_classification':
                            cc=pkg['Calibrators'][mid];p=cl.apply_probability_calibrator(cc,raw,b['Algorithm']);z=cal10[cal10.Model_ID==mid].sort_values(DAY);require(same_identity(z,ca),mid+' classifier calibration identity');pc=cl.apply_probability_calibrator(cc,cl.predict_classifier_bundle(pre,b,ca),b['Algorithm']);a.number(i,mid+' frozen calibration probability',z.Calibrated_Probability,pc,PRED_TOL)
                            for typ in ['Calibrated_0.5','Recall_Target']:
                                q=risk10[(risk10.Model_ID==mid)&(risk10.Threshold_Type==typ)].sort_values(DAY);a.number(i,mid+' '+typ+' frozen probability',q.Calibrated_Probability,p,PRED_TOL)
                require(n_models==len(pkg['Models']),fname+' incomplete reproduction');total+=1
                fail=any(v['Status']=='FAIL' for v in a.rows[start:]);a.packages.append(dict(Module=i,File=fname,Target=t,Model_N=n_models,Max_Prediction_Abs_Diff=max(diff) if diff else np.nan,Status='FAIL' if fail else 'PASS'))
                del pkg
            except Exception as e:a.add(i,'package reproduction '+fname,'FAIL',repr(e));a.packages.append(dict(Module=i,File=fname,Model_N=n_models,Status='FAIL',Detail=repr(e)))
    a.check(12,'all packages reproduced',total==90)

def audit_inner_parquet(c,i):
    a=c.a
    if importlib.util.find_spec('pyarrow') is None or not c.detail_paths.get((i,'inner'),Path('nonexistent')).exists():a.add(i,'inner row audit','NOT_RUN','requires PyArrow and complete inner prediction file');return
    import pyarrow.parquet as pq
    p=c.detail_paths[(i,'inner')];f=pq.ParquetFile(p);total=0;agg=[];is_class=i==10
    if is_class:
        # 766865 rows; each inner candidate/fold/seed group is small enough for exact ranking.
        x=c.detail(10,'inner');a.check(10,'inner label definition',np.array_equal(x.Actual_Exceedance,(x.Observed>.5).astype(int)));a.check(10,'inner sample identity unique',not x.duplicated(['Stream_ID','Outer_Fold','Inner_Fold','Feature_Group','Algorithm','Candidate_ID','Stage','Seed','Sample_ID']).any());s=c.sheet(10,9);kk=['Stream_ID','Outer_Fold','Inner_Fold','Feature_Group','Algorithm','Candidate_ID','Stage','Seed'];
        for key,g in x.groupby(kk,dropna=False):
            stream,fold,inner=key[:3];end=WINDOWS[int(fold)-1][0] if stream=='main_classification' else PROPER[int(fold)-1];bounds=[end//2,2*end//3,5*end//6,end];te=c.frames[TP][c.frames[TP][DAY].between(bounds[int(inner)-1]+1,bounds[int(inner)])];require(same_identity(g,te),'classifier inner identity '+str(key));v=g.Raw_Risk_Score.notna();y=g.Actual_Exceedance[v];sco=g.Raw_Risk_Score[v];both=y.nunique()==2;agg.append(dict(zip(kk,key),Valid_Score_N=int(v.sum()),ROC_AUC=roc_auc_score(y,sco) if both else np.nan,AP=average_precision_score(y,sco) if both else np.nan))
        z=pd.DataFrame(agg);s['Seed']=s.Seed.fillna('None').astype(str);z['Seed']=z.Seed.fillna('None').astype(str);a.compare(i,'inner classifier row-level ranking',s,z,kk,['Valid_Score_N','ROC_AUC','AP']);return
    # 03 and 05 may have millions of predictions. Aggregate each batch then reduce.
    kk=['Target','Outer_Fold','Inner_Fold','Feature_Group','Algorithm','Candidate_ID','Stage','Seed'];cols=kk+['Sample_ID','Date',DAY,'Observed','Predicted','Train_End_Day'];reference={t:g.set_index(ID) for t,g in c.frames.items()}
    for batch in f.iter_batches(batch_size=131072,columns=cols):
        x=batch.to_pandas();total+=len(x);require((x.Train_End_Day<x[DAY]).all(),'inner prediction time leakage');
        for t,g in x.groupby('Target'):
            q=reference[t].loc[g.Sample_ID];require(close(g.Observed,q[t]) and close(g[DAY],q[DAY]) and np.array_equal(pd.to_datetime(g.Date),pd.to_datetime(q.Date)),'inner observation mismatch')
        x['valid']=np.isfinite(x.Predicted).astype(int);e=x.Predicted-x.Observed;x['SSE']=e**2;x['SAE']=abs(e);x['N']=1;agg.append(x.groupby(kk,dropna=False)[['N','valid','SSE','SAE']].sum().reset_index())
    z=pd.concat(agg).groupby(kk,dropna=False).sum().reset_index();z['RMSE']=np.sqrt(div(z.SSE,z.valid));z['MAE']=div(z.SAE,z.valid);z['Valid_Prediction_N']=z.valid;a.check(i,'inner detail complete rows',total==c.m[i]['Inner_Predictions_Rows']);initial=c.sheet(i,8);ensemble=c.sheet(i,12);ensemble=ensemble[ensemble.Inner_Fold!=0];seed=c.sheet(i,11);s=pd.concat([initial,ensemble,seed[seed.Inner_Fold!=0]],ignore_index=True);# initial seed is reused, not duplicated in parquet.
    s=s[~(s.Stage.eq('inner_seed_review')&s.Reused_Initial_Seed.fillna(False).astype(bool))].drop_duplicates(kk);z=z[z.Stage!='inner_baseline'];# baseline inner data separately audited by history features and selections
    s['Seed']=s.Seed.astype(str);z['Seed']=z.Seed.astype(str);a.compare(i,'regression inner row-level metrics',s,z,kk,['N','Valid_Prediction_N','RMSE','MAE','SSE','SAE']);

# Additional independent checks for final risk strata and common support.
def audit_risk_strata(c):
    a=c.a;d=c.sheet(11,3);marks=c.sheet(11,5);d=d.merge(marks,on=['Sample_ID',DAY,'Date','Outer_Fold'],validate='one_to_one',suffixes=('','_mark'));s=c.sheet(11,6)
    for r in s.to_dict('records'):
        q=d if r['Dimension']=='Overall' else d[d[r['Dimension']].astype(str)==str(r['Stratum'])];y=q.Observed;pos=int((y>.5).sum());n=len(y);a.number(11,'observed stratum '+r['Dimension']+'/'+str(r['Stratum']),[r['N'],r['Actual_Exceedance_N'],r['Actual_Within_N'],r['Actual_Exceedance_Rate'],r['Observed_Mean'],r['Observed_Median'],r['Observed_P95'],r['Observed_Max'],r['Severe_Exceedance_N']],[n,pos,n-pos,float(div(pos,n)),y.mean(),y.median(),y.quantile(.95),y.max(),int((y>1).sum())])
    ref=c.sheet(11,4);base=c.frames[TP].set_index(ID);q=marks.copy();x=base.loc[q.Sample_ID,'Inf.TP'].to_numpy();p=ref[ref.Reference_Scope=='Common_Outer_Train'].set_index('Outer_Fold');lo=p.loc[q.Outer_Fold,'Q1'].to_numpy();hi=p.loc[q.Outer_Fold,'Q2'].to_numpy();a.check(11,'common influent stratum labels',np.array_equal(q.Common_Influent_Level,np.select([~np.isfinite(x),x<=lo,x<=hi],['Unknown','Low','Middle'],default='High')))
    # Use native 10 classification labels/scores, not the stricter 11 risk abstention labels.
    rr=c.data['risk10'];r=pd.concat([c.sheet(11,20)],ignore_index=True);r=r[r.Policy=='Raw'];s=c.sheet(11,11);metrics=['N','TN_cls','FP','FN','TP_cls','Recall','FNR','Specificity','Precision','NPV','F1','Balanced_Accuracy','Accuracy','ROC_AUC','AP','Ranking_Evaluable_N','Brier_Score','Log_Loss']
    for mid,g in r.groupby('Risk_Method_ID'):
        g=g.merge(rr[rr.Method==mid][['Sample_ID','Predicted_Exceedance','Actual_Exceedance']],on='Sample_ID',validate='one_to_one',suffixes=('','_check'));require(np.array_equal(g.Actual_Exceedance,g.Actual_Exceedance_check),'classification label identity');g=g.merge(marks[['Sample_ID']+[k for k in marks if k not in g.columns]],on='Sample_ID',validate='one_to_one')
        for row in s[s.Risk_Method_ID==mid].to_dict('records'):
            dim=row['Dimension'];v=g if dim=='Overall' else g[g[dim].astype(str)==str(row['Stratum'])];m=classification(v) if len(v) else {k:np.nan for k in metrics};m['N']=len(v)
            if not len(v):m.update(TN_cls=0,FP=0,FN=0,TP_cls=0,Ranking_Evaluable_N=0)
            a.number(11,'classification subgroup '+mid+'/'+dim+'/'+str(row['Stratum']),[row[k] for k in metrics],[m.get(k,np.nan) for k in metrics])
    w=c.data['risk_wide'];sev=c.data['severe'];a.check(11,'all severe TP events',set(sev.Sample_ID)==set(w.loc[w.Observed>1,'Sample_ID']));a.check(11,'all tracked false negatives',set(c.sheet(11,30).Sample_ID)==set(w.loc[bools(w.Any_FN_or_False_Safe),'Sample_ID']))
    if importlib.util.find_spec('pyarrow') is not None:
        eligible=c.detail(11,'common_support_detail');a.check(11,'common support unique identities',not eligible.duplicated(['Comparison_ID','Scope','Sample_ID']).any());s=c.sheet(11,23);risk=c.detail(11,'risk_sample_detail');raw=risk[risk.Policy=='Raw'];groups=eligible.groupby(['Comparison_ID','Scope']);
        for row in s.to_dict('records'):
            q=raw[raw.Risk_Method_ID==row['Risk_Method_ID']].copy();q['Common_Eligible']=True
            if row['Scope']!='All_records':
                e=groups.get_group((row['Comparison_ID'],row['Scope']));q=q.drop(columns='Common_Eligible').merge(e[['Sample_ID','Common_Eligible']],on='Sample_ID',validate='one_to_one')
            n=int(q.Common_Eligible.sum());q=q[q.Common_Eligible] if row['Denominator_Scope']=='Eligible_subset_only' else q.assign(Decision_Code=np.where(q.Common_Eligible,q.Decision_Code,'Uncertain'));m=risk_metrics(risk_counts(q.Actual_Exceedance.to_numpy(),q.Decision_Code.to_numpy()).sum(0));a.number(11,'common support '+str((row['Comparison_ID'],row['Scope'],row['Denominator_Scope'],row['Side'])),[row['Common_Eligible_N']]+[row[k] for k in m],[n]+list(m.values()))

# Manuscript candidates preserve exact source identity and unrounded values.
def paper_tables(c):
    d=c.data;tables=OrderedDict();index=[]
    def put(name,i,n,df,scope='All saved rows',stream='Descriptive'):
        z=df.copy().reset_index(drop=True);z.insert(0,'Source_Module',f'{i:02d}');z.insert(1,'Source_Sheet',c.source(i,n));z.insert(2,'Evidence_Stream_ID',stream);tables[name]=z;index.append(dict(Output_Sheet=name,Module=f'{i:02d}',Source_Sheet=c.source(i,n),Selection=scope,Evaluation_Stream=stream,Rows=len(z)))
    put('T01_数据描述',1,11,d['description']);put('T02_外层回归',3,21,d['reg_metrics'].query("Model_Role != 'Structure_Best'"),'All non-structure roles','Outer regression')
    put('T03_信息增益',4,17,d['contrasts'].query('Block_Length == 14'),'14-day primary','Outer regression fixed algorithms');put('T04_泛化支持',6,13,d['ad_performance'].query("Model_Role == 'Best_ML' and Dimension in ['Op_Support_P95','Model_Support_P95']"),'Best_ML P95','Outer regression')
    put('T05_预测区间',7,21,d['interval_summary'].query("Interval_Form == 'Symmetric'"),'Symmetric 90/95','Interval regression');put('T06_信息贡献',8,32,d['interpretation_evidence'],'All information groups','Best_Raw_ML explanation')
    r=d['response_summary'];r=r[(r.Dimension==1)|(r.Dimension.astype(str)=='1D')] if pd.api.types.is_numeric_dtype(r.Dimension) else r[r.Dimension.astype(str).str.contains('1')];
    if len(r)==0:r=d['response_summary'][d['response_summary'].Variable_2.isna()]
    put('T07_条件响应',9,8,r[(r.Outer_Fold==0)&r.Roles.str.contains('Best_Raw_ML')&(r.Curve_Scope=='Support_P95')],'Full native support curves','Full fit association')
    put('T08_TP分类概率',10,17,d['class_summary'][~d['class_summary'].Model_Role.str.startswith('Structure_')],'Predefined roles','Multiple classification streams')
    put('T09_TP风险判断',11,17,d['risk_summary'],'Primary support policies','Retrospective risk');put('T10_严重超限',11,29,d['severe'],'All observed TP > 1','Retrospective failure diagnostics')
    put('S01_参考限值分布',1,12,d['reference']);put('S02_插补对比',2,16,c.sheet(2,16),'All','Development-only masking');put('S03_回归分折',3,20,c.sheet(3,20),'All','Outer regression')
    put('S04_块长敏感性',4,20,c.sheet(4,20),'All','Outer regression');put('S05_全量拟合',5,19,d['full_metrics'],'All','Full fit descriptive only');put('S06_阶段泛化',6,24,d['stage_summary'],'All','Stage-start supplement')
    put('S07_区间统计比较',7,32,d['interval_boot'],'All','Interval regression');put('S08_解释稳定性',8,27,d['pi'],'All','Permutation repeats, not sampling CI');put('S09_二维支持',9,37,d['surface_support'],'All','Conditional association');put('S10_分类统计比较',10,30,c.sheet(10,30),'All','Classification paired comparisons')
    put('S11_实际风险分层',11,6,d['risk_observed'],'Common outer training strata','Observed outer TP');put('S12_分类分层',11,11,d['risk_class_strata'],'All','Retrospective classification');put('S13_风险统计比较',11,26,d['risk_delta'],'All','Retrospective risk');put('S14_共同支持',11,23,d['common'],'All','Restricted denominator');put('S15_四指标分布',11,32,d['outer_distribution'],'All','Target-specific outer population');put('S16_分类校准参数',10,19,c.sheet(10,19),'All','Proper training calibration');put('S17_阈值选择',10,22,c.sheet(10,22),'All','Calibration only');put('S18_SHAP稳定性',8,13,c.sheet(8,13),'All','SHAP stability');put('S19_AD敏感性',11,47,c.sheet(11,47),'All','Support sensitivity')
    tables['论文数据来源索引']=pd.DataFrame(index);return tables

def evidence_library(c,tables):
    rows=[]
    def add(sheet,row,metric,limit,lo=None,hi=None,n=None,status='Descriptive',topic=None,method=None,comparator=None,p=None,interval_type='None'):
        z=tables[sheet];r=z.iloc[row];v=r[metric];rows.append(dict(Evidence_ID='E%04d'%(len(rows)+1),Research_Question=topic or sheet,Target=r.get('Target',TP),Evaluation_Stream=r.Evidence_Stream_ID,Method=method or str(r.get('Model_Role',r.get('Method',r.get('Risk_Method_ID',r.get('Information_Group',r.get('Variable_1','')))))),Comparator=comparator or '',Metric=metric,Estimate=v,CI_Lower=r.get(lo,np.nan) if lo else np.nan,CI_Upper=r.get(hi,np.nan) if hi else np.nan,Adjusted_P=r.get(p,np.nan) if p else np.nan,Interval_Type=interval_type,Sample_N=r.get(n,np.nan) if n else r.get('N',np.nan),Evidence_Status='Not_Evaluable' if pd.isna(v) else status,Limitation=limit,Source_Module=r.Source_Module,Source_Sheet=r.Source_Sheet,Output_Sheet=sheet,Output_Excel_Row=row+2,Source_Selection=js({k:clean_text(r[k]) for k in ['Target','Model_Role','Comparison_ID','Contrast_ID','Block_Length','Method','Risk_Method_ID','Policy','Dimension','Stratum','Information_Group','Experiment_ID','Curve_Scope','Level','Metric','Threshold_Type','Stream_ID','Sample_ID'] if k in r.index})))
    for j,r in tables['T02_外层回归'].iterrows():
        for metric in ['RMSE','MAE','R2','Bias']:add('T02_外层回归',j,metric,'Fixed expanding-window test; no external validation.')
    for j,r in tables['T03_信息增益'].iterrows():
        stat='Descriptive'
        if r.Contrast_ID.startswith('ML_vs_'):stat='Supported' if r.RMSE_P025>0 and r.P_Holm<.05 else 'No_Observed_Advantage' if r.RMSE_P975<0 else 'Inconclusive'
        add('T03_信息增益',j,'Point_Delta_RMSE','Positive = error reduction; fixed-prediction MBB, not retraining uncertainty; Holm applies only to 8 centered squared-loss tests.', 'RMSE_P025','RMSE_P975',status=stat,method=r.Contrast_ID,p='P_Holm',interval_type='14-day paired MBB percentile')
    for j,r in tables['T05_预测区间'].iterrows():
        for k in ['PICP','MPIW','Mean_Interval_Score']:add('T05_预测区间',j,k,'Temporal empirical coverage; no distribution-free guarantee under drift.')
    for j,r in tables['T06_信息贡献'].iterrows():
        add('T06_信息贡献',j,'Outer_SHAP_Contribution_pct_PooledAllFolds','Zero allocation for absent features is not evidence of zero effect; no causality.',n='Outer_SHAP_Total_Sample_N');add('T06_信息贡献',j,'PI_Delta_RMSE_Mean','Permutation empirical variation, not a sampling CI; correlated features.', 'PI_P025','PI_P975','PI_Pooled_N',status='Limited_Support' if r.PI_Evaluable_Fold_N<3 else 'Descriptive',interval_type='Permutation percentiles')
    for j,r in tables['T07_条件响应'].iterrows():add('T07_条件响应',j,'Amplitude','Frozen model conditional response on common historical references; no intervention.',n='Common_N',status='Descriptive' if r.Response_Evaluable else 'Limited_Support')
    for j,r in tables['S09_二维支持'].iterrows():add('S09_二维支持',j,'Common_Reference_N','Common support of the entire surface; no optimization or unsupported extrapolation.',status='Limited_Support' if r.Common_Reference_N<30 else 'Descriptive')
    for j,r in tables['T08_TP分类概率'].iterrows():
        for metric in ['Recall','Specificity','Balanced_Accuracy','ROC_AUC','AP','Brier_Score','Log_Loss']:add('T08_TP分类概率',j,metric,'Fold-weighted ranking; probability metrics only for valid probabilities; not equivalent to deployment.')
    for j,r in tables['T09_TP风险判断'].iterrows():
        for metric in ['Determinate_Coverage','False_Safe_Rate','High_Risk_Precision','High_Risk_Recall','Correct_Determinate_Yield']:add('T09_TP风险判断',j,metric,'All 340 test dates with valid TP; false-safe denominator is negative judgments; no lab-time validation.')
    for j,r in tables['S11_实际风险分层'].iterrows():add('S11_实际风险分层',j,'Actual_Exceedance_Rate','Training-relative strata, not causal operating limits.')
    for j,r in tables['S12_分类分层'].iterrows():
        if r.Dimension=='Common_Influent_Level':add('S12_分类分层',j,'Recall','Observed subgroup; small/single-class groups descriptive.')
    return pd.DataFrame(rows)

def audit_scalers(c):
    """Independent training-only interpolation, mechanism features and scaler moments.
    Never call StandardScaler.fit or any model fit; use saved training window identity.
    """
    a=c.a;infl=['Inf.TP','Inf.COD','Inf.NH4+-N','Inf.TN'];eps=1e-6
    for i,j in [(3,7),(5,7),(7,14),(10,7)]:
        d=c.sheet(i,j);ks=['Target','Outer_Fold','Inner_Fold','Feature_Group'] if i!=10 else ['Stream_ID','Outer_Fold','Inner_Fold','Feature_Group']
        for key,g in d.groupby(ks,sort=False):
            t,f,k,group=key;stream=t if i==10 else '';t=TP if i==10 else t;f=int(f);k=int(k);end=696 if i==5 else PROPER[f-1] if i==7 or (i==10 and stream=='calibrated_classification') else WINDOWS[f-1][0];end=end if k==0 else [end//2,2*end//3,5*end//6][k-1];q=c.frames[t][c.frames[t][DAY]<=end].copy();med={}
            need=[] if group=='H-only' else ['Inf.TP'] if group=='Inf.TP-only' else infl
            for col in need:
                raw=q[col].to_numpy(float);v=np.isfinite(raw);p=q[ID].to_numpy(float);ids=np.flatnonzero(v);med[col]=np.median(raw[v]);x=raw.copy()
                for z in np.flatnonzero(~v):
                    ix=np.searchsorted(ids,z);x[z]=med[col]
                    if 0<ix<len(ids):
                        l,r=ids[ix-1],ids[ix]
                        if p[r]-p[l]-1<=7:x[z]=raw[l]+(p[z]-p[l])/(p[r]-p[l])*(raw[r]-raw[l])
                q[col]=x
            if group in ['F1','F3']:
                h=q.HRT;aa=q.Anaerobic_Volume_Fraction;an=q.Anoxic_Volume_Fraction;q['Anaerobic_HRT']=h*aa;q['Anoxic_HRT']=h*an;q['Aerobic_HRT']=h*(1-aa-an);q['C_N_ratio']=q['Inf.COD']/(q['Inf.TN']+eps);q['N_P_ratio']=q['Inf.TN']/(q['Inf.TP']+eps)
                for col,name in zip(['Inf.COD','Inf.TN','Inf.NH4+-N','Inf.TP'],['COD_volumetric_load','TN_volumetric_load','NH4_N_volumetric_load','TP_volumetric_load']):q[name]=q[col]/(h+eps)
            cols=g.Feature.tolist();require(len(cols)==len(set(cols)),'duplicate scaler feature');x=q[cols].to_numpy(float);mean=x.mean(0);var=x.var(0);scale=np.sqrt(var);constant=var<=len(q)*np.finfo(float).eps*var+(len(q)*mean*np.finfo(float).eps)**2;scale[constant]=1.
            a.number(i,'independent training scaler '+str(key),g[['Mean','Variance','Scale']],np.column_stack([mean,var,scale]),1e-9)
            if 'Training_N' in g:a.check(i,'training scaler n '+str(key),g.Training_N.eq(len(q)).all())
            if 'Training_Median' in g:a.number(i,'training scaler medians '+str(key),g.Training_Median,[med.get(col,np.nan) for col in cols]);a.check(i,'training scaler hash '+str(key),g.Training_Sample_Hash.eq(training_identity(q)).all())
    # Exact train/validation roles and historical-date identity are checked separately.


def draw_figures(c,tables,out):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts={f.name for f in font_manager.fontManager.ttflist};font='Times New Roman' if 'Times New Roman' in fonts else 'DejaVu Serif';plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'legend.fontsize':8,'savefig.dpi':DPI,'figure.dpi':120})
    c.a.add(12,'figure font','PASS' if font=='Times New Roman' else 'WARNING',font,False);directory=out/'figures';directory.mkdir(exist_ok=True)
    colors=['#315C85','#AE7143','#568A74','#8E8F95'];data=c.data
    def save(fig,name,src):
        path=directory/(name+'.png');fig.tight_layout();fig.savefig(path,dpi=DPI,bbox_inches='tight',facecolor='white');plt.close(fig);c.a.figures.append(dict(File='figures/'+path.name,Source_Sheets=src,SHA256=sha(path),Bytes=path.stat().st_size,DPI=DPI,Font=font))
    def panel(ax,letter):ax.text(-.08,1.04,'('+letter+')',transform=ax.transAxes,fontweight='bold')
    z=data['clean'][[ID,DAY,'Date','Aerobic_DO']+TARGETS].copy();tables['F01_时间序列数据']=z
    fig,axs=plt.subplots(5,1,figsize=(7.2,7.5),sharex=True)
    for j,(ax,key) in enumerate(zip(axs,TARGETS+['Aerobic_DO'])):
        ax.plot(z[DAY],z[key],lw=.65,color=colors[0]);ax.set_ylabel((SHORT.get(key,'DO'))+' (mg/L)');ax.axhline(LIMITS.get(key,2.),color=colors[1],ls='--',lw=.8)
        for _,lo,hi in WINDOWS:ax.axvline(lo,color='0.75',lw=.5)
        panel(ax,chr(97+j))
    axs[-1].set_xlabel('Calendar day');save(fig,'Fig01_data_and_time_windows','01_04; F01_时间序列数据')
    z=data['outer'];z=z[z.Model_Role=='Selected_Predictor'][['Target','Sample_ID',DAY,'Outer_Fold','Observed','Predicted','Model_ID','Algorithm']].copy();tables['F02_外层预测数据']=z
    fig,axs=plt.subplots(2,2,figsize=(7.2,6))
    for j,(ax,t) in enumerate(zip(axs.flat,TARGETS)):
        q=z[z.Target==t];lo=min(q.Observed.min(),q.Predicted.min());hi=max(q.Observed.max(),q.Predicted.max());ax.scatter(q.Observed,q.Predicted,s=9,alpha=.65,color=colors[0]);ax.plot([lo,hi],[lo,hi],ls='--',color='0.5',lw=.8);m=regression(q.Observed,q.Predicted);ax.set_title(f'{SHORT[t]}: RMSE {m["RMSE"]:.3g}, $R^2$ {m["R2"]:.3f}');ax.set(xlabel='Observed (mg/L)',ylabel='Predicted (mg/L)');panel(ax,chr(97+j))
    save(fig,'Fig02_outer_predictions','03_27; F02_外层预测数据')
    z=tables['T03_信息增益'];fig,axs=plt.subplots(2,2,figsize=(7.6,5.8))
    for j,(ax,t) in enumerate(zip(axs.flat,TARGETS)):
        q=z[z.Target==t].set_index('Contrast_ID').loc[['Delta_M0','Delta_M1','Delta_H0','Delta_H1','Delta_Raw','ML_vs_lag1','ML_vs_roll3']];yy=np.arange(len(q));ax.hlines(yy,q.RMSE_P025,q.RMSE_P975,color=colors[0]);ax.scatter(q.Point_Delta_RMSE,yy,s=19,color=colors[0]);ax.axvline(0,color='0.5',lw=.7);ax.set_yticks(yy);ax.set_yticklabels(q.index);ax.invert_yaxis();ax.set_title(SHORT[t]);ax.set_xlabel('RMSE contrast (mg/L)');panel(ax,chr(97+j))
    save(fig,'Fig03_information_contrasts','T03_信息增益')
    z=tables['T04_泛化支持'];fig,axs=plt.subplots(2,2,figsize=(7.2,5.5))
    for j,(ax,t) in enumerate(zip(axs.flat,TARGETS)):
        q=z[(z.Target==t)&(z.N>0)].copy();q['Label']=q.Level.map(str);ax.bar(np.arange(len(q)),q.RMSE,color=[colors[0] if v=='Op_Support_P95' else colors[2] for v in q.Dimension]);ax.set_xticks(range(len(q)));ax.set_xticklabels([f'{l}\n(n={n})' for l,n in zip(q.Label,q.N)],rotation=25,ha='right',fontsize=7);ax.set_title(SHORT[t]);ax.set_ylabel('RMSE (mg/L)');panel(ax,chr(97+j))
    save(fig,'Fig04_generalization_AD','T04_泛化支持')
    z=data['intervals'];z=z[(z.Target==TP)&(z.Interval_Form=='Symmetric')&(z.Level==90)&(z.Method=='Selected_Predictor')].sort_values(DAY)[['Sample_ID',DAY,'Observed','Predicted','Lower_Raw','Upper_Raw','Outer_Fold']];tables['F05_TP区间数据']=z
    fig,axs=plt.subplots(2,1,figsize=(7.3,5.5),gridspec_kw={'height_ratios':[1.6,1]});ax=axs[0];ax.fill_between(arr(z[DAY]),arr(z.Lower_Raw),arr(z.Upper_Raw),color=colors[0],alpha=.18,label='90% interval');ax.plot(z[DAY],z.Predicted,color=colors[0],lw=.7,label='Point prediction');ax.scatter(z[DAY],z.Observed,s=6,color='0.2',label='Observed');ax.axhline(.5,color=colors[1],ls='--',lw=.8);ax.set(xlabel='Calendar day',ylabel='TP (mg/L)');ax.legend(ncol=3);panel(ax,'a');q=tables['T05_预测区间'].query('Level == 90');ax=axs[1];xx=np.arange(4);ax.bar(xx-.18,[q[(q.Target==t)&(q.Method=='Selected_Predictor')].PICP.iloc[0] for t in TARGETS],.36,color=colors[0],label='Selected');ax.bar(xx+.18,[q[(q.Target==t)&(q.Method=='roll3')].PICP.iloc[0] for t in TARGETS],.36,color=colors[2],label='roll3');ax.axhline(.9,color='0.5',ls='--',lw=.8);ax.set_xticks(xx);ax.set_xticklabels([SHORT[t] for t in TARGETS]);ax.set_ylabel('Empirical coverage');ax.set_ylim(0,1.05);ax.legend();panel(ax,'b');save(fig,'Fig05_temporal_prediction_intervals','F05_TP区间数据; T05_预测区间')
    z=tables['T06_信息贡献'];z=z[z.Group_Level=='Primary'];fig,axs=plt.subplots(1,2,figsize=(7.6,3.7));ax=axs[0];bottom=np.zeros(4)
    for j,(g,q) in enumerate(z.groupby('Information_Group',sort=False)):
        v=q.set_index('Target').Outer_SHAP_Contribution_pct_PooledAllFolds.reindex(TARGETS).fillna(0).to_numpy();ax.bar(np.arange(4),v,bottom=bottom,label=g,color=colors[j%4]);bottom+=v
    ax.set_xticks(range(4));ax.set_xticklabels([SHORT[t] for t in TARGETS]);ax.set_ylabel('SHAP allocation (%)');ax.legend(fontsize=6);panel(ax,'a');ax=axs[1];q=z[z.Target==TP];xx=np.arange(len(q));ax.hlines(xx,q.PI_P025,q.PI_P975,color=colors[0]);ax.scatter(q.PI_Delta_RMSE_Mean,xx,color=colors[0]);ax.set_yticks(xx);ax.set_yticklabels(q.Information_Group);ax.axvline(0,color='0.5',lw=.7);ax.set_xlabel('TP permutation RMSE change (mg/L)');ax.set_title('Empirical permutation percentiles');panel(ax,'b');save(fig,'Fig06_information_dependence','T06_信息贡献')
    z=data['response_curves'];z=z[(z.Outer_Fold==0)&z.Roles.str.contains('Best_Raw_ML')&(z.Curve_Scope=='Support_P95')&z.Target.isin(TARGETS[:2])&z.Variable_1.isin(['Aerobic_DO','Anaerobic_Feed_Fraction'])&z.Variable_2.isna()];tables['F07_响应绘图数据']=z.copy();fig,axs=plt.subplots(2,2,figsize=(7.2,5.3))
    for j,(ax,(t,var)) in enumerate(zip(axs.flat,[(t,v) for t in TARGETS[:2] for v in ['Aerobic_DO','Anaerobic_Feed_Fraction']])):
        q=z[(z.Target==t)&(z.Variable_1==var)&bools(z.Response_Evaluable)].sort_values('Level_1');ax.set_title(SHORT[t]+' / '+('DO' if var=='Aerobic_DO' else 'Feed fraction'));ax.set_xlabel('DO (mg/L)' if var=='Aerobic_DO' else 'Anaerobic feed fraction');ax.set_ylabel('Centered prediction (mg/L)');ax.axhline(0,color='0.6',lw=.6)
        if len(q):ax.plot(q.Level_1,q.Centered_PDP,marker='o',ms=3,lw=.8,color=colors[0]);ax.set_title(ax.get_title()+f' (n={int(q.Common_N.iloc[0])})')
        else:ax.text(.5,.5,'Insufficient common support',ha='center',transform=ax.transAxes)
        panel(ax,chr(97+j))
    save(fig,'Fig07_supported_conditional_response','F07_响应绘图数据; T07_条件响应')
    z=tables['T08_TP分类概率'];ids=['regression_threshold|Lag1_Baseline|Concentration_0.5','regression_threshold|Roll3_Baseline|Concentration_0.5','regression_threshold|Regression_Selected|Concentration_0.5','main_classification|Best_Direct_Classifier|Native','main_classification|Inf.TP_only_Logistic|Native'];q=z.set_index('Method').loc[ids];fig,axs=plt.subplots(1,2,figsize=(7.6,3.9));ax=axs[0];xx=np.arange(5);ax.bar(xx-.18,q.Balanced_Accuracy,.36,label='BA',color=colors[0]);ax.bar(xx+.18,q.ROC_AUC,.36,label='AUC',color=colors[2]);ax.set_xticks(xx);ax.set_xticklabels(['lag1','roll3','Regression','Direct','Influent only'],rotation=30,ha='right');ax.set_ylim(0,1.05);ax.legend();panel(ax,'a');ax=axs[1];q=z[(z.Stream_ID=='calibrated_classification')&z.Model_Role.isin(['Best_Direct_Classifier','Inf.TP_only_Logistic'])&z.Threshold_Type.isin(['Native','Calibrated_0.5'])];
    for j,(role,g) in enumerate(q.groupby('Model_Role')):
        g=g.set_index('Threshold_Type').loc[['Native','Calibrated_0.5']];ax.bar(np.arange(2)+(j-.5)*.34,g.Brier_Score,.34,color=colors[j],label='Complex' if role=='Best_Direct_Classifier' else 'Influent only')
    ax.set_xticks([0,1]);ax.set_xticklabels(['Uncalibrated','Calibrated']);ax.set_ylabel('Brier score');ax.legend();panel(ax,'b');save(fig,'Fig08_TP_classification_probability','T08_TP分类概率')
    z=tables['S11_实际风险分层'];q=z[(z.Dimension=='Common_Influent_Level')&z.Stratum.isin(['Low','Middle','High'])].set_index('Stratum').loc[['Low','Middle','High']];fig,axs=plt.subplots(1,2,figsize=(7.4,3.6));ax=axs[0];ax.bar(range(3),q.Actual_Exceedance_Rate,color=colors[0]);ax.set_xticks(range(3));ax.set_xticklabels([f'{v}\n(n={n})' for v,n in zip(q.index,q.N)]);ax.set_ylabel('Observed exceedance fraction');ax.set_ylim(0,1.05);panel(ax,'a');ax=axs[1];q=data['severe'].copy();q=q[bools(q.Common_Regression_Direct_FN)];ax.bar(np.arange(len(q))-.19,q.Observed,.38,color=colors[1],label='Observed');ax.bar(np.arange(len(q))+.19,q.Regression_Predicted_Concentration,.38,color=colors[0],label='Regression');ax.set_xticks(range(len(q)));ax.set_xticklabels(q.Sample_ID.astype(str));ax.axhline(.5,color='0.5',ls='--',lw=.7);ax.set(xlabel='Sample ID',ylabel='TP (mg/L)');ax.legend();panel(ax,'b');save(fig,'Fig09_TP_strata_and_failures','S11_实际风险分层; T10_严重超限')
    z=tables['T09_TP风险判断'];q=z[(z.Risk_Method_ID.str.startswith('interval_regression|'))&z.Policy.isin(['Raw','Full_Conditional'])].copy();q['Label']=q.Risk_Method_ID.str.replace('interval_regression|','',regex=False).str.replace('Selected_Predictor','ML',regex=False)+' / '+q.Policy.map({'Raw':'Raw','Full_Conditional':'Full'});fig,ax=plt.subplots(figsize=(7.4,4));yy=np.arange(len(q));bottom=np.zeros(len(q));
    for k,col,label in [('Correct_Determinate_Yield',colors[2],'Correct determinate'),('Uncertain_Rate',colors[3],'Uncertain')]:
        v=q[k].to_numpy();ax.barh(yy,v,left=bottom,color=col,label=label);bottom+=v
    ax.barh(yy,1-bottom,left=bottom,color=colors[1],label='Incorrect determinate');ax.set_yticks(yy);ax.set_yticklabels(q.Label,fontsize=8);ax.invert_yaxis();ax.set(xlabel='Fraction of all valid TP test records',xlim=(0,1));ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3);save(fig,'Fig10_risk_coverage_tradeoff','T09_TP风险判断')

# I/O: one workbook, one logical audit detail file, one manifest, PNG only.
def publish_directory(stage,dest):
    stage,dest=Path(stage),Path(dest);backup=dest.with_name(dest.name+'.previous')
    require(not backup.exists(),'previous publication backup exists; inspect '+str(backup))
    if dest.exists():dest.rename(backup)
    try:stage.rename(dest)
    except Exception:
        if backup.exists() and not dest.exists():backup.rename(dest)
        raise
    if backup.exists():shutil.rmtree(backup)

def output_tables(c,paper):
    a=c.a;checks=pd.DataFrame(a.rows);issues=checks[checks.Status!='PASS'].copy();summary=checks.groupby(['Module','Status']).size().unstack(fill_value=0).reset_index();cfg={'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'REVIEW_TEST' if c.review else 'FORMAL','Calendar_Days':696,'Outer_Windows':WINDOWS,'Proper_End':PROPER,'Block_Lengths':BLOCKS,'Bootstrap_Repeats':REPEATS,'Bootstrap_Seed':SEED,'Numeric_Tolerance':TOL,'Prediction_Tolerance':PRED_TOL,'Model_Refit_Count':0,'Calibration_Refit_Count':0,'Threshold_Reselection_Count':0,'Hyperparameter_Reselection_Count':0,'Time_Availability_Status':'Unverified_date_only','Deployment_Status':'Not_verified','Figure_DPI':DPI,'Figure_Format':'PNG','Output_Policy':'No upstream modification; frozen predictions only; fixed-result statistical audit'}
    tab=OrderedDict([('01_最终审计总览',summary),('02_运行配置',pd.DataFrame([dict(Key=k,Value=js(v)) for k,v in cfg.items()])),('03_模块血缘索引',pd.DataFrame(a.lineage)),('04_文件指纹核查',pd.DataFrame(a.files)),('05_样本与方法核查',checks),('06_模型包复现',pd.DataFrame(a.packages)),('07_明细文件核查',pd.DataFrame(a.details)),('08_数值独立复算',pd.DataFrame(a.numbers)),('09_审计问题及限制',issues)])
    if paper:
        ev=evidence_library(c,paper);tab['20_核心科学证据']=ev;tab['21_研究结论边界']=c.data['boundary'];tab.update(paper)
    tab['图件数据索引']=pd.DataFrame(a.figures);return tab,cfg

def write_result(c,stage,tab,cfg,status,start):
    import openpyxl
    a=c.a;book=stage/BOOK;parts=[]
    for name,rows in [('Check',a.rows),('Numeric',a.numbers),('File',a.files),('Lineage',a.lineage),('Model_package',a.packages),('Parquet_dataset',a.details)]:
        if rows:
            d=pd.DataFrame(rows);d.insert(0,'Detail_Dataset',name);parts.append(d)
    detail=pd.concat(parts,ignore_index=True,sort=False) if parts else pd.DataFrame({'Detail_Dataset':pd.Series(dtype='str')})
    # Module may be numeric or text, normalize only audit metadata, not scientific values.
    for k in detail.select_dtypes(include=['object']).columns:
        if k=='Critical':detail[k]=detail[k].astype('boolean')
        else:detail[k]=detail[k].astype('string')
    if importlib.util.find_spec('pyarrow') is not None:
        import pyarrow as pa,pyarrow.parquet as pq
        path=stage/'final_audit_detail.parquet';table=pa.Table.from_pandas(detail,preserve_index=False);pq.write_table(table,path,compression='zstd');back=pq.read_table(path);require(table.equals(back,check_metadata=False),'audit detail readback mismatch');format_='parquet'
    else:
        require(c.review or status=='FAIL','PyArrow is required in formal mode');path=stage/'final_audit_detail.csv.gz';detail.to_csv(path,index=False,compression='gzip');back=pd.read_csv(path);require(len(back)==len(detail) and list(back)==list(detail),'audit diagnostic CSV readback');format_='diagnostic_csv_gzip'
    record=dict(File=path.name,Rows=len(detail),SHA256=sha(path),Bytes=path.stat().st_size,Format=format_,Dataset_Counts={str(k):int(v) for k,v in detail.Detail_Dataset.value_counts().items()},Columns=list(detail),Readback_Verified=True)
    tab['最终文件索引']=pd.DataFrame([dict(File=path.name,Kind='Merged audit detail',Rows=len(detail),SHA256=record['SHA256'])]+a.figures+[dict(File=BOOK,Kind='Workbook; SHA in manifest'),dict(File=MANIFEST,Kind='Manifest')]);tab['01_最终审计总览'].insert(0,'Audit_Status',status)
    with pd.ExcelWriter(book,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        for name,d in tab.items():
            require(len(name)<=31 and len(d)<1048576,name+' Excel limits');d.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes(1,0)
            if len(d.columns):ws.autofilter(0,0,len(d),len(d.columns)-1);ws.set_column(0,len(d.columns)-1,18)
    w=openpyxl.load_workbook(book,read_only=True,data_only=True)
    try:
        require(set(w.sheetnames)==set(tab),'workbook sheet names differ')
        for name,d in tab.items():
            if len(d.columns):require(w[name].max_row==len(d)+1 and list(next(w[name].values))==list(d.columns),name+' readback rows/headers')
    finally:w.close()
    # Re-read numerical tables, not just their headers.
    for name,d in tab.items():
        if name.startswith(('T','S','F')) or name in ['08_数值独立复算','20_核心科学证据']:
            r=pd.read_excel(book,sheet_name=name);cols=list(d.select_dtypes(include=[np.number]).columns);require(len(r)==len(d) and (not cols or close(d[cols],r[cols])),name+' numeric readback')
    versions={}
    for p in ['numpy','pandas','scipy','scikit-learn','xgboost','joblib','openpyxl','xlsxwriter','matplotlib','pyarrow']:
        try:versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:versions[p]='Missing'
    versions['Python']=platform.python_version()
    manifest=dict(Run_Status='SUCCESS' if not c.review else 'REVIEW_TEST',Audit_Status=status,Formal_Acceptance=(not c.review and status in ['PASS','PASS_WITH_LIMITATIONS']),Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Script_SHA256=sha(Path(__file__)),Run_UTC=datetime.now(timezone.utc).isoformat(),Config=cfg,Config_Fingerprint=fp(cfg),Dependency_Versions=versions,Input_Fingerprints={str(p):v for p,v in c.h.items()},Upstream_Manifest_SHA256={f'{i:02d}':sha(p['manifest']) for i,p in c.paths.items() if p['manifest'].is_file()},Workbook=BOOK,Workbook_SHA256=sha(book),Worksheet_Rows={k:len(v) for k,v in tab.items()},Detail_Files={'final_audit_detail':record},Figures=a.figures,Check_Count=len(a.rows),Status_Counts={str(k):int(v) for k,v in pd.Series([r['Status'] for r in a.rows]).value_counts().items()},Frozen_Package_Reproduction_Count=sum(r['Status']=='PASS' for r in a.packages),Model_Refit_Count=0,Calibration_Refit_Count=0,Threshold_Reselection_Count=0,Hyperparameter_Reselection_Count=0,Readback_Verified=True,Elapsed_Seconds=time.time()-start)
    (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');require(json.loads((stage/MANIFEST).read_text(encoding='utf-8'))['Workbook_SHA256']==sha(book),'manifest readback');return manifest

def self_test():
    checks=[]
    def ck(name,v):require(v,name);checks.append(name)
    ck('negative R2 retained',regression([1,2,3],[3,3,3])['R2']==-1.5);ck('regression error',close(regression([1,2],[1,4])['RMSE'],np.sqrt(2)));ck('zero risk denominator',np.isnan(risk_metrics([0,0,1,3,2,4])['False_Safe_Rate']));ck('risk coverage',close(risk_metrics([2,1,0,3,2,2])['Determinate_Coverage'],.6));ck('interval inclusive',intervals([0,1],[0,0],[1,1],90)['PICP']==1);ck('interval score',close(intervals([2],[0],[1],90)['Mean_Interval_Score'],21));y=np.array([0,1,1,0]);score=np.array([.2,.8,.2,.2]);w=np.array([[1,1,1,1],[2,1,3,1]]);m=weighted_binary([y,score>=.5,score,score],np.ones(4),w)
    for j in range(2):ck('tied weighted AUC '+str(j),close(m['ROC_AUC'][j],roc_auc_score(y,score,sample_weight=w[j])));ck('weighted AP '+str(j),close(m['AP'][j],average_precision_score(y,score,sample_weight=w[j])))
    for b in BLOCKS:
        v,_=draws(b,10);ck('calendar '+str(b),v.shape==(11,348) and np.array_equal(v.sum(1),np.full(11,348)) and all(np.all(v[:,FOLDS==f].sum(1)==n) for f,n in enumerate(LENGTHS,1)))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);d=p/'dest';d.mkdir();(d/'old').write_text('old');s=p/'stage';s.mkdir();(s/'new').write_text('new');publish_directory(s,d);ck('atomic publication',not (d/'old').exists() and (d/'new').read_text()=='new');ck('hash',sha(d/'new')==hashlib.sha256(b'new').hexdigest())
    # Regression tests for 06 role-scoped AD: missing requested rows must fail.
    te=pd.DataFrame({ID:[1,2],'Date':pd.to_datetime(['2024-01-01','2024-01-02']),DAY:[1,2]});ident=te.rename(columns={ID:'Sample_ID'});roles={'Best_ML':'m','Best_Raw_ML':'m','Selected_Predictor':'m','Best_H_only_ML':'h'};scope=['Best_ML','Best_Raw_ML','Selected_Predictor']
    full=ident.assign(Model_ID='m',Distance=[.1,.2],Support_P95=['In-AD','Out-of-AD'])
    h=ident.assign(Model_ID='h',Model_Role='Best_H_only_ML',Model_Distance=np.nan,Model_Support_P95='Not-requested');r=pd.concat([h]+[ident.assign(Model_ID='m',Model_Role=role,Model_Distance=[.1,.2],Model_Support_P95=['In-AD','Out-of-AD']) for role in scope],ignore_index=True)
    ck('unrequested H-only AD excluded',select_outer_ad_reference('h',roles,scope,r,full,te) is None)
    ck('requested Full AD preserved',close(select_outer_ad_reference('m',roles,scope,r,full,te).Model_Distance,[.1,.2]))
    both=dict(roles,Best_H_only_ML='m');r2=pd.concat([h.assign(Model_ID='m'),r[r.Model_ID=='m']],ignore_index=True);ck('shared model with unrequested role first',close(select_outer_ad_reference('m',both,scope,r2,full,te).Model_Distance,[.1,.2]))
    def rejects(f):
        try:f()
        except ValueError:return True
        return False
    ck('missing requested Full AD rejected',rejects(lambda:select_outer_ad_reference('m',roles,scope,r,full.iloc[:0],te)))
    ck('duplicate requested Full AD rejected',rejects(lambda:select_outer_ad_reference('m',roles,scope,r,pd.concat([full,full.iloc[:1]]),te)))
    ck('inconsistent requested role AD rejected',rejects(lambda:select_outer_ad_reference('m',roles,scope,r,full.assign(Distance=[.3,.4]),te)))
    ck('NaN equality',close([1,np.nan],[1,np.nan]));ck('NaN not zero',not close([np.nan],[0]));ck('reference windows',sum(LENGTHS)==348 and all(p<e<lo<=hi for p,(e,lo,hi) in zip(PROPER,WINDOWS)));print('SELF_TEST PASS:',len(checks),'checks')

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--self-test',action='store_true');parser.add_argument('--review-flat',action='store_true',help='Incomplete attachment review; never formal acceptance');parser.add_argument('--no-figures',action='store_true',help='Attachment review only');args=parser.parse_args(argv)
    if args.self_test:self_test();return 0
    require(not args.no_figures or args.review_flat,'--no-figures only for review');logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');start=time.time();a=Audit();c=Project(args.root,a,args.review_flat);base=c.root if c.review else c.root/'outputs';base.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.12_staging_',dir=base));paper=OrderedDict();status='FAIL'
    try:
        a.task(12,'formal project registry and lineage',c.gate)
        ready=all(c.ready.get(i,False) for i in range(1,12));critical=any(r['Status']=='FAIL' and r['Critical'] for r in a.rows)
        if ready and (c.review or not critical):
            a.task(12,'Parquet schema and row counts',c.scan_details)
            for i,fn in [(1,audit_data),(3,audit_temporal),(3,audit_scalers),(3,audit_regression),(4,audit_04),(5,audit_05),(6,audit_06),(7,audit_07),(8,audit_08),(9,audit_09),(10,audit_10),(11,audit_11),(11,audit_risk_strata)]:a.task(i,fn.__name__,lambda fn=fn:fn(c))
            for i in [3,5,10]:a.task(i,'inner Parquet reconstruction',lambda i=i:audit_inner_parquet(c,i))
            a.task(12,'frozen model reproduction',lambda:reproduce_packages(c))
            a.task(12,'verify upstream unchanged',lambda:a.check(12,'all input fingerprints unchanged',all(p.is_file() and sha(p)==v for p,v in c.h.items())))
        else:a.add(12,'subsequent audits','NOT_RUN','Input registry not accepted')
        status=a.status(c.review)
        if not any(r['Status']=='FAIL' and r['Critical'] for r in a.rows) and (c.review or status!='FAIL'):
            def make_paper():
                nonlocal paper
                paper=paper_tables(c)
                if not args.no_figures:draw_figures(c,paper,stage)
            a.task(12,'candidate manuscript evidence and figures',make_paper);status=a.status(c.review)
            if any(r['Status']=='FAIL' and r['Critical'] for r in a.rows):paper=OrderedDict();shutil.rmtree(stage/'figures',ignore_errors=True);a.figures=[]
        try:tab,cfg=output_tables(c,paper)
        except Exception as exc:
            a.add(12,'evidence assembly','FAIL',repr(exc));status=a.status(c.review);paper=OrderedDict();shutil.rmtree(stage/'figures',ignore_errors=True);a.figures=[];tab,cfg=output_tables(c,paper)
        manifest=write_result(c,stage,tab,cfg,status,start)
        dest=base/(OUT+'_review' if c.review else OUT if manifest['Formal_Acceptance'] else OUT+'_failed');publish_directory(stage,dest);LOG.info('Audit_Status=%s; %s',status,dest);return 0 if manifest['Formal_Acceptance'] or (c.review and status=='REVIEW_INCOMPLETE') else 2
    finally:
        for b in c.books.values():b.close()
        if stage.exists():shutil.rmtree(stage)

if __name__=='__main__':sys.exit(main())
