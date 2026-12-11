# -*- coding: utf-8 -*-
"""09 | A2O conditional response. Python 3.8+, formal run uses frozen 03/05 models.
No estimator fitting, no optimization, no causal or steady-state claims.
Run in original project environment: python scripts/09_conditional_response.py
Self-test: python scripts/09_conditional_response.py --self-test
All reference rows are real training observations; scenario rows are NOT observations.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse, hashlib, importlib, json, logging, math, platform, sys, tempfile, time, shutil
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from threadpoolctl import threadpool_limits

VERSION='A2O_09_conditional_response_v1.1.1'
INTERFACE_VERSION='A2O_conditional_response_interface_v2'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'09_conditional_response'
WORKBOOK='A2O_条件响应分析结果.xlsx'
MANIFEST='conditional_response_manifest.json'
DETAIL_NAMES={'response_part01':'conditional_response_detail_part01.parquet','response_part02':'conditional_response_detail_part02.parquet','boot':'response_bootstrap_detail.parquet'}
RESPONSE_PARTS=['response_part01','response_part02']
MODEL_ID_FIELDS=['Stream_ID','Training_Sample_Hash','Explanation_Population_Hash','Feature_Order_Hash','Operation_AD_Reference_ID','Model_AD_Reference_ID']
TARGETS=['eff.TP','eff.TN','eff.NH4+-N','eff.COD']
SHORT=dict(zip(TARGETS,['TP','TN','NH4','COD']))
ID,DATE,DAY='样本序号','Date','Calendar_Day'
OP=['Aerobic_DO','HRT','Anaerobic_Feed_Fraction','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
INF=['Inf.TP','Inf.COD','Inf.NH4+-N','Inf.TN']
LABEL=dict(zip(OP,['DO (mg/L)','HRT (h)','Anaerobic feed fraction','Anaerobic volume fraction','Anoxic volume fraction']))
FIXED={t:[('F0','SVR'),('F2','SVR')] if t in TARGETS[:2] else [('F2','ElasticNet')] for t in TARGETS}
PAIRS={TARGETS[0]:[(OP[0],OP[1]),(OP[0],OP[3]),(OP[1],OP[3])],TARGETS[1]:[(OP[0],OP[1])],TARGETS[2]:[],TARGETS[3]:[]}
REPEATS=500; BLOCKS=[14,7,28]; SEED=20260620; MIN_SUPPORT=30; ICE_N=120; ZERO=1e-12; DPI=600
LOG=logging.getLogger('A2O.09')

def require(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha256_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(x):return hashlib.sha256(js(x).encode('utf-8')).hexdigest()
def close(a,b,tol=1e-9):return bool(np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=tol,atol=tol,equal_nan=True))
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,obj):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)
class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append(dict(Check=name,Status='PASS' if bool(ok) else 'FAIL',Detail=str(detail)));require(ok,name+': '+str(detail))
def add(rows,key,data,**meta):
    d=data.copy() if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    for k,v in meta.items():d[k]=v
    if len(d):rows[key].append(d)
def rho(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x)<=ZERO or np.ptp(y)<=ZERO:return np.nan
    return float(spearmanr(x,y)[0])

def curve_metrics(levels,curve,sd,threshold=.8):
    a=np.asarray(curve,float);n=len(a)
    if n==0 or not np.isfinite(a).all():return dict(Grid_N=n,Amplitude=np.nan,Normalized_Amplitude=np.nan,Baseline_SD=sd,High_Low_Delta=np.nan,Rho=np.nan,Direction='Not-evaluable')
    if n==1:return dict(Grid_N=n,Amplitude=np.nan,Normalized_Amplitude=np.nan,Baseline_SD=sd,High_Low_Delta=np.nan,Rho=np.nan,Direction='Single_level')
    amp=float(np.ptp(a));r=rho(levels,a);near=amp<=max(ZERO,.02*sd)
    label='Single_level' if n==1 else ('Near_zero' if near else ('Two_levels_increase' if a[-1]>a[0] else 'Two_levels_decrease') if n==2 else ('Increasing' if r>=threshold else 'Decreasing' if r<=-threshold else 'Nonmonotone_or_platform'))
    return dict(Grid_N=n,Amplitude=amp,Normalized_Amplitude=amp/sd if sd>ZERO else np.nan,Baseline_SD=sd,High_Low_Delta=float(a[-1]-a[0]),Rho=r,Direction=label)

def nonadditivity(surface,baseline_sd=0.):
    a=np.asarray(surface,float)
    if a.ndim!=2 or min(a.shape)<2 or not np.isfinite(a).all() or a.std()<=ZERO or np.ptp(a)<=max(ZERO,.02*baseline_sd):return np.nan
    return float(np.sqrt(np.mean((a-a.mean(0)[None,:]-a.mean(1)[:,None]+a.mean())**2))/a.std())

def build_grid(values):
    a=np.round(np.asarray(values,float),8);require(len(a)>0 and np.isfinite(a).all(),'invalid grid source')
    u=np.unique(a);return u if len(u)<=21 else np.unique(np.round(np.quantile(a,np.linspace(.05,.95,21)),8))

def common_grid(refs,v):
    # earliest training grid only; do not use later test/full-data levels to extend it.
    g=build_grid(refs[0]['train'][v]);lo=max(float(np.round(r['train'][v],8).min()) for r in refs);hi=min(float(np.round(r['train'][v],8).max()) for r in refs)
    g=g[(g>=lo)&(g<=hi)]
    for r in refs:
        u=np.unique(np.round(r['train'][v],8))
        if len(u)<=21:g=g[np.isin(g,u)]
    return g

def check_dependencies():
    pkgs={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','Pillow':'PIL','pyarrow':'pyarrow'}
    out={'Python':platform.python_version()}
    for p,m in pkgs.items():
        try:importlib.import_module(m);out[p]=version(p)
        except Exception as e:raise RuntimeError('依赖 '+p+' 不可用；请使用03—08原环境：'+str(e)) from e
    return out

def load_project_context(root,audit,versions,verify_models=True,verify_details=True):
    root=Path(root).resolve();sys.path.insert(0,str(root/'scripts'));im=importlib.import_module('08_model_interpretation')
    audit.check('08模块路径及版本',Path(im.__file__).resolve()==root/'scripts'/'08_model_interpretation.py' and im.VERSION=='A2O_08_model_interpretation_v1.1.0' and im.INTERFACE_VERSION=='A2O_model_interpretation_interface_v2')
    ctx=im.load_project_context(root,audit,versions,verify_models=verify_models)
    d=root/'outputs'/'08_model_interpretation';m=im.load_interpretation_results(d,load_tables=False,verify_details=verify_details)
    audit.check('08修正版正式结果',m['Script_Version']==im.VERSION and m['Config']['Mode']=='FORMAL' and m['Config']['Run_From_Scratch'] and m['Check_Count']>0 and m['Unique_Explained_Model_Count']==45 and m['Model_Refit_Count']==0 and m['Interface_Version']==im.INTERFACE_VERSION and m['Logical_Datasets']['pi']['Parts']==['pi_part01','pi_part02'])
    for k,v in ctx['hashes'].items():audit.check('08血缘 '+k,m['Fingerprints'].get(k)==v)
    paths={'Model_Interpretation_Script_SHA256':root/'scripts'/'08_model_interpretation.py','Model_Interpretation_Workbook_SHA256':d/im.WORKBOOK,'Model_Interpretation_Manifest_SHA256':d/im.MANIFEST}
    for k,p in paths.items():ctx['paths'][k]=p;ctx['hashes'][k]=sha256_file(p)
    for k,r in m['Detail_Files'].items():
        if verify_details:
            key='08_Detail_'+k;ctx['paths'][key]=d/r['File'];ctx['hashes'][key]=r['SHA256']
    ctx['im']=im;ctx['im_manifest']=m
    ctx['ad_tables']=pd.read_excel(ctx['paths']['Generalization_Workbook_SHA256'],sheet_name=['06_运行AD阈值','08_模型AD阈值'],engine='openpyxl')
    ctx['evidence']=pd.read_excel(d/im.WORKBOOK,sheet_name=['31_SHAP与PI对照','32_综合解释证据','36_解释模型性能','15_SHAP锁定计算预算','07_SHAP单变量统计','14_SHAP近似计算稳定性'],engine='openpyxl')
    return ctx

def model_roles(package,t):
    mp=package['Role_Mapping'];models=package['Models'];out={'Best_Raw_ML':mp['Best_Raw_ML']}
    for g,a in FIXED[t]:
        ids=[mid for mid,b in models.items() if b['Feature_Group']==g and b['Algorithm']==a];require(len(ids)==1,'固定响应模型身份错误 '+t+' '+g);out['Fixed_'+g]=ids[0]
        if 'Fixed_Response_'+g in mp:require(mp['Fixed_Response_'+g]==ids[0],'05固定响应角色不一致')
    return out

def build_reference(ctx,b,train,package,fold,audit,ex=None):
    pre=ctx['pre'];ad=ctx['ad'];mid=b['Model_ID'];t=b['Target'];st=b['Preprocessor_State'];cols=b['Feature_Columns']
    audit.check(mid+' 训练身份和特征顺序',list(map(int,b['Train_Sample_IDs']))==train[ID].astype(int).tolist() and cols==pre.get_feature_columns(t,b['Feature_Group']) and set(OP+INF)<=set(cols))
    tr=pre.transform_split_data(train,st,training=True);raw=tr['X_unscaled'];z=tr['X'];frame=train.copy().reset_index(drop=True)
    for c in INF:frame[c]=raw[c].to_numpy(float)
    check=pre.transform_split_data(frame,st,training=False)
    audit.check(mid+' 已插补参考状态无扰动复现',close(check['X'],z) and close(check['X_unscaled'],raw))
    if fold==0:
        ref=ctx['freeze'].get_training_reference(package,mid)
        audit.check(mid+' 05参考矩阵及身份',list(map(int,ref['Sample_IDs']))==train[ID].astype(int).tolist() and close(ref['Scaled'],z) and close(ref['Unscaled'],raw))
    predict=ctx['im'].make_ensemble_predictor(b);p=predict(z)
    audit.check(mid+' 原始训练预测复现',close(p,ctx['n'].predict_model_bundle(pre,b,train,training=True)))
    oa=ad.fit_operation_ad(train);fa=ad.fit_feature_ad(z,cols,train[ID].to_numpy(),raw)
    # 06 only covers designated models; additional fixed models independently use same definition.
    if fold:
        for table,state,mask in [('06_运行AD阈值',oa,None),('08_模型AD阈值',fa,mid)]:
            q=ctx['ad_tables'][table];q=q[(q.Target==t)&(q.Outer_Fold==fold)]
            if mask is not None:q=q[(q.Model_ID==mid)&(q.Space=='Full')]
            if len(q):
                audit.check(mid+' '+table+'阈值复算',len(q)==1 and int(q.iloc[0].Unique_N)==len(state['Z']) and bool(q.iloc[0].Evaluable)==state['evaluable'] and all(close(q.iloc[0][k],v) for k,v in state['thresholds'].items()))
    identity=ctx['im'].model_identity_fields(b,fold,train,train if ex is None else ex)
    identity.update(Operation_AD_Reference_ID=ad_reference_id(oa,identity['Training_Sample_Hash']),Model_AD_Reference_ID=ad_reference_id(fa,identity['Training_Sample_Hash']))
    return dict(bundle=b,train=train,frame=frame,p0=p,op_ad=oa,feature_ad=fa,predict=predict,fold=fold,pre=pre,ad=ad,identity=identity)


def sample_hash(frame):
    return fingerprint([[int(i),int(day),str(pd.Timestamp(date).date())] for i,day,date in zip(frame[ID],frame[DAY],frame[DATE])])


def ad_reference_id(state,training_hash):
    # Include the actual numerical reference, not merely its name or threshold.
    def array_hash(a):
        a=np.ascontiguousarray(np.asarray(a,dtype='<f8'));return {'shape':list(a.shape),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
    fields={k:array_hash(state[k]) for k in ('Z','reference_ids','counts','constant','min','max','unique','mean','scale','loo') if k in state}
    return fingerprint({'kind':state['kind'],'training':training_hash,'columns':list(state['columns']),'arrays':fields,'evaluable':bool(state['evaluable']),'thresholds':{k:float(v) if np.isfinite(v) else None for k,v in state['thresholds'].items()}})


def grid_identity(variables,grids):
    return fingerprint({'variables':list(variables),'levels':[[float(x) for x in g] for g in grids]})

def meta_for(ref,roles):
    b=ref['bundle'];return dict(Target=b['Target'],Model_ID=b['Model_ID'],Outer_Fold=int(ref['fold']),Feature_Group=b['Feature_Group'],Algorithm=b['Algorithm'],Candidate_ID=b['Candidate_ID'],Roles='|'.join(roles),Reference_Population_Hash=sample_hash(ref['train']),**ref['identity'])

def evaluate_cell(ref,frame,changes):
    """Only original operation columns changed; all preprocessing parameters frozen."""
    pre,ad=ref['pre'],ref['ad'];b=ref['bundle'];n=len(frame);f=frame.copy()
    for c,z in changes.items():require(c in OP,'not raw operation');f[c]=float(z)
    physical=np.asarray(pre.valid_operation(f),bool);ix=np.flatnonzero(physical)
    p=np.full(n,np.nan);od=np.full(n,np.nan);fd=np.full(n,np.nan);orat=np.full(n,np.nan);frat=np.full(n,np.nan);exact=np.zeros(n,bool);ec=np.zeros(n,int);nov=np.zeros(n,bool);fnov=np.zeros(n,bool);rang=np.zeros(n,int);olab=np.full(n,'Physical_invalid',object);flab=olab.copy();rangevars=np.full(n,'',object);nearest_o=np.full(n,-1,np.int64);nearest_f=nearest_o.copy()
    if len(ix):
        q=f.iloc[ix].copy();x=pre.transform_split_data(q,b['Preprocessor_State'],training=False);p[ix]=ref['predict'](x['X'])
        o=ad.evaluate_operation_ad(q,ref['op_ad']);a=ad.evaluate_feature_ad(x['X'],ref['feature_ad'],x['X_unscaled']);od[ix]=o.Distance;fd[ix]=a.Distance;orat[ix]=o.Distance_Ratio;frat[ix]=a.Distance_Ratio;exact[ix]=o.Exact_Match;ec[ix]=o.Exact_Count;nov[ix]=o.Constant_Level_Novelty;fnov[ix]=a.Constant_Level_Novelty;rang[ix]=a.Out_of_Range_Count;olab[ix]=o.Support_P95;flab[ix]=a.Support_P95;rangevars[ix]=a.Out_of_Range_Variables;nearest_o[ix]=o.Nearest_Train_Sample_ID;nearest_f[ix]=a.Nearest_Train_Sample_ID
    # Strict response support: exact or neighbor, input In-AD, no constant novelty.
    # Exact remains recorded even if distance threshold is not evaluable; no silent upgrade.
    support=physical & np.isin(olab,['Exact','Neighbor']) & (flab=='In-AD') & ~nov & ~fnov
    return dict(p=p,physical=physical,support=support,op_distance=od,input_distance=fd,op_ratio=orat,input_ratio=frat,exact=exact,exact_count=ec,op_novel=nov,input_novel=fnov,range_n=rang,range_vars=rangevars,op_label=olab,input_label=flab,nearest_op=nearest_o,nearest_input=nearest_f,Q_L_h=57.6/f.HRT.to_numpy(float))

class DetailWriter:
    """Bounded row-group writer; verify every written value via content digest on readback."""
    def __init__(self,path,fmt='parquet'):
        self.path=Path(path);self.fmt=fmt;self.writer=None;self.n=0;self.cols=None;self.schema=None;self.groups=[]
    @staticmethod
    def digest(a):
        # Arrow conversion normalizes nulls; hash all column values and the ordered schema.
        # Avoid hashing parquet encoding bytes (compression and metadata are not data identity).
        d=a.to_pandas();h=hashlib.sha256(js([(f.name,str(f.type)) for f in a.schema]).encode('utf-8'))
        h.update(pd.util.hash_pandas_object(d,index=False).to_numpy(dtype='<u8').tobytes());return h.hexdigest()
    def write(self,d):
        if not len(d):return
        if self.cols is None:self.cols=list(d.columns)
        require(list(d.columns)==self.cols,'明细列变化')
        if self.fmt=='parquet':
            import pyarrow as pa, pyarrow.parquet as pq
            a=pa.Table.from_pandas(d,preserve_index=False)
            if self.writer is None:
                self.schema=a.schema;self.writer=pq.ParquetWriter(str(self.path),self.schema,compression='snappy')
            a=a.cast(self.schema);self.groups.append((len(a),self.digest(a)))
            self.writer.write_table(a,row_group_size=len(a))
        else:d.to_csv(self.path,index=False,mode='a' if self.n else 'w',header=not self.n,compression='gzip',float_format='%.17g')
        self.n+=len(d)
    def close(self):
        if self.writer is not None:self.writer.close();self.writer=None
    def verify(self):
        self.close();require(self.n>0 and self.path.exists(),'空明细 '+str(self.path));n=0
        if self.fmt=='parquet':
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(self.path)
            try:
                require(pf.schema_arrow.equals(self.schema,check_metadata=False) and pf.num_row_groups==len(self.groups),'Parquet结构读回错误')
                for i,(count,digest) in enumerate(self.groups):
                    a=pf.read_row_group(i);require(a.num_rows==count and self.digest(a)==digest,'Parquet行组内容读回错误 '+str(i));n+=len(a)
                require(pf.metadata.num_rows==n,'Parquet元数据行数错误')
            finally:pf.close()
        else:
            for d in pd.read_csv(self.path,compression='gzip',chunksize=100000):require(list(d.columns)==self.cols,'CSV列读回错误');n+=len(d)
        require(n==self.n,'明细行数错误')
        return dict(File=self.path.name,Rows=n,Bytes=self.path.stat().st_size,SHA256=sha256_file(self.path),Columns=self.cols,Data_Types=[str(f.type) for f in self.schema] if self.schema is not None else [],Row_Groups=len(self.groups),Readback_Verified=True,Readback_Scope='all parquet row groups content digest' if self.fmt=='parquet' else 'CSV columns and row count')


class ResponseShardWriter:
    """Temporary per-target shards; no giant formal unsplit response file."""
    def __init__(self,directory):self.directory=Path(directory);self.shards={};self.current=None
    def write(self,d):
        if not len(d):return
        t=str(d.Target.iloc[0]);require(t in TARGETS and d.Target.eq(t).all(),'响应分片目标身份错误')
        if t!=self.current:
            if self.current is not None:self.shards[self.current].close()
            require(t not in self.shards,'响应目标顺序重复');self.current=t;self.shards[t]=DetailWriter(self.directory/('_temporary_response_'+SHORT[t]+'.parquet'))
        self.shards[t].write(d)
    def close(self):
        for w in self.shards.values():w.close()


def split_boundary(counts):
    a=np.asarray(counts,dtype=np.int64);require(a.ndim==1 and len(a)>=2 and (a>0).all(),'响应拆分至少需要两个完整网格点')
    c=np.cumsum(a);return int(c[:-1][np.argmin(np.abs(2*c[:-1]-c[-1]))])


def parquet_record(path,schema,n,groups,part,kind):
    return dict(File=path.name,Rows=int(n),Bytes=path.stat().st_size,SHA256=sha256_file(path),Columns=schema.names,Data_Types=[str(f.type) for f in schema],Row_Groups=int(groups),Part=part,Logical_Dataset=kind,Readback_Verified=True,Readback_Scope='all parquet row groups exact equality to verified source')


def split_response_shards(writer,directory,tables,audit):
    import pyarrow.parquet as pq
    writer.close();directory=Path(directory);sources=[]
    for w in writer.shards.values():sources.append((w.path,w.verify()))
    support=tables['support'];require(not support.duplicated(['Experiment_ID','Grid_Index']).any(),'响应网格身份重复')
    expected=support.to_dict('records');total=int(support.Reference_N.sum());boundary=split_boundary(support.Reference_N.to_numpy())
    require(total==sum(r['Rows'] for _,r in sources),'响应明细/逐点汇总行数错误')
    # One membership table for each experiment has the original ordered sample IDs.
    memberships={};member_masks={}
    for (eid,scope),q in tables['membership'].groupby(['Experiment_ID','Curve_Scope'],sort=False):
        ids=q.Sample_ID.to_numpy(np.int64);days=q.Calendar_Day.to_numpy(np.int64)
        if eid in memberships:require(np.array_equal(ids,memberships[eid][0]) and np.array_equal(days,memberships[eid][1]),'参考身份在同一实验中变化')
        else:memberships[eid]=(ids,days)
        member_masks[(eid,scope)]=q.Included.to_numpy(bool)
    curve_rows=pd.concat([tables['one_curves'],tables['two_curves']],ignore_index=True);curve_lookup={key:q.to_dict('records') for key,q in curve_rows.groupby(['Experiment_ID','Grid_Index'],sort=False)}
    paths=[directory/DETAIL_NAMES[k] for k in RESPONSE_PARTS];schema=None;writers=[None,None];counts=[0,0];groups=[[],[]];pos=0;ix=0;common={};pointwise={}
    try:
        for path,record in sources:
            pf=pq.ParquetFile(path)
            try:
                require(pf.metadata.num_rows==record['Rows'],'临时响应明细行数错误')
                if schema is None:
                    schema=pf.schema_arrow;writers=[pq.ParquetWriter(str(p),schema,compression='snappy') for p in paths]
                require(pf.schema_arrow.equals(schema,check_metadata=False),'临时响应明细schema不一致')
                for j in range(pf.num_row_groups):
                    a=pf.read_row_group(j).cast(schema);r=expected[ix];ix+=1;eid=r['Experiment_ID'];n=int(r['Reference_N']);require(len(a)==n,'单个网格点参考数错误')
                    cols=['Experiment_ID','Grid_Index','Sample_ID','Calendar_Day','Date','Level_1','Level_2','Base_Predicted','Predicted','Centered_Response','Physical_Valid','Joint_AD_P95','Base_Joint_AD_P95','Exact_Operation','Grid_ID','Reference_Population_Hash']+MODEL_ID_FIELDS
                    q=a.select(cols).to_pandas();ids,days=memberships[eid]
                    require(q.Experiment_ID.eq(eid).all() and q.Grid_Index.eq(r['Grid_Index']).all() and q.Sample_ID.is_unique and np.array_equal(q.Sample_ID.to_numpy(np.int64),ids) and np.array_equal(q.Calendar_Day.to_numpy(np.int64),days),'网格参考样本身份/顺序错误')
                    require(all(q[k].eq(r[k]).all() for k in ['Grid_ID','Reference_Population_Hash']+MODEL_ID_FIELDS) and close(q.Level_1,r['Level_1']) and close(q.Level_2,r['Level_2']),'网格、模型或AD身份错误')
                    ph=q.Physical_Valid.to_numpy(bool);sup=q.Joint_AD_P95.to_numpy(bool);bs=q.Base_Joint_AD_P95.to_numpy(bool);base=q.Base_Predicted.to_numpy(float);pred=q.Predicted.to_numpy(float);delta=q.Centered_Response.to_numpy(float);joint=sup&bs
                    require(np.isfinite(base).all() and np.isfinite(pred[ph]).all() and np.isnan(pred[~ph]).all() and close(delta,pred-base) and int(ph.sum())==r['Physical_N'] and int(sup.sum())==r['Joint_AD_N'] and int(joint.sum())==r['Joint_With_Base_N'] and int(q.Exact_Operation.sum())==r['Exact_N'],'响应中心化/逐点支持读回复算错误')
                    for mask,col in [(ph,'Pointwise_Physical_Mean'),(joint,'Pointwise_Supported_Mean')]:require(close(delta[mask].mean() if mask.any() else np.nan,r[col]),'逐点响应均值错误')
                    # Reconstruct both native/paired PDPs from the actual persisted scenario rows.
                    for cr in curve_lookup[(eid,int(r['Grid_Index']))]:
                        mask=member_masks[(eid,cr['Curve_Scope'])];valid=cr['Status']=='OK'
                        require(int(mask.sum())==cr['Common_N'],'曲线共同参考数读回错误')
                        v=delta[mask];pv=pred[mask]
                        if valid:
                            require(len(v)>0 and close([pv.mean(),v.mean(),*np.quantile(v,[.05,.5,.95]),*np.quantile(pv,[.05,.95])],[cr['PDP'],cr['Centered_PDP'],cr['Centered_P05'],cr['Centered_P50'],cr['Centered_P95'],cr['Prediction_P05'],cr['Prediction_P95']]),'共同参考PDP/分位数读回复算错误')
                        else:require(pd.isna(cr['PDP']) and pd.isna(cr['Centered_PDP']),'不足支持曲线出现虚假值')
                    if eid not in common:
                        require(sample_hash(q.rename(columns={'Sample_ID':ID}))==r['Reference_Population_Hash'],'响应参考总体指纹错误')
                        common[eid]=(ph.copy(),joint.copy(),base.copy())
                    else:
                        oldp,olds,oldb=common[eid];require(close(oldb,base),'同一参考样本原始预测变化');common[eid]=(oldp&ph,olds&joint,oldb)
                    group=(r['Comparison_Group'],r['Variable_1'],r['Variable_2'],int(r['Grid_Index']))
                    if not r['Comparison_Group'].startswith('Native_'):
                        if group not in pointwise:pointwise[group]=joint.copy()
                        else:pointwise[group]&=joint
                    part=0 if pos<boundary else 1;require(not pos<boundary<pos+n,'响应拆分打断完整网格点');writers[part].write_table(a,row_group_size=n);groups[part].append((path,j));counts[part]+=n;pos+=n
            finally:pf.close()
    finally:
        for w in writers:
            if w is not None:w.close()
    audit.check('响应分片行数及完整网格点身份',ix==len(expected) and pos==total and counts==[boundary,total-boundary] and len(common)==len(memberships))
    # Verify common reference membership independently from every saved scenario row.
    summary=pd.concat([tables['one_summary'],tables['two_summary']],ignore_index=True);by=summary.groupby(['Comparison_Group','Variable_1','Variable_2','Curve_Scope'],sort=False,dropna=False)
    for (_,_,_,scope),q in by:
        paired=scope.startswith('Paired_');which=1 if 'Support' in scope else 0
        if paired:
            expected_mask=np.logical_and.reduce([common[e][which] for e in q.Experiment_ID])
            require(all(np.array_equal(member_masks[(e,scope)],expected_mask) for e in q.Experiment_ID),'配对共同参考集读回复算错误')
        else:
            require(all(np.array_equal(member_masks[(e,scope)],common[e][which]) for e in q.Experiment_ID),'原生共同参考集读回复算错误')
    for r in expected:
        key=(r['Comparison_Group'],r['Variable_1'],r['Variable_2'],int(r['Grid_Index']))
        # Native groups contain multiple models but are NOT compared; their per-point count is individual.
        expected_n=int(pointwise[key].sum()) if not r['Comparison_Group'].startswith('Native_') else int(r['Joint_With_Base_N'])
        require(expected_n==r['Comparison_Pointwise_Joint_N'],'配对逐点支持复算错误')
    audit.check('响应明细中心化、模型身份、全部共同参考、PDP及逐点支持复算',True)
    records={}
    for i,path in enumerate(paths):
        pf=pq.ParquetFile(path);src=None;previous=None
        try:
            require(pf.metadata.num_rows==counts[i] and pf.num_row_groups==len(groups[i]) and pf.schema_arrow.equals(schema,check_metadata=False),'响应分片读回结构错误')
            for j,(p,rg) in enumerate(groups[i]):
                if p!=previous:
                    if src is not None:src.close()
                    src=pq.ParquetFile(p);previous=p
                require(src.read_row_group(rg).cast(schema).equals(pf.read_row_group(j),check_metadata=False),'响应分片逐行组内容错误')
        finally:
            pf.close()
            if src is not None:src.close()
        records[RESPONSE_PARTS[i]]=parquet_record(path,schema,counts[i],len(groups[i]),i+1,'response')
    audit.check('响应两分片逐行组精确读回',True)
    return records


def logical_detail_datasets(details):
    return {'response':{'Parts':list(RESPONSE_PARTS),'Rows':sum(int(details[k]['Rows']) for k in RESPONSE_PARTS),'Split_Rule':'nearest half-total complete grid point; earlier tie'},'boot':{'Parts':['boot'],'Rows':int(details['boot']['Rows'])}}


def verify_detail_manifest(directory,m,verify_files=True):
    d=Path(directory);details=m['Detail_Files'];require(set(details)==set(DETAIL_NAMES),'09明细分片清单错误');require(m['Logical_Datasets']==logical_detail_datasets(details),'09逻辑数据集错误')
    for k,r in details.items():
        require(r['File']==DETAIL_NAMES[k] and r['Readback_Verified'] and int(r['Rows'])>0 and int(r['Bytes'])>0,'09明细身份错误 '+k)
        require(r['Logical_Dataset']==('boot' if k=='boot' else 'response') and int(r['Part'])==(1 if k=='boot' else RESPONSE_PARTS.index(k)+1),'09明细顺序错误 '+k)
        p=d/r['File'];require(p.is_file() and p.stat().st_size==r['Bytes'],'09明细缺失或字节数错误 '+k)
        if verify_files:
            import pyarrow.parquet as pq
            require(sha256_file(p)==r['SHA256'],'09明细指纹错误 '+k);pf=pq.ParquetFile(p)
            try:require(pf.metadata.num_rows==r['Rows'] and pf.num_row_groups==r['Row_Groups'] and pf.schema_arrow.names==r['Columns'] and [str(f.type) for f in pf.schema_arrow]==r['Data_Types'],'09明细结构错误 '+k)
            finally:pf.close()
    a,b=(details[k] for k in RESPONSE_PARTS);require(a['Columns']==b['Columns'] and a['Data_Types']==b['Data_Types'],'09响应分片schema不一致')
    return details


def iter_detail_batches(output_dir=OUTPUT_DIR,kind='response',batch_size=65536,columns=None):
    """Public reader; both response partitions are verified before yielding any batches."""
    import pyarrow.parquet as pq
    require(kind in ('response','boot') and int(batch_size)>0,'非法明细种类或批大小')
    m=load_conditional_response_results(output_dir,load_tables=False,verify_details=True)
    for k in m['Logical_Datasets'][kind]['Parts']:
        pf=pq.ParquetFile(Path(output_dir)/m['Detail_Files'][k]['File'])
        try:yield from pf.iter_batches(batch_size=int(batch_size),columns=columns)
        finally:pf.close()


def verify_boot_detail(path,tables,audit):
    import pyarrow.parquet as pq
    keys=['Experiment_ID','Curve_Scope','Block_Length'];s=pd.concat([tables['one_boot_summary'],tables['two_boot_summary']],ignore_index=True);p=pd.concat([tables['one_boot_points'],tables['two_boot_points']],ignore_index=True)
    require(not s.duplicated(keys).any() and not p.duplicated(keys+['Grid_Index']).any(),'Bootstrap汇总身份重复');lookup={tuple(r[k] for k in keys):r for r in s.to_dict('records')};points=p.groupby(keys,sort=False);seen=set();pf=pq.ParquetFile(path)
    # Replay calendar multiplicities from saved block starts, retaining missing dates.
    weight_cache={}
    for (span,L),draw in tables['draws'].groupby(['Reference_Calendar_End','Block_Length'],sort=False):
        span,L=int(span),int(L);draw=draw.sort_values('Repeat');w=np.zeros((len(draw),span),np.int32)
        require(np.array_equal(draw.Repeat,np.arange(1,len(draw)+1)),'Bootstrap日历重复序号错误')
        for i,row in enumerate(draw.itertuples(index=False)):
            starts=np.asarray(json.loads(row.Start_Days_JSON),int);require((starts>=1).all() and (starts<=span-L+1).all(),'Bootstrap日历块起点错误');ix=(starts[:,None]-1+np.arange(L)[None,:]).reshape(-1)[:span];require(len(ix)==span,'Bootstrap日历抽样长度错误');np.add.at(w[i],ix,1)
        weight_cache[(span,L)]=w
    membership=tables['membership'].groupby(['Experiment_ID','Curve_Scope'],sort=False)
    try:
        for i in range(pf.num_row_groups):
            d=pf.read_row_group(i).to_pandas();key=tuple(d[k].iloc[0] for k in keys);require(key in lookup and key not in seen and all(d[k].eq(v).all() for k,v in zip(keys,key)),'Bootstrap明细身份错误');seen.add(key)
            r=lookup[key];q=points.get_group(key).sort_values('Grid_Index');k=len(q);b=int(r['Repeats']);require(len(d)==b*k and np.array_equal(d.Repeat,np.repeat(np.arange(1,b+1),k)) and np.array_equal(d.Grid_Index,np.tile(np.arange(k),b)),'Bootstrap重复/网格顺序错误')
            n=d.Resampled_N.to_numpy().reshape(b,k);a=d.Centered_Mean.to_numpy(float).reshape(b,k);valid=n[:,0]>0;require((n==n[:,[0]]).all() and np.isfinite(a[valid]).all() and np.isnan(a[~valid]).all() and int(valid.sum())==r['Valid_Repeats'] and int((~valid).sum())==r['Empty_Resamples'] and int(n.min())==r['Min_Resampled_N'] and int(n.max())==r['Max_Resampled_N'],'Bootstrap空抽样或有限性错误')
            mem=membership.get_group(key[:2]);days=mem.loc[mem.Included,'Calendar_Day'].to_numpy(int);w=weight_cache[(int(r['Reference_Calendar_End']),int(r['Block_Length']))];require(np.array_equal(w[:,days-1].sum(1),n[:,0]),'Bootstrap日历抽样参考身份/重复样本数错误')
            for col,lower,upper in [('Amplitude','Amplitude_Lower','Amplitude_Upper'),('Similarity','Similarity_Lower','Similarity_Upper'),('Nonadditivity','Nonadditivity_Lower','Nonadditivity_Upper')]:
                v=d[col].to_numpy(float).reshape(b,k);require(close(v,np.broadcast_to(v[:,[0]],v.shape)) and close(distribution(v[:,0]),[r[lower],r[upper]]),'Bootstrap '+col+' 分位数错误')
                if col=='Amplitude':
                    vg=np.isfinite(v[:,0]);require(int(vg.sum())==r['Amplitude_Valid_Repeats'] and close(v[vg,0],np.ptp(a[vg],axis=1)),'Bootstrap幅度复算错误')
            for j,z in enumerate(q.to_dict('records')):require(close(distribution(a[:,j]),[z['Lower'],z['Upper']]) and int(valid.sum())==z['Valid_Repeats'],'Bootstrap逐点分位数错误')
    finally:pf.close()
    audit.check('全部Bootstrap重复及分位数读回复算',seen==set(lookup))

def draw_weights(ab,span,rows,cache,repeats=REPEATS):
    if span in cache:return cache[span]
    out={}
    for L in BLOCKS:
        if span<L:continue
        ix,records=ab.generate_calendar_block_indices([span],L,repeats,SEED,1);w=np.zeros((repeats,span),np.int32);np.add.at(w,(np.arange(repeats)[:,None],ix),1);require((w.sum(1)==span).all(),'日历抽样长度错误');out[L]=w
        add(rows,'draws',records,Reference_Calendar_End=span)
    cache[span]=out;return out

def bootstrap_curve(matrix,mask,days,weights):
    """Same calendar draw for all levels/models; empty draws remain NaN, no redraw."""
    a=np.asarray(matrix,float);mask=np.asarray(mask,bool);w=weights[:,np.asarray(days,int)-1][:,mask];n=w.sum(1);q=w@a[mask];out=np.full(q.shape,np.nan);np.divide(q,n[:,None],out=out,where=n[:,None]>0);return out,n

def distribution(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return (float(np.quantile(x,.025)),float(np.quantile(x,.975))) if len(x) else (np.nan,np.nan)

def boot_report(rows,writer,meta,matrix,mask,days,weights,coords,shape,curve,baseline):
    for L,w in weights.items():
        meta={**meta,'Reference_Calendar_End':int(w.shape[1])}
        boot,n=bootstrap_curve(matrix,mask,days,w);valid=n>0;amps=np.full(len(n),np.nan);amps[valid]=np.ptp(boot[valid],axis=1) if all(k>=2 for k in shape) else np.nan;sim=np.full(len(n),np.nan)
        if all(k>=2 for k in shape) and len(curve)>=3 and np.ptp(curve)>ZERO and valid.any():
            x=rankdata(curve);x=x-x.mean();rr=rankdata(boot[valid],axis=1);rr=rr-rr.mean(1,keepdims=True);den=np.linalg.norm(rr,axis=1)*np.linalg.norm(x);ss=np.full(len(rr),np.nan);np.divide(rr@x,den,out=ss,where=den>ZERO);sim[valid]=ss
        # Recompute reference prediction SD from each resampled background, not the original SD.
        bw=w[:,np.asarray(days,int)-1][:,mask];b=np.asarray(baseline,float)[mask];bm=np.zeros(len(n));bs=np.zeros(len(n));np.divide(bw@b,n,out=bm,where=valid);np.divide(bw@(b*b),n,out=bs,where=valid);bsd=np.sqrt(np.maximum(0,bs-bm*bm))
        na=np.array([nonadditivity(v.reshape(shape),sd) if ok and len(shape)==2 and 'Support' in meta['Curve_Scope'] else np.nan for v,ok,sd in zip(boot,valid,bsd)])
        lo,hi=distribution(amps);sl,sh=distribution(sim);nl,nh=distribution(na)
        add(rows,'boot_summary',[{**meta,'Block_Length':L,'Repeats':len(n),'Valid_Repeats':int(valid.sum()),'Empty_Resamples':int((~valid).sum()),'Amplitude_Valid_Repeats':int(np.isfinite(amps).sum()),'Amplitude_Lower':lo,'Amplitude_Upper':hi,'Similarity_Median':float(np.nanmedian(sim)) if np.isfinite(sim).any() else np.nan,'Similarity_Lower':sl,'Similarity_Upper':sh,'Nonadditivity_Lower':nl,'Nonadditivity_Upper':nh,'Min_Resampled_N':int(n.min()),'Max_Resampled_N':int(n.max())}])
        for j,(a,b) in enumerate(coords):
            low,high=distribution(boot[:,j]);add(rows,'boot_points',[{**meta,'Block_Length':L,'Grid_Index':j,'Level_1':a,'Level_2':b,'Lower':low,'Upper':high,'Valid_Repeats':int(valid.sum())}])
        k=len(coords);writer.write(pd.DataFrame({**meta,'Block_Length':int(L),'Repeat':np.repeat(np.arange(1,len(n)+1,dtype=np.int64),k),'Grid_Index':np.tile(np.arange(k,dtype=np.int64),len(n)),'Level_1':np.tile(np.array(coords,float)[:,0],len(n)),'Level_2':np.tile(np.array(coords,float)[:,1],len(n)),'Resampled_N':np.repeat(n.astype(np.int64),k),'Centered_Mean':boot.reshape(-1),'Amplitude':np.repeat(amps,k),'Similarity':np.repeat(sim,k),'Nonadditivity':np.repeat(na,k)}))

def analyze_grid(ref,frame,variables,coords,meta,rows,writer,audit):
    """Matrix rows=actual reference identities, columns=synthetic grid points."""
    frame=frame.reset_index(drop=True);base=evaluate_cell(ref,frame,{})
    require(base['physical'].all() and np.isfinite(base['p']).all(),'原始参考状态非法')
    matrices={k:[] for k in ['p','physical','support','exact','op_label','input_label']};train=ref['train'];n=len(frame)
    a,b=variables[0],variables[1] if len(variables)==2 else ''
    for j,(z1,z2) in enumerate(coords):
        changes={a:z1};
        if b:changes[b]=z2
        cell=evaluate_cell(ref,frame,changes);same=np.ones(n,bool)
        for v,z in changes.items():same &= np.isclose(frame[v].to_numpy(float),z,atol=5e-9,rtol=0)
        # exact unchanged check only for genuinely equal original inputs, not rounded approximations
        identical=np.ones(n,bool)
        for v,z in changes.items():identical &= frame[v].to_numpy(float)==z
        audit.check(meta['Experiment_ID']+' grid '+str(j)+' unchanged/finite',close(cell['p'][identical],base['p'][identical]) and np.isfinite(cell['p'][cell['physical']]).all())
        for k in matrices:matrices[k].append(cell[k])
        match=np.ones(len(train),bool)
        for v,z in changes.items():match &= np.round(train[v].to_numpy(float),8)==z
        delta=cell['p']-base['p'];h=cell['Q_L_h'];
        writer.write(pd.DataFrame({**meta,'Grid_Index':int(j),'Level_1':float(z1),'Level_2':float(z2),'Sample_ID':frame[ID].to_numpy(np.int64),'Calendar_Day':frame[DAY].to_numpy(np.int64),'Date':pd.to_datetime(frame[DATE]).dt.strftime('%Y-%m-%d').to_numpy(),'Observed':frame[ref['bundle']['Target']].to_numpy(float),'Base_Predicted':base['p'],'Predicted':cell['p'],'Centered_Response':delta,'Physical_Valid':cell['physical'],'Joint_AD_P95':cell['support'],'Base_Joint_AD_P95':base['support'],'Operation_AD_Label':cell['op_label'],'Input_AD_Label':cell['input_label'],'Operation_Distance':cell['op_distance'],'Input_Distance':cell['input_distance'],'Operation_Ratio':cell['op_ratio'],'Input_Ratio':cell['input_ratio'],'Exact_Operation':cell['exact'],'Exact_Operation_Count':cell['exact_count'].astype(np.int64),'Operation_Constant_Novelty':cell['op_novel'],'Input_Constant_Novelty':cell['input_novel'],'Input_Range_Exceed_N':cell['range_n'].astype(np.int64),'Input_Range_Variables':cell['range_vars'],'Nearest_Operation_ID':cell['nearest_op'],'Nearest_Input_ID':cell['nearest_input'],'Negative_Prediction':cell['p']<0,'Q_L_h':h,'Q_L_d':24*h,'Originally_Missing_Influent_N':frame['_Missing_Influent_N'].to_numpy(np.int64),'Original_Level_1':frame[a].to_numpy(float),'Original_Level_2':frame[b].to_numpy(float) if b else np.full(n,np.nan)}))
        valid=cell['physical'];support=cell['support']&base['support'];s=delta[support];v=delta[valid]
        add(rows,'support',[{**meta,'Grid_Index':j,'Level_1':z1,'Level_2':z2,'Reference_N':n,'Historical_Level_Count':int(match.sum()),'Physical_N':int(valid.sum()),'Physical_Fraction':valid.mean(),'Exact_N':int(cell['exact'].sum()),'Operation_Supported_N':int(np.isin(cell['op_label'],['Exact','Neighbor']).sum()),'Input_Supported_N':int((cell['input_label']=='In-AD').sum()),'Joint_AD_N':int(cell['support'].sum()),'Joint_With_Base_N':int(support.sum()),'Joint_With_Base_Fraction':support.mean(),'Negative_N':int((cell['p']<0).sum()),'Pointwise_Physical_PDP':float(cell['p'][valid].mean()) if valid.any() else np.nan,'Pointwise_Supported_PDP':float(cell['p'][support].mean()) if support.any() else np.nan,'Pointwise_Physical_Mean':float(v.mean()) if len(v) else np.nan,'Pointwise_Supported_Mean':float(s.mean()) if len(s) else np.nan,'Pointwise_Supported_Note':'Different identities by grid; descriptive only'}])
    mat={k:np.column_stack(v) for k,v in matrices.items()};mat.update(base=base['p'],base_support=base['support'],frame=frame);mat['delta']=mat['p']-mat['base'][:,None]
    mat['physical_common']=mat['physical'].all(1);mat['support_common']=mat['support'].all(1)&mat['base_support'];return mat

def curve_report(ref,mat,mask,coords,shape,meta,scope,rows,bootwriter,weights,im,audit,bootstrap=True,ice=True):
    m={**meta,'Curve_Scope':scope};mask=np.asarray(mask,bool);n=int(mask.sum());support_scope='Support' in scope;minn=MIN_SUPPORT if support_scope else 1
    valid=n>=minn;status='OK' if valid else 'Insufficient_common_support' if support_scope else 'No_common_physical_reference'
    variable_grid=all(k>=2 for k in shape)
    m['Reference_Set_SHA256']=fingerprint(mat['frame'].loc[mask,ID].astype(int).tolist())
    m['Common_Reference_Hash']=sample_hash(mat['frame'].loc[mask])
    a=mat['delta'][mask];p=mat['p'][mask];sd=float(np.std(mat['base'][mask])) if n else np.nan;curve=a.mean(0) if valid else np.full(len(coords),np.nan)
    if valid:
        audit.check(meta['Experiment_ID']+' '+scope+' fixed references',np.isfinite(a).all() and close(curve,p.mean(0)-mat['base'][mask].mean()))
    if len(shape)==1:
        metrics=curve_metrics(np.array(coords)[:,0],curve,sd)
    else:
        metrics=dict(Grid_N=len(coords),Amplitude=float(np.ptp(curve)) if valid and variable_grid else np.nan,Normalized_Amplitude=float(np.ptp(curve))/sd if valid and variable_grid and sd>ZERO else np.nan,Baseline_SD=sd,High_Low_Delta=np.nan,Rho=np.nan,Direction='Two_dimensional' if variable_grid else 'Degenerate_grid')
    # Nonadditivity only for a fully supported complete rectangle, never a low-support surface.
    index=nonadditivity(curve.reshape(shape),sd) if valid and variable_grid and len(shape)==2 and support_scope else np.nan
    if len(shape)==2 and not support_scope: index=np.nan
    summary={**m,**metrics,'Common_N':n,'Reference_N':len(mask),'Common_Fraction':n/len(mask),'Status':status,'Nonadditivity':index,'Numerical_Curve_Valid':bool(valid),'Grid_Variation_Valid':bool(variable_grid),'Response_Evaluable':bool(valid and variable_grid and support_scope),'Negative_Base_N':int((mat['base'][mask]<0).sum()),'Negative_Scenario_N':int((p<0).sum()),'Nonadditivity_Status':('Evaluable' if np.isfinite(index) else 'Not-evaluable') if len(shape)==2 else 'Not-applicable'}
    add(rows,'summary',[summary]);
    add(rows,'membership',pd.DataFrame({'Sample_ID':mat['frame'][ID].to_numpy(np.int64),'Calendar_Day':mat['frame'][DAY].to_numpy(np.int64),'Included':mask}),**m)
    for j,(z1,z2) in enumerate(coords):
        v=a[:,j] if valid else np.array([]);pv=p[:,j] if valid else np.array([])
        add(rows,'curves',[{**m,'Grid_Index':j,'Level_1':z1,'Level_2':z2,'Common_N':n,'Status':status,'PDP':float(pv.mean()) if valid else np.nan,'Centered_PDP':curve[j],'Numerical_Curve_Valid':bool(valid),'Grid_Variation_Valid':bool(variable_grid),'Response_Evaluable':bool(valid and variable_grid and support_scope),'Centered_P05':float(np.quantile(v,.05)) if valid else np.nan,'Centered_P50':float(np.median(v)) if valid else np.nan,'Centered_P95':float(np.quantile(v,.95)) if valid else np.nan,'Prediction_P05':float(np.quantile(pv,.05)) if valid else np.nan,'Prediction_P95':float(np.quantile(pv,.95)) if valid else np.nan}])
    if not valid:return summary,curve
    if len(shape)==1:
        levels=np.array(coords)[:,0];amps=np.ptp(a,axis=1);rhos=np.array([rho(levels,v) for v in a]);near=amps<=max(ZERO,.02*sd);directions=np.where(near,'Near_zero',np.where(rhos>=.70,'Increasing',np.where(rhos<=-.70,'Decreasing','Nonmonotone_or_platform')))
        if len(levels)==1:directions[:]='Single_level'
        elif len(levels)==2:directions=np.where(near,'Near_zero',np.where(a[:,-1]>a[:,0],'Two_levels_increase','Two_levels_decrease'))
        for name in np.unique(directions):add(rows,'ice_summary',[{**m,'Direction':name,'N':int((directions==name).sum()),'Fraction':float((directions==name).mean()),'Amplitude_Median':float(np.median(amps)) if variable_grid else np.nan,'Amplitude_P95':float(np.quantile(amps,.95)) if variable_grid else np.nan}])
        if ice:
            f=mat['frame'].loc[mask].reset_index(drop=True);ix,layers=im.stratified_sample_indices(f,ref['bundle']['Target'],ICE_N,SEED)
            k=len(coords);add(rows,'ice',pd.DataFrame({'Sample_ID':np.repeat(f.iloc[ix][ID].to_numpy(np.int64),k),'Calendar_Day':np.repeat(f.iloc[ix][DAY].to_numpy(np.int64),k),'Stratum':np.repeat(layers[ix],k),'Level_1':np.tile(levels,len(ix)),'Centered_ICE':a[ix].reshape(-1),'Base_Predicted':np.repeat(mat['base'][mask][ix],k),'Predicted':p[ix].reshape(-1)}),**m)
    else:
        surface=curve.reshape(shape);g1=np.unique(np.array(coords)[:,0]);g2=np.unique(np.array(coords)[:,1]);
        for j,z in enumerate(g2):add(rows,'slices',[{**m,'Varying_Variable':meta['Variable_1'],'Fixed_Level':z,**curve_metrics(g1,surface[:,j],sd)}])
        for j,z in enumerate(g1):add(rows,'slices',[{**m,'Varying_Variable':meta['Variable_2'],'Fixed_Level':z,**curve_metrics(g2,surface[j,:],sd)}])
    if bootstrap:boot_report(rows,bootwriter,m,mat['delta'],mask,mat['frame'][DAY],weights,coords,shape,curve,mat['base'])
    return summary,curve

def compare_curves(rows,group,scope,variables,coords,results):
    directional={'Increasing','Decreasing','Two_levels_increase','Two_levels_decrease'}
    for (ma,sa,ca),(mb,sb,cb) in combinations(results,2):
        ok=bool(sa['Numerical_Curve_Valid'] and sb['Numerical_Curve_Valid'] and sa['Grid_Variation_Valid'] and sb['Grid_Variation_Valid'] and sa['Reference_Set_SHA256']==sb['Reference_Set_SHA256'] and sa['Common_Reference_Hash']==sb['Common_Reference_Hash'] and ma['Grid_ID']==mb['Grid_ID'])
        supported=ok and 'Support' in scope
        # Matching labels 'Two_dimensional', 'Near_zero' or 'mixed' do not establish direction agreement.
        direction_ok=ok and len(variables)==1 and sa['Direction'] in directional and sb['Direction'] in directional
        add(rows,'comparisons',[dict(Comparison_Group=group,Curve_Scope=scope,Target=ma['Target'],Dimension=len(variables),Variable_1=variables[0],Variable_2=variables[1] if len(variables)==2 else '',Model_A=ma['Model_ID'],Model_B=mb['Model_ID'],Fold_A=ma['Outer_Fold'],Fold_B=mb['Outer_Fold'],Roles_A=ma['Roles'],Roles_B=mb['Roles'],Grid_ID=ma['Grid_ID'],Reference_Set_SHA256_A=sa['Reference_Set_SHA256'],Reference_Set_SHA256_B=sb['Reference_Set_SHA256'],Common_N=sa['Common_N'] if ok else min(sa['Common_N'],sb['Common_N']),Comparable=ok,Supported_Comparable=supported,Direction_A=sa['Direction'],Direction_B=sb['Direction'],Direction_Comparable=direction_ok,Direction_Agreement=bool(sa['Direction']==sb['Direction']) if direction_ok else np.nan,Response_Class_Agreement=bool(sa['Direction']==sb['Direction']) if ok and len(variables)==1 else np.nan,Amplitude_A=sa['Amplitude'],Amplitude_B=sb['Amplitude'],Amplitude_Difference=sb['Amplitude']-sa['Amplitude'] if ok else np.nan,Curve_Spearman=rho(ca,cb) if ok else np.nan,Curve_RMSE=float(np.sqrt(np.mean((ca-cb)**2))) if ok else np.nan,Nonadditivity_A=sa['Nonadditivity'],Nonadditivity_B=sb['Nonadditivity'],Reason=('Common supported reference and grid' if supported else 'Physical diagnostic only; same reference and grid') if ok else 'Insufficient common support or variation')])

def run_grid_group(group,entries,variables,grids,rows,writers,weights,im,audit,compare=False,bootstrap=True,ice=True):
    if any(len(g)==0 for g in grids):
        add(rows,'warnings',[dict(Scope=group,Reason='Empty_common_grid',Detail='|'.join(variables))]);return {}
    shape=tuple(len(g) for g in grids);coords=[(float(z),float('nan')) for z in grids[0]] if len(grids)==1 else [(float(a),float(b)) for a,b in product(*grids)]
    mats=[];metas=[];summaries={}
    for ref,frame,roles in entries:
        m={**meta_for(ref,roles),'Comparison_Group':group,'Dimension':len(variables),'Variable_1':variables[0],'Variable_2':variables[1] if len(variables)==2 else '', 'Experiment_ID':group+'__'+ref['bundle']['Model_ID']+'__'+'__'.join(variables),'Grid_ID':grid_identity(variables,grids),'Reference_Population_Hash':sample_hash(frame)}
        add(rows,'grids',[{**m,'Variable':v,'Level':float(z),'Training_N':len(ref['train']),'Historical_Count':int((np.round(ref['train'][v],8)==z).sum()),'Training_Min':float(ref['train'][v].min()),'Training_Max':float(ref['train'][v].max())} for v,g in zip(variables,grids) for z in g])
        mats.append(analyze_grid(ref,frame,variables,coords,m,rows,writers['response'],audit));metas.append(m)
    # True same-reference intersection at each grid point across compared models.
    pointwise_joint=np.logical_and.reduce([x['support'] & x['base_support'][:,None] for x in mats]).sum(0) if compare else None
    for j,m in enumerate(metas):
        q=pointwise_joint if compare else (mats[j]['support'] & mats[j]['base_support'][:,None]).sum(0)
        add(rows,'paired_pointwise',[{**m,'Grid_Index':i,'Comparison_Pointwise_Joint_N':int(n)} for i,n in enumerate(q)])
    if compare:
        ids=mats[0]['frame'][ID].astype(int).tolist();audit.check(group+' '+variables[0]+' reference IDs',all(x['frame'][ID].astype(int).tolist()==ids for x in mats))
        for v in OP+INF+[entries[0][0]['bundle']['Target']+s for s in ['_lag1','_lag2','_roll3']]:audit.check(group+' common input '+v,all(close(x['frame'][v],mats[0]['frame'][v]) for x in mats))
        phys=np.logical_and.reduce([x['physical_common'] for x in mats]);sup=np.logical_and.reduce([x['support_common'] for x in mats]);scopes=[('Paired_Physical',phys),('Paired_Support_P95',sup)]
        for scope,mask in scopes:
            res=[]
            for (ref,_,_),mat,m in zip(entries,mats,metas):
                s,c=curve_report(ref,mat,mask,coords,shape,m,scope,rows,writers['boot'],weights,im,audit,bootstrap,ice);res.append((m,s,c));summaries[(m['Model_ID'],scope)]=s
            compare_curves(rows,group,scope,variables,coords,res)
    else:
        for (ref,_,_),mat,m in zip(entries,mats,metas):
            for scope,mask in [('Physical',mat['physical_common']),('Support_P95',mat['support_common'])]:
                s,c=curve_report(ref,mat,mask,coords,shape,m,scope,rows,writers['boot'],weights,im,audit,bootstrap,ice);summaries[(m['Model_ID'],scope)]=s
    return summaries

def ale_analysis(ref,frame,variable,rows,audit):
    """Supplementary local differences on ordered observed/quantile edges.
    No continuous ALE for sparse discrete settings; do not interpolate unsupported intervals.
    """
    m=meta_for(ref,['Best_Raw_ML']);a=frame[variable].to_numpy(float);u=np.unique(np.round(a,8));
    if len(u)<5:
        add(rows,'ale',[{**m,'Variable':variable,'Status':'Sparse_discrete_not_evaluable'}]);return
    edges=np.unique(a) if len(u)<=21 else np.unique(np.quantile(a,np.linspace(0,1,11)))
    def bins(e):return np.searchsorted(e[1:-1],a,side='right')
    while len(edges)>2:
        c=np.bincount(bins(edges),minlength=len(edges)-1);bad=np.flatnonzero(c<20)
        if not len(bad):break
        j=int(bad[0]);edges=np.delete(edges,j+1 if j<len(edges)-2 else j)
    if len(edges)<3:
        add(rows,'ale',[{**m,'Variable':variable,'Status':'Insufficient_local_bins'}]);return
    records=[];loc=[];cnt=[];bi=bins(edges)
    for j in range(len(edges)-1):
        q=frame.iloc[np.flatnonzero(bi==j)].reset_index(drop=True);lo=evaluate_cell(ref,q,{variable:edges[j]});hi=evaluate_cell(ref,q,{variable:edges[j+1]});mask=lo['physical']&hi['physical']&lo['support']&hi['support'];n=int(mask.sum());v=hi['p'][mask]-lo['p'][mask];loc.append(float(v.mean()) if n>=20 else np.nan);cnt.append(n);records.append({**m,'Variable':variable,'Bin':j+1,'Lower_Level':float(edges[j]),'Upper_Level':float(edges[j+1]),'Raw_N':len(q),'Supported_N':n,'Local_Difference':loc[-1]})
    ok=np.isfinite(loc).all();acc=np.cumsum(loc) if ok else np.full(len(loc),np.nan)
    if ok:acc-=np.average(acc,weights=cnt)
    for r,v in zip(records,acc):r.update(ALE=float(v),Status='OK' if ok else 'Insufficient_supported_local_bins')
    add(rows,'ale',records)

def active_pair(one,mid,variables,scope):
    for v in variables:
        r=one.get((mid,v,scope));
        if r is None or r['Status']!='OK' or r['Direction'] in ['Near_zero','Single_level','Not-evaluable']:return False
    return True

def prepare_frame(ref):
    f=ref['frame'].copy();f['_Missing_Influent_N']=ref['train'][INF].isna().sum(1).to_numpy(np.int64);return f

def process_target(ctx,t,rows,writers,cache,audit,repeats=REPEATS):
    im=ctx['im'];refs={};role_maps={};native={};ab=ctx['ab']
    for fold in range(6):
        pkg,train,ex,_,repro=im.load_interpretation_models(ctx,t,fold,audit);rows['reproduction'].extend(repro['reproduction']);roles=model_roles(pkg,t);role_maps[fold]=roles
        selected=pkg['Role_Mapping']['Selected_Predictor'];bsel=pkg['Models'][selected]
        add(rows,'selected',[dict(Target=t,Outer_Fold=fold,Selected_Model_ID=selected,Algorithm=bsel['Algorithm'],Feature_Group=bsel['Feature_Group'],Operation_Input_Present=set(OP)<=set(bsel['Feature_Columns']),Response_Use='No_operational_input' if not set(OP)<=set(bsel['Feature_Columns']) else 'See response roles if analyzed')])
        for mid in sorted(set(roles.values())):
            b=pkg['Models'][mid];r=build_reference(ctx,b,train,pkg,fold,audit,ex=ex);refs[mid]=r;aliases=[k for k,v in roles.items() if v==mid];meta=meta_for(r,aliases)
            reference=prepare_frame(r);base_state=reference[[ID,DATE,DAY,t]+OP+INF+[t+x for x in ['_lag1','_lag2','_roll3']]].copy().rename(columns={ID:'Sample_ID',t:'Observed'});base_state['Base_Predicted']=r['p0'];base_state['Originally_Missing_Influent_N']=reference['_Missing_Influent_N'];add(rows,'reference_state',base_state,**meta)
            if fold:
                q=ctx['preds']['16_外层预测明细'];q=q[q.Model_ID==mid].sort_values(DAY);audit.check(mid+' 样本外证据覆盖',len(q)==len(ex) and q.Sample_ID.astype(int).tolist()==ex[ID].astype(int).tolist());add(rows,'outer_evidence',[{**meta,**ctx['n'].calc_metrics(q.Observed,q.Predicted),'Lag1_RMSE':float(np.sqrt(np.mean((q.Observed-q.Lag1_Predicted)**2))) if 'Lag1_Predicted' in q else float(np.sqrt(np.mean((ex[t]-ex[t+'_lag1'])**2))),'Roll3_RMSE':float(np.sqrt(np.mean((q.Observed-q.Roll3_Predicted)**2))) if 'Roll3_Predicted' in q else float(np.sqrt(np.mean((ex[t]-ex[t+'_roll3'])**2)))}])
            add(rows,'models',[{**meta,'Training_N':len(train),'Train_End':ctx['days'] if not fold else int(ctx['outer_windows'][fold-1]['Train_End']),'Selected_Predictor_ID':selected,'Is_Selected_Predictor':mid==selected,'Purpose':'Exploratory_raw_input_response' if t in TARGETS[2:] else 'Conditional_model_response','Feature_Columns_JSON':js(b['Feature_Columns']),'Seeds_JSON':js(b['Seeds']),'Params_JSON':js(b['Params'])}])
            for typ,state in [('Operation',r['op_ad']),('Input',r['feature_ad'])]:add(rows,'ad_thresholds',[{**meta,'AD_Type':typ,'Unique_N':len(state['Z']),'Evaluable':bool(state['evaluable']),'Columns_JSON':js(state['columns']),**state['thresholds']}])
            if b['Algorithm']=='ElasticNet':
                beta=np.asarray(b['Estimators'][0].coef_,float);deps=im.DEPS
                for v in OP:
                    affected=[c for c in b['Feature_Columns'] if c==v or v in deps.get(c,[])];vv=[float(beta[b['Feature_Columns'].index(c)]) for c in affected];add(rows,'coefficients',[{**meta,'Variable':v,'Affected_Columns_JSON':js(affected),'Coefficients_JSON':js(vv),'All_Affected_Exactly_Zero':all(x==0 for x in vv),'Direct_Coefficient':float(beta[b['Feature_Columns'].index(v)])}])
            # Native one-dimensional: each model's actual full training reference.
            span=ctx['days'] if not fold else int(ctx['outer_windows'][fold-1]['Train_End']);w=draw_weights(ab,span,rows,cache,repeats);f=prepare_frame(r)
            for v in OP:
                g=build_grid(train[v]);result=run_grid_group('Native_'+SHORT[t]+'_'+str(fold),[(r,f,aliases)],[v],[g],rows,writers,w,im,audit,bootstrap=not fold,ice=not fold)
                for (model,scope),val in result.items():native[(model,v,scope)]=val
            if not fold and mid==roles['Best_Raw_ML']:
                for v in OP:ale_analysis(r,f,v,rows,audit)
            LOG.info('%s fold=%d model=%s 一维完成',t,fold,mid)
        # F0/F2 within-window matched comparison, identical imputed raw values.
        if t in TARGETS[:2]:
            r0,r2=[refs[roles['Fixed_'+g]] for g in ['F0','F2']];entries=[(r0,prepare_frame(r0),['Fixed_F0']),(r2,prepare_frame(r2),['Fixed_F2'])]
            for v in OP:
                run_grid_group('Fixed_pair_'+SHORT[t]+'_'+str(fold),entries,[v],[common_grid([r0,r2],v)],rows,writers,w,im,audit,compare=True,bootstrap=not fold,ice=not fold)
        if not fold:
            # Native surfaces only for predeclared TP/TN pairs; eligibility is not optimized.
            for mid in sorted(set(roles.values())):
                r=refs[mid];f=prepare_frame(r);aliases=[k for k,v in roles.items() if v==mid]
                for pair in PAIRS[t]:
                    eligible=active_pair(native,mid,pair,'Physical');add(rows,'two_d_plan',[dict(Target=t,Outer_Fold=fold,Model_ID=mid,Comparison_Group='Native_'+SHORT[t]+'_0',Variable_1=pair[0],Variable_2=pair[1],Eligible=eligible,Reason='Both one-dimensional physical curves nonzero' if eligible else 'One-dimensional response near zero or not evaluable')])
                    if eligible:run_grid_group('Native_'+SHORT[t]+'_0',[(r,f,aliases)],list(pair),[build_grid(r['train'][v]) for v in pair],rows,writers,w,im,audit,ice=False)
            if t in TARGETS[:2]:
                for pair in PAIRS[t]:
                    eligible=all(active_pair(native,r['bundle']['Model_ID'],pair,'Physical') for r in [r0,r2]);add(rows,'two_d_plan',[dict(Target=t,Outer_Fold=fold,Model_ID=r0['bundle']['Model_ID']+'|'+r2['bundle']['Model_ID'],Comparison_Group='Fixed_pair_'+SHORT[t]+'_0',Variable_1=pair[0],Variable_2=pair[1],Eligible=eligible,Reason='Both models pass 1D gate' if eligible else 'One or both models fail 1D gate')])
                    if eligible:run_grid_group('Fixed_pair_'+SHORT[t]+'_0',entries,list(pair),[common_grid([r0,r2],v) for v in pair],rows,writers,w,im,audit,compare=True,ice=False)
    # Early common background: complete originally observed influents, identical across folds,
    # avoiding different training interpolation values in the very same historical identity.
    early=ctx['data'][t].loc[ctx['data'][t][DAY]<=int(ctx['outer_windows'][0]['Train_End'])].copy();early=early.loc[early[INF].notna().all(1)].reset_index(drop=True);early['_Missing_Influent_N']=0
    add(rows,'early_reference',pd.DataFrame({'Target':t,'Sample_ID':early[ID].astype(np.int64),'Calendar_Day':early[DAY].astype(np.int64),'Date':pd.to_datetime(early[DATE]).dt.strftime('%Y-%m-%d')}))
    if len(early)<MIN_SUPPORT:add(rows,'warnings',[dict(Scope=t,Reason='Early_complete_reference_below_30',Detail=str(len(early)))]);return
    span=int(ctx['outer_windows'][0]['Train_End']);weights=draw_weights(ab,span,rows,cache,repeats)
    # Cross-fold role-specific group includes full model as a separately identified reference.
    for role in role_maps[0]:
        rr=[refs[role_maps[i][role]] for i in [1,2,3,4,5,0]];entries=[(r,early.copy(),[role]) for r in rr];group='Cross_'+SHORT[t]+'_'+role;one={}
        for v in OP:
            result=run_grid_group(group,entries,[v],[common_grid(rr,v)],rows,writers,weights,im,audit,compare=True,bootstrap=False,ice=False)
            for (mid,scope),val in result.items():one[(mid,v,scope)]=val
        if t in TARGETS[:2]:
            for pair in PAIRS[t]:
                eligible=all(active_pair(one,r['bundle']['Model_ID'],pair,'Paired_Physical') for r in rr)
                add(rows,'two_d_plan',[dict(Target=t,Outer_Fold=-1,Model_ID='|'.join(r['bundle']['Model_ID'] for r in rr),Comparison_Group=group,Variable_1=pair[0],Variable_2=pair[1],Eligible=eligible,Reason='All models pass common 1D gate' if eligible else 'At least one model lacks nonzero comparable 1D response')])
                if eligible:run_grid_group(group,entries,list(pair),[common_grid(rr,v) for v in pair],rows,writers,weights,im,audit,compare=True,bootstrap=False,ice=False)
    LOG.info('%s 全量、五折及共同参考响应完成',t)

SHEETS=[('01_运行设置','settings'),('02_模型映射','models'),('03_模型预测复现','reproduction'),('04_最终预测器用途','selected'),('05_训练AD阈值','ad_thresholds'),('06_网格及历史频数','grids'),('07_一维PDP','one_curves'),('08_一维响应汇总','one_summary'),('09_代表ICE','ice'),('10_ICE全样本方向','ice_summary'),('11_逐点AD支持','support'),('12_共同参考样本','membership'),('13_一维Bootstrap点','one_boot_points'),('14_一维Bootstrap汇总','one_boot_summary'),('15_跨折及模型对照','comparisons'),('16_早期共同参考','early_reference'),('17_ALE局部响应','ale'),('18_二维候选及门槛','two_d_plan'),('19_二维响应面','two_curves'),('20_二维切片','slices'),('21_二维汇总','two_summary'),('22_二维Bootstrap点','two_boot_points'),('23_二维Bootstrap汇总','two_boot_summary'),('24_时间块抽样','draws'),('25_EN相关系数','coefficients'),('26_SHAP_PI参考','shap_pi'),('27_解释组证据参考','group_evidence'),('28_解释模型性能参考','model_evidence'),('29_明细文件清单','detail_index'),('30_警告与限制','warnings'),('31_方法与结果核查','checks'),('32_训练参考状态','reference_state'),('33_样本外性能参考','outer_evidence'),('34_响应解释证据对照','integrated'),('35_响应证据等级','response_evidence'),('36_跨折响应稳定性','cross_stability'),('37_二维支持诊断汇总','surface_support')]

def collect(rows):
    out={k:pd.concat(v,ignore_index=True,sort=False) for k,v in rows.items() if v}
    if 'paired_pointwise' in out:
        pp=out.pop('paired_pointwise')[['Experiment_ID','Grid_Index','Comparison_Pointwise_Joint_N']]
        out['support']=out['support'].merge(pp,on=['Experiment_ID','Grid_Index'],how='left',validate='one_to_one')
        require(out['support'].Comparison_Pointwise_Joint_N.notna().all(),'缺少配对逐点支持')
    for k in ['curves','summary','boot_points','boot_summary']:
        d=out.pop(k,pd.DataFrame(columns=['Dimension']));out['one_'+k]=d[d.Dimension==1].reset_index(drop=True);out['two_'+k]=d[d.Dimension==2].reset_index(drop=True)
    return out

def verify_results(tables,audit):
    for prefix in ['one','two']:
        s=tables[prefix+'_summary'];p=tables[prefix+'_curves']
        if s.empty:continue
        keys=['Experiment_ID','Curve_Scope'];audit.check(prefix+' 曲线汇总唯一性',not s.duplicated(keys).any() and not p.duplicated(keys+['Grid_Index']).any())
        groups=p.groupby(keys,sort=False);lookup=tables['membership'].groupby(keys,sort=False)
        for r in s.to_dict('records'):
            key=(r['Experiment_ID'],r['Curve_Scope']);q=groups.get_group(key).sort_values('Grid_Index');mem=lookup.get_group(key);ids=mem.loc[mem.Included,'Sample_ID'].astype(int).tolist()
            audit.check(str(key)+' reference membership',len(ids)==r['Common_N'] and len(set(ids))==len(ids) and fingerprint(ids)==r['Reference_Set_SHA256'] and len(q)==r['Grid_N'] and q.Common_N.eq(r['Common_N']).all())
            if r['Status']=='OK':
                c=q.Centered_PDP.to_numpy(float);audit.check(str(key)+' summary replay',np.isfinite(c).all() and close(np.ptp(c) if r['Grid_Variation_Valid'] else np.nan,r['Amplitude']) and (not 'Support' in r['Curve_Scope'] or r['Common_N']>=MIN_SUPPORT))
                if prefix=='two' and 'Support' in r['Curve_Scope']:
                    audit.check(str(key)+' nonadditivity replay',close(nonadditivity(c.reshape(q.Level_1.nunique(),q.Level_2.nunique()),r['Baseline_SD']),r['Nonadditivity']))
            else:audit.check(str(key)+' NE no invented values',q.Centered_PDP.isna().all() and pd.isna(r['Amplitude']))
    p=tables['support'];audit.check('各网格支持分母',((p.Joint_With_Base_N<=p.Joint_AD_N)&(p.Joint_AD_N<=p.Physical_N)&(p.Physical_N<=p.Reference_N)&(p.Exact_N<=p.Physical_N)).all() and close(p.Joint_With_Base_Fraction,p.Joint_With_Base_N/p.Reference_N))
    for k in ['one_boot_summary','two_boot_summary']:
        p=tables[k]
        if len(p):audit.check(k+' 重复次数/空样本',((p.Valid_Repeats<=p.Repeats)&(p.Min_Resampled_N>=0)).all() and (p.Repeats>0).all())
    if 'ice_summary' in tables:
        q=tables['ice_summary'];audit.check('ICE方向比例和为1',close(q.groupby(['Experiment_ID','Curve_Scope']).Fraction.sum(),1))
    # Direct EN zero is not a zero raw response if derived columns depend on variable.
    if 'coefficients' in tables:
        c=tables['coefficients'];s=tables['one_summary'];q=s[(s.Status=='OK')&(s.Curve_Scope=='Physical')].merge(c,left_on=['Model_ID','Variable_1'],right_on=['Model_ID','Variable'])
        audit.check('EN全部相关系数严格零的响应复核',(q.loc[q.All_Affected_Exactly_Zero & q.Grid_Variation_Valid,'Amplitude']<=1e-9).all())

def build_evidence_tables(tables,audit):
    """Keep mathematical diagnostics separate from supported response inference.
    No evidence grade changes the frozen predictions, grids, or AD threshold.
    """
    sup=tables['support'];k=['Experiment_ID','Grid_Index'];require(not sup.duplicated(k).any(),'重复逐点支持')
    require((sup.Comparison_Pointwise_Joint_N<=sup.Joint_With_Base_N).all(),'配对逐点支持超过单模型支持')
    by=sup.groupby('Experiment_ID',sort=False);evidence=[];surfaces=[]
    for prefix in ('one','two'):
        d=tables[prefix+'_summary'];records=[]
        for r in d.to_dict('records'):
            q=by.get_group(r['Experiment_ID']);valid=bool(r['Numerical_Curve_Valid']);variation=bool(r['Grid_Variation_Valid']);supported='Support' in r['Curve_Scope'];point=q.Comparison_Pointwise_Joint_N.to_numpy(int) if r['Curve_Scope'].startswith('Paired_') else q.Joint_With_Base_N.to_numpy(int)
            npoint=int((point>=MIN_SUPPORT).sum());negative=bool(r['Negative_Base_N'] or r['Negative_Scenario_N'])
            if not variation:grade='D';status='No_grid_variation'
            elif supported and valid:
                grade='A';status='Supported_near_zero' if r['Direction']=='Near_zero' else 'Supported_two_levels' if r['Grid_N']==2 and prefix=='one' else 'Supported_response'
            elif supported and npoint:grade='B';status='Pointwise_diagnostic_only'
            elif not supported and valid:grade='C';status='Physical_diagnostic_only'
            else:grade='D';status='Insufficient_common_support' if supported else 'No_common_physical_reference'
            extra=dict(Evidence_Grade=grade,Response_Status=status,Pointwise_Supported_Cell_N=npoint,Min_Pointwise_Support_N=int(point.min()),Max_Pointwise_Support_N=int(point.max()),Negative_Output_Flag=negative,Interpretation_Limit=('Negative raw output retained; ' if negative else '')+('Conditional model association only; no causal or deployment conclusion' if grade=='A' else 'Not supported response evidence'))
            records.append(extra);evidence.append({**r,**extra})
            if prefix=='two' and supported:
                surfaces.append({**r,**extra,'Grid_Cell_N':len(q),'Common_Reference_N':r['Common_N'],'Historically_Observed_Cell_N':int((q.Historical_Level_Count>0).sum()),'Physical_Cell_N':int((q.Physical_N>0).sum()),'Supported_Cell_N':npoint,'Surface_Evaluable':bool(r['Response_Evaluable']),'Nonadditivity_Evaluable':bool(pd.notna(r['Nonadditivity']) and np.isfinite(r['Nonadditivity']))})
        if len(d):
            fields=pd.DataFrame(records,index=d.index);tables[prefix+'_summary']=pd.concat([d,fields],axis=1)
            tables[prefix+'_curves']=tables[prefix+'_curves'].merge(tables[prefix+'_summary'][['Experiment_ID','Curve_Scope','Evidence_Grade','Response_Status','Negative_Output_Flag']],on=['Experiment_ID','Curve_Scope'],how='left',validate='many_to_one')
    tables['response_evidence']=pd.DataFrame(evidence)
    tables['surface_support']=pd.DataFrame(surfaces)
    # Five outer folds only; keep the original common reference/grid intersection
    # (which also includes the supplementary full-data model) for strict matched comparison.
    out=[];one=tables['one_summary'];c=tables.get('comparisons',pd.DataFrame());cross=one[one.Comparison_Group.str.startswith('Cross_') & one.Outer_Fold.between(1,5)]
    for (t,g,v,scope),q in cross.groupby(['Target','Comparison_Group','Variable_1','Curve_Scope'],sort=False):
        valid=q.Numerical_Curve_Valid & q.Grid_Variation_Valid;ad_ok=q.Response_Evaluable;z=q[valid];dirs=z.Direction
        pairs=c[(c.Target==t)&(c.Comparison_Group==g)&(c.Variable_1==v)&(c.Dimension==1)&(c.Curve_Scope==scope)&c.Fold_A.between(1,5)&c.Fold_B.between(1,5)]
        cp=pairs[pairs.Comparable];dp=cp[cp.Direction_Comparable];rs=cp.Curve_Spearman.dropna();amp=z.Amplitude.dropna()
        require(q.Outer_Fold.is_unique and q.Grid_ID.nunique()==1 and q.Common_Reference_Hash.nunique()==1,'跨折共同身份异常')
        out.append(dict(Target=t,Comparison_Group=g,Variable_1=v,Curve_Scope=scope,Expected_Folds=5,Available_Folds=len(q),Evaluable_Folds=int(valid.sum()),AD_Supported_Folds=int(ad_ok.sum()),Common_Grid_N=int(q.Grid_N.iloc[0]),Grid_ID=q.Grid_ID.iloc[0],Common_Reference_N=int(q.Common_N.iloc[0]),Common_Reference_Hash=q.Common_Reference_Hash.iloc[0],Increasing_Folds=int(dirs.eq('Increasing').sum()),Decreasing_Folds=int(dirs.eq('Decreasing').sum()),Two_Level_Increase_Folds=int(dirs.eq('Two_levels_increase').sum()),Two_Level_Decrease_Folds=int(dirs.eq('Two_levels_decrease').sum()),Near_Zero_Folds=int(dirs.eq('Near_zero').sum()),Mixed_Folds=int(dirs.eq('Nonmonotone_or_platform').sum()),Comparable_Pairs=len(cp),Supported_Comparable_Pairs=int(cp.Supported_Comparable.sum()),Directional_Comparable_Pairs=len(dp),Direction_Agreement_Rate=float(dp.Direction_Agreement.mean()) if len(dp) else np.nan,Response_Class_Agreement_Rate=float(cp.Response_Class_Agreement.mean()) if len(cp) else np.nan,Curve_Spearman_Evaluable_Pairs=len(rs),Curve_Spearman_Median=float(rs.median()) if len(rs) else np.nan,Curve_Spearman_Min=float(rs.min()) if len(rs) else np.nan,Amplitude_Min=float(amp.min()) if len(amp) else np.nan,Amplitude_Max=float(amp.max()) if len(amp) else np.nan,Status='Common_AD_supported' if len(z)==5 and 'Support' in scope else 'Physical_diagnostic_only' if len(z)==5 else 'Not_evaluable',Reference_Scope='Original matched grid/reference across five folds plus full model; counts use only five outer folds'))
    # Explicitly record empty common grid or early-reference cases instead of disappearing.
    models=tables['models'];role_set=['Best_Raw_ML','Fixed_F0','Fixed_F2'];seen={(r['Target'],r['Comparison_Group'],r['Variable_1'],r['Curve_Scope']) for r in out}
    for t in TARGETS:
        for role in role_set:
            if not ((models.Target==t)&models.Roles.str.split('|',regex=False).apply(lambda a:role in a)).any():continue
            for v in OP:
                for scope in ('Paired_Physical','Paired_Support_P95'):
                    g='Cross_'+SHORT[t]+'_'+role;key=(t,g,v,scope)
                    if key in seen:continue
                    out.append(dict(Target=t,Comparison_Group=g,Variable_1=v,Curve_Scope=scope,Expected_Folds=5,Available_Folds=0,Evaluable_Folds=0,AD_Supported_Folds=0,Common_Grid_N=np.nan,Common_Reference_N=np.nan,Comparable_Pairs=0,Supported_Comparable_Pairs=0,Directional_Comparable_Pairs=0,Status='No_common_grid_or_reference',Reference_Scope='No comparable common grid or reference'))
    tables['cross_stability']=pd.DataFrame(out)
    for k in ['Direction_Agreement_Rate','Response_Class_Agreement_Rate','Curve_Spearman_Median']:
        if k not in tables['cross_stability']:tables['cross_stability'][k]=np.nan
    e=tables['response_evidence'];audit.check('响应证据等级与有效性一致',e.Response_Evaluable.eq(e.Evidence_Grade.eq('A')).all() and e.loc[~e.Grid_Variation_Valid,'Amplitude'].isna().all() and e.loc[e.Evidence_Grade.eq('B'),'Pointwise_Supported_Cell_N'].gt(0).all())
    if len(c):audit.check('无二维伪方向一致及单水平不可比较',c.loc[c.Dimension.eq(2),'Direction_Agreement'].isna().all() and c.loc[~c.Direction_Comparable,'Direction_Agreement'].isna().all() and c.loc[~c.Comparable,'Curve_RMSE'].isna().all())
    q=tables['cross_stability'];audit.check('跨折仅五外层及比较分母',q.Evaluable_Folds.le(5).all() and q.Comparable_Pairs.le(10).all() and q.Directional_Comparable_Pairs.le(q.Comparable_Pairs).all() and q.loc[q.Directional_Comparable_Pairs.eq(0),'Direction_Agreement_Rate'].isna().all())
    if len(surfaces):
        q=tables['surface_support'];audit.check('二维支持状态与非加性边界',q.loc[~q.Surface_Evaluable,'Nonadditivity'].isna().all() and q.Supported_Cell_N.le(q.Grid_Cell_N).all())


def add_interpretation_evidence(tables,ctx,audit):
    d=tables['integrated'];e=ctx['evidence'];budget=e['15_SHAP锁定计算预算']
    ids=['Model_ID','Stream_ID','Training_Sample_Hash','Explanation_Population_Hash','Feature_Order_Hash'];q=tables['models'][ids].merge(budget[ids],on='Model_ID',how='inner',suffixes=('_09','_08'),validate='one_to_one')
    audit.check('08/09共同模型训练与特征身份',len(q)>0 and all(q[k+'_09'].eq(q[k+'_08']).all() for k in ids[1:]),len(q))
    budget=budget[budget.Outer_Fold.eq(0)]
    fields=['Model_ID','Stream_ID','Training_Sample_Hash','Feature_Order_Hash'];cols=['SHAP_Method','Selected_Cycles','Seed_Stable','Adjacent_Budget_Stable','Approximation_Stable','Stability_Status']
    b=budget[fields+cols].rename(columns={k:'Full_SHAP_'+k for k in cols});require(not b.Model_ID.duplicated().any(),'08全量预算身份重复')
    d=d.merge(b,on=fields,how='left',validate='many_to_one');audit.check('08全量SHAP预算与09模型身份匹配',d.Full_SHAP_SHAP_Method.notna().all())
    a=e['07_SHAP单变量统计'];a=a[a.Outer_Fold.eq(0)&a.Primary.eq(True)];a=a[['Model_ID','Feature','Mean_Abs_SHAP','Spearman_Rho','Direction_Status']].rename(columns={'Mean_Abs_SHAP':'Full_SHAP_Mean_Abs','Spearman_Rho':'Full_SHAP_Direction_Rho','Direction_Status':'Full_SHAP_Direction'})
    d=d.merge(a,on=['Model_ID','Feature'],how='left',validate='many_to_one');audit.check('08全量主SHAP特征覆盖',d.Full_SHAP_Mean_Abs.notna().all())
    # Report the specific feature's direction categories across the tested budget/seed
    # experiments, not a model-wide failure as if every feature had failed.
    appr=e['14_SHAP近似计算稳定性'];exp_ids=set(appr.Experiment_A.astype(str))|set(appr.Experiment_B.astype(str));v=e['07_SHAP单变量统计'];v=v[v.Experiment_ID.astype(str).isin(exp_ids)&v.Outer_Fold.eq(0)]
    rows=[]
    for (mid,feature),q in v.groupby(['Model_ID','Feature'],sort=False):
        vals=sorted(set(q.Direction_Status.astype(str)));rows.append(dict(Model_ID=mid,Feature=feature,Full_SHAP_Budget_Direction_Classes_JSON=js(vals),Full_SHAP_Budget_Direction_Class_N=len(vals)))
    if rows:d=d.merge(pd.DataFrame(rows),on=['Model_ID','Feature'],how='left',validate='many_to_one')
    cross=tables['cross_stability'];cross=cross[cross.Comparison_Group.str.endswith('_Best_Raw_ML')&cross.Curve_Scope.eq('Paired_Support_P95')]
    ccols=['Evaluable_Folds','AD_Supported_Folds','Common_Grid_N','Common_Reference_N','Directional_Comparable_Pairs','Direction_Agreement_Rate','Response_Class_Agreement_Rate','Curve_Spearman_Median','Status'];d=d.merge(cross[['Target','Variable_1']+ccols].rename(columns={k:'Cross_'+k for k in ccols}),on=['Target','Variable_1'],how='left',validate='many_to_one')
    d['Evidence_Scope']='Full frozen response and same-model primary SHAP; pooled outer SHAP/PI and matched five-fold response are different time/model scopes; no unified score, causality or deployment claim'
    tables['integrated']=d

def draw_figures(directory,tables):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from PIL import Image
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);figs=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    def save(fig,name):
        p=directory/name;fig.savefig(p,dpi=DPI,facecolor='white',bbox_inches='tight');plt.close(fig)
        with Image.open(p) as im:
            require(im.format=='PNG' and all(abs(z-DPI)<.1 for z in im.info['dpi']),'图件格式/DPI异常');figs.append(dict(file='figures/'+name,SHA256=sha256_file(p),Pixel_Size=list(im.size),DPI=list(im.info['dpi'])))
    def empty(ax,text):ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes,wrap=True);ax.set_xticks([]);ax.set_yticks([])
    curves=tables['one_curves'];boot=tables['one_boot_points'];ice=tables.get('ice',pd.DataFrame());sup=tables['support']
    for t in TARGETS:
        q=curves[(curves.Target==t)&(curves.Outer_Fold==0)&curves.Comparison_Group.str.startswith('Native_')&curves.Roles.str.contains('Best_Raw_ML',regex=False)]
        if not len(q):continue
        f,axes=plt.subplots(2,3,figsize=(11,6.4),constrained_layout=True)
        for ax,v in zip(axes.flat,OP):
            for scope,color,ls in [('Physical','#555555','--'),('Support_P95','#176B87','-')]:
                a=q[(q.Variable_1==v)&(q.Curve_Scope==scope)].sort_values('Level_1');a=a[a.Status=='OK'];
                if a.empty:continue
                xx=a.Level_1.to_numpy(float);yy=a.Centered_PDP.to_numpy(float);ax.plot(xx,yy,marker='o',ms=3,lw=1.4,ls=ls,color=color,label=('Physical diagnostic only' if scope=='Physical' else 'Common AD support')+' (n='+str(int(a.Common_N.iloc[0]))+')')
                if len(boot):
                    b=boot[(boot.Experiment_ID==a.Experiment_ID.iloc[0])&(boot.Curve_Scope==scope)&(boot.Block_Length==14)].sort_values('Level_1')
                    if len(b)==len(a):ax.fill_between(xx,b.Lower.to_numpy(float),b.Upper.to_numpy(float),color=color,alpha=.13)
            if q.loc[q.Variable_1.eq(v),'Level_1'].nunique()==1:ax.set_title('Single level: no response comparison',fontsize=8)
            ax.axhline(0,color='.8',lw=.7);ax.set_xlabel(LABEL[v]);ax.set_ylabel('Centered prediction (mg/L)');
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7,frameon=False)
            else:empty(ax,'No common response')
        axes.flat[-1].axis('off');f.suptitle(SHORT[t]+' | frozen Best Raw ML, 14-day background bootstrap');save(f,'pdp_'+SHORT[t]+'.png')
        f,axes=plt.subplots(2,3,figsize=(11,6.4),constrained_layout=True)
        for ax,v in zip(axes.flat,OP):
            a=q[(q.Variable_1==v)&(q.Curve_Scope=='Support_P95')&(q.Status=='OK')];
            if len(a)==0:a=q[(q.Variable_1==v)&(q.Curve_Scope=='Physical')&(q.Status=='OK')]
            if len(a) and len(ice):
                b=ice[(ice.Experiment_ID==a.Experiment_ID.iloc[0])&(ice.Curve_Scope==a.Curve_Scope.iloc[0])];
                for _,g in b.groupby('Sample_ID'):ax.plot(g.Level_1,g.Centered_ICE,color='#777777',alpha=.14,lw=.5)
                supported=a.Curve_Scope.iloc[0]=='Support_P95';ax.plot(a.Level_1,a.Centered_PDP,marker='o',ls='-' if supported else '--',color='#176B87' if supported else '#777777',lw=1.7,ms=3);ax.set_title(('Common AD support' if supported else 'Physical diagnostic only\nInsufficient common AD support')+' | ICE n='+str(b.Sample_ID.nunique())+('\nSingle level: no response comparison' if a.Level_1.nunique()<2 else ''),fontsize=8)
            else:empty(ax,'Not evaluable')
            ax.set_xlabel(LABEL[v]);ax.set_ylabel('Centered ICE (mg/L)')
        axes.flat[-1].axis('off');f.suptitle(SHORT[t]+' | individual conditional responses');save(f,'ice_'+SHORT[t]+'.png')
        f,axes=plt.subplots(2,3,figsize=(11,6.4),constrained_layout=True)
        for ax,v in zip(axes.flat,OP):
            a=sup[(sup.Target==t)&(sup.Outer_Fold==0)&sup.Comparison_Group.str.startswith('Native_')&sup.Roles.str.contains('Best_Raw_ML',regex=False)&(sup.Dimension==1)&(sup.Variable_1==v)].sort_values('Level_1');
            if len(a):
                ax.plot(a.Level_1,a.Physical_N/a.Reference_N,'o--',label='Physical',ms=3);ax.plot(a.Level_1,a.Operation_Supported_N/a.Reference_N,'o-',label='Operation AD',ms=3);ax.plot(a.Level_1,a.Joint_With_Base_Fraction,'o-',label='Joint with baseline',ms=3);ax.set_ylim(-.03,1.03);ax.legend(fontsize=7,frameon=False)
            ax.set_xlabel(LABEL[v]);ax.set_ylabel('Reference fraction')
        axes.flat[-1].axis('off');f.suptitle(SHORT[t]+' | historical support by level');save(f,'ad_support_'+SHORT[t]+'.png')
        # Full fixed F0/F2 matched and crossfold best raw curves.
        for label,group in [('fixed_pair','Fixed_pair_'+SHORT[t]+'_0'),('cross_fold','Cross_'+SHORT[t]+'_Best_Raw_ML')]:
            q2=curves[curves.Comparison_Group==group];
            if q2.empty:continue
            f,axes=plt.subplots(2,3,figsize=(11,6.5),constrained_layout=True)
            for ax,v in zip(axes.flat,OP):
                z=q2[q2.Variable_1==v];chosen='Paired_Support_P95' if (z.Curve_Scope.eq('Paired_Support_P95')&z.Status.eq('OK')).any() else 'Paired_Physical';z=z[(z.Curve_Scope==chosen)&(z.Status=='OK')]
                for mid,a in z.groupby('Model_ID',sort=False):ax.plot(a.Level_1,a.Centered_PDP,marker='o',ls='--' if chosen=='Paired_Physical' else '-',ms=3,lw=1,color='#777777' if chosen=='Paired_Physical' else None,alpha=.75 if a.Outer_Fold.iloc[0]==0 else 1,label=(a.Feature_Group.iloc[0] if label=='fixed_pair' else 'Full (supplement)' if a.Outer_Fold.iloc[0]==0 else 'Fold '+str(a.Outer_Fold.iloc[0])))
                if len(z):ax.set_title(('Common AD support' if chosen=='Paired_Support_P95' else 'Physical diagnostic only\nInsufficient common AD support')+' | n='+str(z.Common_N.iloc[0])+('\nSingle level: no response comparison' if z.Level_1.nunique()<2 else ''),fontsize=8);ax.legend(frameon=False,fontsize=7)
                else:empty(ax,'Not comparable')
                ax.set_xlabel(LABEL[v]);ax.set_ylabel('Centered prediction (mg/L)')
            axes.flat[-1].axis('off');f.suptitle(SHORT[t]+' | '+label.replace('_',' '));save(f,label+'_'+SHORT[t]+'.png')
    # Never render an interpolated or continuous contour from unsupported grid cells.
    two=tables['two_curves'];
    if len(two):
        for eid,a in two[(two.Outer_Fold==0)&two.Comparison_Group.str.startswith('Native_')&two.Roles.str.contains('Best_Raw_ML',regex=False)].groupby('Experiment_ID'):
            z=a[(a.Curve_Scope=='Support_P95')&(a.Response_Evaluable)];q=sup[sup.Experiment_ID==eid].sort_values('Grid_Index');t=q.Target.iloc[0];v1=q.Variable_1.iloc[0];v2=q.Variable_2.iloc[0]
            f,axes=plt.subplots(1,2,figsize=(9.8,4.1),constrained_layout=True)
            if len(z):
                sc=axes[0].scatter(z.Level_1,z.Level_2,c=z.Centered_PDP,cmap='coolwarm',s=80,marker='s');f.colorbar(sc,ax=axes[0],label='Centered prediction (mg/L)');axes[0].set_title('Common supported surface | n='+str(z.Common_N.iloc[0]))
            else:
                # Only supported points shown descriptively, no connecting lines or surface.
                ok=q.Joint_With_Base_N>=MIN_SUPPORT
                if ok.any():
                    sc=axes[0].scatter(q.loc[ok,'Level_1'],q.loc[ok,'Level_2'],c=q.loc[ok,'Pointwise_Supported_Mean'],cmap='coolwarm',s=70,marker='s');f.colorbar(sc,ax=axes[0],label='Pointwise delta (mg/L)');axes[0].set_title('Pointwise diagnostic only\nDifferent references; no common surface')
                else:empty(axes[0],'No supported cell with n ≥ 30')
            sc=axes[1].scatter(q.Level_1,q.Level_2,c=q.Joint_With_Base_Fraction,vmin=0,vmax=1,cmap='viridis',s=80,marker='s');f.colorbar(sc,ax=axes[1],label='Joint support fraction');exact=q.Historical_Level_Count>0;axes[1].scatter(q.loc[exact,'Level_1'],q.loc[exact,'Level_2'],facecolors='none',edgecolors='black',s=30,label='Observed pair');axes[1].legend(frameon=False,fontsize=8);axes[1].set_title('Support diagnostics')
            for ax in axes:ax.set_xlabel(LABEL[v1]);ax.set_ylabel(LABEL[v2])
            f.suptitle(SHORT[t]+' | '+LABEL[v1]+' × '+LABEL[v2]);save(f,'surface_'+SHORT[t]+'_'+str(OP.index(v1))+'_'+str(OP.index(v2))+'.png')
    return figs

def build_detail_index(details):
    """Excel is scalar-only; retain the original structured schema in manifest."""
    records=[]
    for kind,record in details.items():
        row={'Kind':kind}
        for key,value in record.items():
            row[key]=js(value) if isinstance(value,(list,tuple,dict)) else value
        records.append(row)
    return pd.DataFrame(records)


def prepare_excel_tables(tables):
    """Preflight all sheets before opening the workbook. No mutation of analysis data.
    Convert structured metadata to lossless JSON; reject unknown non-scalars and
    oversized strings instead of passing them to the shared 03 writer or truncating.
    Both writer and 05 readback receive the same scalar-only tables.
    """
    from pandas.api.types import is_scalar, is_object_dtype, is_string_dtype
    result=[]
    for name,key in SHEETS:
        d=tables.get(key,pd.DataFrame(columns=['No_Records']))
        require(not d.columns.duplicated().any(),'duplicate columns '+name)
        out=d
        for col in d.columns:
            values=d[col]
            if not (is_object_dtype(values.dtype) or is_string_dtype(values.dtype)):
                continue
            nested=values.map(lambda v:isinstance(v,(list,tuple,dict,np.ndarray)))
            if nested.any():
                if out is d:out=d.copy()
                try:
                    out.loc[nested,col]=values.loc[nested].map(lambda v:js(v.tolist() if isinstance(v,np.ndarray) else v))
                except (TypeError,ValueError) as exc:
                    raise ValueError('Excel structured metadata cannot be serialized: '+name+' / '+str(col)) from exc
                values=out[col]
            require(values.map(is_scalar).all(),'Excel non-scalar field: '+name+' / '+str(col))
            require(not values.map(lambda v:isinstance(v,str) and len(v)>32767).any(),'Excel cell text exceeds 32767 characters: '+name+' / '+str(col))
        if len(out)<1048576:result.append((name,out))
        else:
            for i,start in enumerate(range(0,len(out),1000000),1):result.append((name+'_'+str(i),out.iloc[start:start+1000000].reset_index(drop=True)))
    require(not(set(tables)-{k for _,k in SHEETS}),'unexported tables '+str(set(tables)-{k for _,k in SHEETS}))
    return result


def excel_export_self_test(n,freeze,audit):
    """Use the actual upstream writer/reader before expensive formal calculations."""
    details={'response_part01':{'File':'part01.parquet','Rows':30,'Columns':['Sample_ID','Predicted'],'Data_Types':['int64','double'],'Readback_Verified':True},
             'response_part02':{'File':'part02.parquet','Rows':30,'Columns':['Sample_ID','Predicted'],'Data_Types':['int64','double'],'Readback_Verified':True},
             'boot':{'File':'boot.parquet','Rows':60,'Columns':['Repeat','Value'],'Data_Types':['int64','double'],'Readback_Verified':True}}
    index=build_detail_index(details)
    # Include nested metadata on another sheet, numeric/Boolean/missing/date values,
    # and ensure all 37 sheet positions traverse the real shared export interface.
    extra=pd.DataFrame({'Number':[1.25,np.nan],'Flag':[True,False],'Metadata':[['x','y'],{'z':2}],'Array':[np.array([1,2]),np.array([3,4])],'Date':pd.to_datetime(['2024-01-01','2024-01-02'])})
    with tempfile.TemporaryDirectory(prefix='09_excel_self_test_') as tmp:
        p=Path(tmp)/'test.xlsx'
        counts=write_workbook(n,freeze,p,{'detail_index':index,'warnings':extra})
        q=pd.read_excel(p,sheet_name='29_明细文件清单',engine='openpyxl')
        e=pd.read_excel(p,sheet_name='30_警告与限制',engine='openpyxl')
        audit.check('v2.1 Excel三明细schema JSON往返',len(counts)==len(SHEETS) and len(q)==3 and all(json.loads(r.Columns)==details[r.Kind]['Columns'] and json.loads(r.Data_Types)==details[r.Kind]['Data_Types'] for r in q.itertuples()))
        audit.check('v2.1 Excel列表字典数组及标量读回',json.loads(e.Metadata.iloc[0])==['x','y'] and json.loads(e.Metadata.iloc[1])=={'z':2} and json.loads(e.Array.iloc[0])==[1,2] and close(e.Number,[1.25,np.nan]) and e.Flag.tolist()==[True,False] and pd.Timestamp(e.Date.iloc[0])==pd.Timestamp('2024-01-01'))
    audit.check('v2.1 Manifest原始schema未变',details['response_part01']['Columns']==['Sample_ID','Predicted'] and isinstance(extra.Metadata.iloc[0],list))


def write_workbook(n,freeze,path,tables):
    sheets=prepare_excel_tables(tables)
    n._write_workbook(path,sheets);freeze.verify_excel(path,sheets)
    return {name:len(d) for name,d in sheets}

def run_full(root,out,final_out=None):
    final_out=Path(out) if final_out is None else Path(final_out)
    start=time.perf_counter();versions=check_dependencies();audit=Audit();self_tests(audit,detail_format='parquet');ctx=load_project_context(root,audit,versions);excel_export_self_test(ctx['n'],ctx['freeze'],audit)
    config=dict(Mode='FORMAL',Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Targets=TARGETS,Operation_Variables=OP,Grid_Rule='Observed levels <=21, otherwise 21 quantiles P5-P95; earliest training grid for common comparisons, intersect train ranges and discrete levels',Fixed_Response=FIXED,Two_D_Pairs=PAIRS,Near_Zero_Ratio=.02,Numeric_Tolerance=ZERO,Direction_Rho=.8,ICE_Direction_Rho=.7,ICE_Plot_N=ICE_N,Support_Min_N=MIN_SUPPORT,AD_Rule='06 P95 exact/neighbor operation and input In-AD; no new constant level; baseline also supported; intersection across levels and compared models; ranges reported separately',Reference='Actual training imputation; early common complete observed influents across folds',Block_Lengths=BLOCKS,Bootstrap_Repeats=REPEATS,Bootstrap_Seed=SEED,Bootstrap_Interpretation='Fixed model, calendar background composition only; no prediction or model parameter CI',ALE_Min_Bin_N=20,Physical_Rule='02 valid_operation; Q=57.6/HRT auxiliary',Negative_Prediction='Raw retained and flagged; no risk inference',Refit_Count=0,Figure_DPI=DPI,Run_From_Scratch=True,Scope='Conditional association only; no optimization, recursive trajectory or causal interpretation',Full_Fold_Label=0,Response_Partition='two files; nearest half row count at complete experiment/grid point boundary',Evidence_Levels='A common AD supported variation; B pointwise diagnostic only; C physical diagnostic only; D not evaluable',Single_Level='retain predictions; amplitude/direction inference unavailable',Cross_Fold='five outer folds only in stability counts; original common grid/reference intersection includes full model as supplementary',Publication='replace complete 09 directory after verification; no previous successful output retained after publication',Physical_Diagnostic='numerical only; not supported evidence',Excel_Metadata='schema lists serialized as JSON in Excel; original structured metadata preserved in manifest; scalar preflight and early export/readback self-test')
    ctx['paths']['Conditional_Response_Script_SHA256']=Path(__file__).resolve();ctx['hashes']['Conditional_Response_Script_SHA256']=sha256_file(__file__)
    signature={**ctx['hashes'],'Config_Fingerprint':fingerprint(config),'Dependency_Versions':versions};rows=defaultdict(list);cache={}
    with tempfile.TemporaryDirectory(prefix='09_work_',dir=out) as tmp,threadpool_limits(limits=1):
        stage=Path(tmp);writers={'response':ResponseShardWriter(stage),'boot':DetailWriter(stage/DETAIL_NAMES['boot'])}
        try:
            for t in TARGETS:process_target(ctx,t,rows,writers,cache,audit)
            writers['response'].close();boot_record=writers['boot'].verify()
        finally:
            for w in writers.values():w.close()
        for key,s in [('shap_pi','31_SHAP与PI对照'),('group_evidence','32_综合解释证据'),('model_evidence','36_解释模型性能')]:add(rows,key,ctx['evidence'][s])
        add(rows,'warnings',[dict(Scope='All',Reason='Interpretation_only',Detail='No virtual observation labels, no causal/steady-state/control conclusions; prediction intervals from 07 not transferred to frozen scenarios.'),dict(Scope='Cross_fold',Reason='Complete_early_influent_subset',Detail='Early common complete original influent records only; native curves retain all training references; different scopes not pooled.'),dict(Scope='2D',Reason='Support_gate',Detail='Nonzero 1D physical curves required. Full physical diagnostic grid retained; no supported common surface or nonadditivity when joint N<30. Pointwise support diagnostic only.'),dict(Scope='NH4/COD',Reason='Exploratory',Detail='Historical baseline selected in 05; raw ML response is not validated intervention evidence.')])
        tables=collect(rows);build_evidence_tables(tables,audit);verify_results(tables,audit);details=split_response_shards(writers['response'],stage,tables,audit);details['boot']=dict(boot_record,Part=1,Logical_Dataset='boot');verify_boot_detail(stage/DETAIL_NAMES['boot'],tables,audit);
        primary=tables['one_summary'];primary=primary[(primary.Outer_Fold==0)&primary.Comparison_Group.str.startswith('Native_')&primary.Roles.str.contains('Best_Raw_ML',regex=False)].copy();e=ctx['evidence']['31_SHAP与PI对照'];tables['integrated']=primary.merge(e,left_on=['Target','Variable_1'],right_on=['Target','Feature'],how='left',validate='many_to_one');tables['integrated']['Evidence_Scope']='Full frozen response vs five-fold Best_Raw_ML SHAP/PI (different model/time scopes); no unified score or causal inference';audit.check('响应解释对照身份/覆盖',len(tables['integrated'])==len(primary) and tables['integrated'].Feature.notna().all());add_interpretation_evidence(tables,ctx,audit);
        audit.check('全四目标六时间模型角色',set(tables['models'].Target)==set(TARGETS) and tables['selected'].groupby('Target').Outer_Fold.nunique().eq(6).all() and not tables['models'].Model_ID.duplicated().any());audit.check('模型角色覆盖',tables['models'].Roles.str.contains('Best_Raw_ML',regex=False).sum()==24 and tables['models'].Roles.str.contains('Fixed_F2',regex=False).sum()==24 and tables['models'].Roles.str.contains('Fixed_F0',regex=False).sum()==12)
        audit.check('输入文件运行前后指纹一致',all(sha256_file(v)==ctx['hashes'][k] for k,v in ctx['paths'].items()))
        tables['settings']=pd.DataFrame([dict(Key=k,Value=js(v) if isinstance(v,(list,dict)) else v) for k,v in {**config,**signature}.items()]);tables['detail_index']=build_detail_index(details);tables['checks']=pd.DataFrame(audit.rows)
        LOG.info('Generate 600 DPI figures and export workbook');figures=draw_figures(stage/'figures',tables);require(len(figures)>0 and len({x['file'] for x in figures})==len(figures),'图件数量错误')
        book=stage/WORKBOOK;sheetrows=write_workbook(ctx['n'],ctx['freeze'],book,tables)
        manifest=dict(Run_Status='SUCCESS',Script_Version=VERSION,Interface_Version=INTERFACE_VERSION,Run_UTC=datetime.now(timezone.utc).isoformat(),Config=config,Config_Fingerprint=fingerprint(config),Fingerprints=signature,Input_Paths={k:str(v) for k,v in ctx['paths'].items()},Workbook_SHA256=sha256_file(book),Output_Workbook=str(final_out/WORKBOOK),Model_Refit_Count=0,Model_Package_Count=24,Unique_Response_Model_Count=int(tables['models'].Model_ID.nunique()),One_D_Curve_Count=len(tables['one_summary']),Two_D_Curve_Count=len(tables['two_summary']),Detail_Files=details,Logical_Datasets=logical_detail_datasets(details),Worksheet_Rows=sheetrows,Check_Count=len(audit.rows),Readback_Verified=True,Readback_Scope='Excel all sheets header/size, small sheets all values, large endpoints/count; all Parquet row groups content fingerprint; split row-group equality; response/Bootstrap summaries replay',Figures=figures,Elapsed_Seconds=time.perf_counter()-start,Resume_Enabled=False,Run_From_Scratch=True,Dependency_Versions=versions)
        verify_detail_manifest(stage,manifest,verify_files=True)
        atomic_json(stage/MANIFEST,manifest)
        # SUCCESS published last; previous successful outputs are not treated as this run until then.
        for rel in [WORKBOOK]+[r['File'] for r in details.values()]+[r['file'] for r in figures]+[MANIFEST]:
            dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,dest)
    LOG.info('SUCCESS | %s | %d checks | zero refits',out,len(audit.rows));return manifest

def publish_directory(stage,out):
    """Directory-level replacement on the same filesystem. Old result exists only
    as a temporary rollback target during publication; it is deleted on success.
    No old result is copied into the new output directory.
    """
    stage=Path(stage);out=Path(out);require(stage.is_dir() and (stage/MANIFEST).is_file(),'新结果未完整发布')
    old=out.parent/('.'+out.name+'_rollback_only');require(not old.exists(),'临时回滚路径已存在；请检查上次中断的发布，不自动删除')
    moved=False
    try:
        if out.exists():os.replace(out,old);moved=True
        os.replace(stage,out)
    except BaseException:
        if moved and not out.exists():os.replace(old,out)
        raise
    if moved:shutil.rmtree(old)


def run(root,overwrite=True):
    root=Path(root).resolve();out=root/'outputs'/'09_conditional_response';out.parent.mkdir(parents=True,exist_ok=True);lock=out.parent/'.09_running.lock'
    require(not (out/'.09_running.lock').exists(),'旧09运行锁存在；确认无旧09进程后清理')
    require(not (out.parent/('.'+out.name+'_rollback_only')).exists(),'发现中断发布的回滚目录；请先检查并恢复/清理，避免丢失旧结果')
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('09运行锁已存在；仅确认无09进程时才手动删除 '+str(lock))
    # Stage is a sibling, not inside the old result directory. Failure before
    # publication leaves prior files untouched (including its valid manifest).
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(str(os.getpid()))
        with tempfile.TemporaryDirectory(prefix='.09_new_',dir=out.parent) as tmp:
            stage=Path(tmp)/'new';stage.mkdir();manifest=run_full(root,stage,final_out=out)
            require(manifest['Run_Status']=='SUCCESS' and manifest['Readback_Verified'],'新结果未通过验收')
            expected={WORKBOOK,MANIFEST,*DETAIL_NAMES.values(),'figures'};require({p.name for p in stage.iterdir()}==expected,'09新输出存在多余或缺失文件')
            publish_directory(stage,out)
        LOG.info('正式结果已整体替换 | %s | 不保留上一版',out);return manifest
    finally:lock.unlink()


def load_conditional_response_results(output_dir=OUTPUT_DIR,load_tables=True,verify_details=False):
    d=Path(output_dir);m=read_json(d/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Interface_Version']==INTERFACE_VERSION and m['Script_Version']==VERSION and m['Config']['Mode']=='FORMAL','09未正式发布');require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'] and sha256_file(__file__)==m['Fingerprints']['Conditional_Response_Script_SHA256'],'09文件或配置指纹不符')
    verify_detail_manifest(d,m,verify_files=verify_details)
    if not load_tables:return m
    return pd.read_excel(d/WORKBOOK,sheet_name=['08_一维响应汇总','15_跨折及模型对照','21_二维汇总','35_响应证据等级','36_跨折响应稳定性','37_二维支持诊断汇总'],engine='openpyxl'),m

def self_tests(audit,detail_format='csv.gz'):
    # No official estimator fitting. Independent numerical and degenerate cases.
    audit.check('自检历史离散网格',close(build_grid([.75,.35,.75,2]),[.35,.75,2]))
    audit.check('自检连续分位网格',len(build_grid(np.arange(100)))==21 and close(build_grid(np.arange(100))[[0,-1]],[4.95,94.05]))
    audit.check('自检单水平不宣称零响应',curve_metrics([1],[0],1)['Direction']=='Single_level')
    audit.check('自检两水平',curve_metrics([1,2],[0,.5],1)['Direction']=='Two_levels_increase')
    audit.check('自检非近零方向',curve_metrics([1,2,3],[0,1,2],1)['Direction']=='Increasing' and curve_metrics([1,2,3],[2,1,0],1)['Direction']=='Decreasing')
    audit.check('自检近零幅度',curve_metrics([1,2,3],[0,.001,.002],1)['Direction']=='Near_zero')
    audit.check('自检标准差为零',np.isnan(curve_metrics([1,2,3],[0,1,2],0)['Normalized_Amplitude']))
    audit.check('自检非加性指数',close(nonadditivity(np.add.outer([1,2,3],[3,5])),0) and close(nonadditivity(np.array([[1,-1],[-1,1]])),1) and np.isnan(nonadditivity([[1,1],[1,1]])) and np.isnan(nonadditivity([[1,np.nan],[1,3]])))
    a=np.array([[1,2],[4,8],[9,18]],float);w=np.array([[1,0,2,0],[0,3,0,0],[0,0,0,4]],int);out,n=bootstrap_curve(a,[True,True,False],[1,3,4],w);audit.check('自检日历缺测和空抽样',close(out,[[3,6],[np.nan,np.nan],[np.nan,np.nan]]) and np.array_equal(n,[3,0,0]))
    additional_self_tests(audit,detail_format)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/('test.'+detail_format);wr=DetailWriter(p,detail_format);d=pd.DataFrame({'ID':np.array([1,2],np.int64),'Value':[.2,np.nan],'Label':['ok','invalid'],'Flag':[True,False]});wr.write(d);wr.write(d.iloc[:1]);r=wr.verify();audit.check('自检明细格式/读回',r['Rows']==3 and r['Readback_Verified'])

def additional_self_tests(audit,fmt):
    fixture={'response_part01':{'Columns':['x','y'],'Data_Types':['int64','double']}};index=build_detail_index(fixture);audit.check('v2.1 明细索引Excel标量化',json.loads(index.Columns.iloc[0])==fixture['response_part01']['Columns'] and json.loads(index.Data_Types.iloc[0])==fixture['response_part01']['Data_Types'])
    r=curve_metrics([1],[.2],1);audit.check('v2 单水平保留点值但推断NA',r['Direction']=='Single_level' and np.isnan(r['Amplitude']) and np.isnan(r['High_Low_Delta']))
    audit.check('v2 拆分完整网格边界/平衡',split_boundary([4,5,4,5])==9 and split_boundary([5,5,5])==5)
    # Actual curve_report path; no fitted model needed, fixed reference and known matrix.
    class Sink:
        def write(self,d):pass
    n=30;frame=pd.DataFrame({ID:np.arange(1,n+1),DAY:np.arange(1,n+1),DATE:pd.date_range('2024-01-01',periods=n)})
    base=np.linspace(1,2,n);meta={'Experiment_ID':'fixture','Dimension':1,'Target':'eff.TP','Model_ID':'fixture','Comparison_Group':'Native_fixture','Variable_1':'HRT','Variable_2':'','Outer_Fold':0,'Roles':'Best_Raw_ML','Grid_ID':'fixture'}
    mat={'delta':np.tile([0.,.5],(n,1)),'p':base[:,None]+[0.,.5],'base':base,'frame':frame};coords=[(1.,np.nan),(2.,np.nan)]
    rows=defaultdict(list);s29,_=curve_report({},mat,np.arange(n)<29,coords,(2,),meta,'Support_P95',rows,Sink(),{},None,audit,bootstrap=False,ice=False);s30,c=curve_report({},mat,np.ones(n,bool),coords,(2,),meta,'Support_P95',rows,Sink(),{},None,audit,bootstrap=False,ice=False)
    audit.check('v2 共同支持29/30边界',not s29['Response_Evaluable'] and np.isnan(s29['Amplitude']) and s30['Response_Evaluable'] and close(c,[0,.5]))
    one={'delta':mat['delta'][:,:1],'p':mat['p'][:,:1],'base':base,'frame':frame};s1,c1=curve_report({},one,np.ones(n,bool),coords[:1],(1,),meta,'Support_P95',rows,Sink(),{},None,audit,bootstrap=False,ice=False);audit.check('v2 单水平数值有效但响应不可评价',s1['Numerical_Curve_Valid'] and not s1['Response_Evaluable'] and np.isnan(s1['Amplitude']) and close(c1,[0]))
    ma={**meta,'Model_ID':'A'};mb={**meta,'Model_ID':'B'};comp=defaultdict(list);compare_curves(comp,'fixture','Paired_Support_P95',['HRT'],coords,[(ma,s30,c),(mb,{**s30,'Reference_Set_SHA256':'different'},c)]);audit.check('v2 不同参考身份拒绝配对',not comp['comparisons'][0].iloc[0].Comparable)
    ma2={**ma,'Grid_ID':'two'};mb2={**mb,'Grid_ID':'two'};s2={**s30,'Direction':'Two_dimensional','Amplitude':1.};comp=defaultdict(list);compare_curves(comp,'fixture','Paired_Support_P95',['HRT','Aerobic_DO'],[(1,1),(1,2),(2,1),(2,2)],[(ma2,s2,np.array([0,1,1,0.])),(mb2,s2,np.array([0,1,1,0.]))]);audit.check('v2 二维无伪方向一致',comp['comparisons'][0].iloc[0].Comparable and pd.isna(comp['comparisons'][0].iloc[0].Direction_Agreement))
    # Test directory replacement including old unsplit file and stale figure removal.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/'old';out.mkdir();(out/'conditional_response_detail.parquet').write_text('old');(out/MANIFEST).write_text('old');(out/'obsolete.png').write_text('old')
        stage=root/'new';stage.mkdir();(stage/MANIFEST).write_text('new');(stage/DETAIL_NAMES['response_part01']).write_text('part1');publish_directory(stage,out)
        audit.check('v2 成功后旧文件与旧目录不保留',set(p.name for p in out.iterdir())=={MANIFEST,DETAIL_NAMES['response_part01']} and not (root/'.old_rollback_only').exists() and (out/MANIFEST).read_text()=='new')
        bad=root/'incomplete';bad.mkdir()
        try:publish_directory(bad,out)
        except ValueError:pass
        else:raise AssertionError('invalid staging published')
        audit.check('v2 不完整新结果不覆盖有效旧结果',(out/MANIFEST).read_text()=='new')
    if fmt=='parquet':parquet_split_self_test(audit)


def parquet_split_self_test(audit):
    import pyarrow as pa,pyarrow.parquet as pq
    # Use actual production split and replay functions on a 2-grid synthetic fixture.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);w=ResponseShardWriter(root);n=30;frame=pd.DataFrame({ID:np.arange(1,n+1),DAY:np.arange(1,n+1),DATE:pd.date_range('2024-01-01',periods=n)});base=np.arange(n,dtype=float)/100;ident={k:'fixture_'+k for k in MODEL_ID_FIELDS};m=dict(Target='eff.TP',Experiment_ID='fixture',Comparison_Group='Native_fixture',Variable_1='HRT',Variable_2='',Grid_ID='grid',Reference_Population_Hash=sample_hash(frame),**ident)
        supp=[];original=[];curves=[];mask=np.ones(n,bool)
        for j in range(2):
            d=pd.DataFrame({**m,'Grid_Index':j,'Level_1':float(j),'Level_2':np.nan,'Sample_ID':frame[ID],'Calendar_Day':frame[DAY],'Date':frame[DATE].dt.strftime('%Y-%m-%d'),'Base_Predicted':base,'Predicted':base+j/10,'Centered_Response':(base+j/10)-base,'Physical_Valid':mask,'Joint_AD_P95':mask,'Base_Joint_AD_P95':mask,'Exact_Operation':mask});w.write(d);original.append(d)
            for scope in ['Physical','Support_P95']:
                delta=d.Centered_Response.to_numpy(float);pred=d.Predicted.to_numpy(float);curves.append(dict(Experiment_ID='fixture',Grid_Index=j,Curve_Scope=scope,Common_N=n,Status='OK',PDP=float(pred.mean()),Centered_PDP=float(delta.mean()),Centered_P05=float(np.quantile(delta,.05)),Centered_P50=float(np.median(delta)),Centered_P95=float(np.quantile(delta,.95)),Prediction_P05=float(np.quantile(pred,.05)),Prediction_P95=float(np.quantile(pred,.95))))
            supp.append({**m,'Grid_Index':j,'Level_1':float(j),'Level_2':np.nan,'Reference_N':n,'Physical_N':n,'Joint_AD_N':n,'Joint_With_Base_N':n,'Comparison_Pointwise_Joint_N':n,'Exact_N':n,'Pointwise_Physical_Mean':float(d.Centered_Response.mean()),'Pointwise_Supported_Mean':float(d.Centered_Response.mean())})
        memberships=pd.concat([pd.DataFrame({'Experiment_ID':'fixture','Curve_Scope':scope,'Sample_ID':frame[ID],'Calendar_Day':frame[DAY],'Included':mask}) for scope in ['Physical','Support_P95']],ignore_index=True);summary=pd.DataFrame([{**m,'Curve_Scope':scope} for scope in ['Physical','Support_P95']]);tables={'support':pd.DataFrame(supp),'membership':memberships,'one_summary':summary,'two_summary':summary.iloc[:0],'one_curves':pd.DataFrame(curves),'two_curves':pd.DataFrame(curves).iloc[:0]};r=split_response_shards(w,root,tables,audit)
        merged=pa.concat_tables([pq.read_table(root/r[k]['File']) for k in RESPONSE_PARTS]);audit.check('v2 两份Parquet完整恢复',r[RESPONSE_PARTS[0]]['Rows']==n and r[RESPONSE_PARTS[1]]['Rows']==n and merged.equals(pa.Table.from_pandas(pd.concat(original,ignore_index=True),preserve_index=False),check_metadata=False))
        boot=DetailWriter(root/DETAIL_NAMES['boot']);boot.write(pd.DataFrame({'x':[1.,np.nan]}));r['boot']=dict(boot.verify(),Part=1,Logical_Dataset='boot');man={'Detail_Files':r,'Logical_Datasets':logical_detail_datasets(r)};verify_detail_manifest(root,man)
        part=root/DETAIL_NAMES['response_part02'];backup=part.with_suffix('.test');part.rename(backup)
        try:verify_detail_manifest(root,man)
        except (ValueError,FileNotFoundError):pass
        else:raise AssertionError('missing partition accepted')
        backup.rename(part);audit.check('v2 拒绝缺失响应分片',True)
        with part.open('ab') as f:f.write(b'x')
        try:verify_detail_manifest(root,man)
        except (ValueError,FileNotFoundError):pass
        else:raise AssertionError('damaged partition accepted')
        audit.check('v2 拒绝损坏响应分片',True)

def main():
    parser=argparse.ArgumentParser(description='09 frozen-model conditional response');parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--overwrite',action='store_true',help='Compatibility flag; full replacement is now the default');parser.add_argument('--self-test',action='store_true',help='Numerical and detail I/O tests, no official results or models');parser.add_argument('--test-detail-format',choices=['csv.gz','parquet'],default='csv.gz');args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout,force=True)
    try:
        if args.self_test:
            a=Audit();self_tests(a,args.test_detail_format);LOG.info('Self-test: %d/%d PASS',len(a.rows),len(a.rows))
        else:run(args.root,args.overwrite)
    except (Exception,KeyboardInterrupt):LOG.exception('09失败；未发布本次SUCCESS');sys.exit(1)
if __name__=='__main__':main()
