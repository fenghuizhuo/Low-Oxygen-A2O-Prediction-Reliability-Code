# -*- coding: utf-8 -*-
"""08: model interpretation and feature-contribution stability (Python 3.8+).
Formal run never fits an estimator. Use only trusted project joblib packages.
v1.1.0: 07 v2 project gate, paired SHAP budget checks, two PI Parquet partitions.
Run: python scripts/08_model_interpretation.py; optional --self-test (Parquet).
SHAP explains the frozen prediction function (not effects of intervention).
PI is paired, within-fold marginal perturbation, not causal importance.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse, hashlib, importlib, json, logging, math, platform, shutil, sys, tempfile, time, warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

VERSION='A2O_08_model_interpretation_v1.1.0'
INTERFACE_VERSION='A2O_model_interpretation_interface_v2'
ROOT=Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR=ROOT/'outputs'/'08_model_interpretation'
WORKBOOK='A2O_模型解释与特征贡献稳定性分析结果.xlsx'
MANIFEST='model_interpretation_manifest.json'
TARGETS=['eff.TP','eff.TN','eff.NH4+-N','eff.COD']
SHORT=dict(zip(TARGETS,['TP','TN','NH4','COD']))
ID,DATE,DAY='样本序号','Date','Calendar_Day'
INF=['Inf.TP','Inf.COD','Inf.NH4+-N','Inf.TN']
OP=['Aerobic_DO','HRT','Anaerobic_Feed_Fraction','Anaerobic_Volume_Fraction','Anoxic_Volume_Fraction']
OPERATING=OP[:3]; STRUCTURE=OP[3:]
MECH=['Anaerobic_HRT','Anoxic_HRT','Aerobic_HRT','C_N_ratio','N_P_ratio','COD_volumetric_load','TN_volumetric_load','NH4_N_volumetric_load','TP_volumetric_load']
DEPS=dict(zip(MECH,[['HRT',OP[3]],['HRT',OP[4]],['HRT',OP[3],OP[4]],['Inf.COD','Inf.TN'],['Inf.TN','Inf.TP'],['Inf.COD','HRT'],['Inf.TN','HRT'],['Inf.NH4+-N','HRT'],['Inf.TP','HRT']]))
BG_SEEDS=[20261629,20268539,20276021,20283623,20291633]
EXPLAIN_SEED=20260620; PERM_SEEDS=[20260621,20260622,20260623]; PI_SEED=20260624
BG_SIZES=[30,60,100]; MAIN_BG=60; MAIN_N=300; CYCLES=[5,10,20]; REPEATS=100; DPI=600
RHO=.80; ZERO=1e-12; MIN_RANK_FOLDS=3; RANK_RHO=.90; DIRECTION_RHO=.10
BUDGET_REL_TOL=.05; BUDGET_GROUP_PP_TOL=3.
PI_KEYS=['Target','Outer_Fold','Model_ID','PI_Type','PI_Key','Perturbation_Mode','Repeat']
PI_PARTS=('pi_part01','pi_part02')
DETAIL_NAMES={'shap':'shap_values_detail.parquet','pi_part01':'permutation_predictions_part01.parquet','pi_part02':'permutation_predictions_part02.parquet'}
LOG=logging.getLogger('A2O.model_interpretation')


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
def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=tol,rtol=tol,equal_nan=True))


class Audit:
    def __init__(self):self.rows=[]
    def check(self,name,ok,detail=''):
        self.rows.append({'Check':name,'Status':'PASS' if bool(ok) else 'FAIL','Detail':str(detail)})
        require(ok,name+': '+str(detail))


def add(rows,key,data,**meta):
    d=data.copy() if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    for k,v in meta.items():d[k]=v
    if len(d):rows[key].append(d)


def collect(rows):return {k:pd.concat(v,ignore_index=True,sort=False) for k,v in rows.items() if v}
def extend(rows,other):
    for k,v in other.items():rows[k].extend(v)


def check_dependencies(fmt):
    pkgs={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','statsmodels':'statsmodels','Pillow':'PIL','shap':'shap'}
    if fmt=='parquet':pkgs['pyarrow']='pyarrow'
    out={'Python':platform.python_version()};bad=[]
    for p,m in pkgs.items():
        try:importlib.import_module(m);out[p]=version(p)
        except Exception as e:bad.append(p+': '+str(e))
    require(not bad,'依赖导入失败（不要盲目升级03/05原环境的numpy/sklearn/xgboost）：\n'+'\n'.join(bad)+'\n当前解释器: '+sys.executable+'\nPython3.8如缺SHAP，先检查已装版本及兼容依赖；可使用SHAP 0.44.1。仅缺pyarrow时可使用 --self-test --detail-format csv.gz 做非正式自检；正式运行必须安装兼容pyarrow。')
    return out


def verify_uncertainty_lineage(root,ctx,audit):
    """07 is a project gate only: no interval model or risk field enters 08."""
    d=root/'outputs'/'07_prediction_uncertainty'
    paths={'Prediction_Uncertainty_Script_SHA256':root/'scripts'/'07_prediction_uncertainty.py','Prediction_Uncertainty_Workbook_SHA256':d/'A2O_预测不确定性与预测区间分析结果.xlsx','Prediction_Uncertainty_Manifest_SHA256':d/'prediction_uncertainty_manifest.json'}
    hashes={k:sha256_file(v) for k,v in paths.items()};m=read_json(paths['Prediction_Uncertainty_Manifest_SHA256'])
    audit.check('07 v2正式接口',m['Interface_Version']=='A2O_prediction_uncertainty_interface_v2' and m['Script_Version']=='A2O_07_prediction_uncertainty_v1.1.0' and m['Config']['Interface_Version']==m['Interface_Version'] and m['Config']['Script_Version']==m['Script_Version'])
    audit.check('07正式完整结果',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Config']['Mode']=='FORMAL' and m['Initial_Fit_Count']==84600 and m['Extra_Seed_Fit_Count']==10800 and m['Test_Interval_Count']==10880 and m['TP_Risk_Interface_Count']==1360 and len(m['Model_Packages'])==20)
    audit.check('07配置及自身指纹',fingerprint(m['Config'])==m['Config_Fingerprint'] and m['Workbook_SHA256']==hashes['Prediction_Uncertainty_Workbook_SHA256'] and m['Fingerprints']['Prediction_Uncertainty_Script_SHA256']==hashes['Prediction_Uncertainty_Script_SHA256'])
    for k,v in ctx['hashes'].items():audit.check('07血缘 '+k,m['Fingerprints'].get(k)==v)
    ctx['paths'].update(paths);ctx['hashes'].update(hashes);ctx['um']=m


def load_project_context(root,audit,versions,verify_models=True):
    root=Path(root).resolve();sys.path.insert(0,str(root/'scripts'))
    ad=importlib.import_module('06_generalization_ad');ab=importlib.import_module('04_ablation_baseline')
    for mod,filename in [(ad,'06_generalization_ad.py'),(ab,'04_ablation_baseline.py')]:
        require(Path(mod.__file__).resolve()==root/'scripts'/filename,'模块路径不一致 '+filename)
    require(ad.INTERFACE_VERSION=='A2O_generalization_ad_interface_v1','06接口不兼容')
    ctx=ad.load_project_context(root,audit);d=root/'outputs'/'06_generalization_ad'
    paths={'Generalization_Script_SHA256':root/'scripts'/'06_generalization_ad.py','Generalization_Workbook_SHA256':d/ad.WORKBOOK,'Generalization_Manifest_SHA256':d/ad.MANIFEST}
    hashes={k:sha256_file(v) for k,v in paths.items()};m=read_json(paths['Generalization_Manifest_SHA256'])
    audit.check('06正式结果',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Config']['Mode']=='FORMAL' and m['Initial_Fit_Count']==152280 and len(m['Model_Packages'])==36)
    audit.check('06配置及自身指纹',fingerprint(m['Config'])==m['Config_Fingerprint'] and m['Workbook_SHA256']==hashes['Generalization_Workbook_SHA256'] and m['Fingerprints']['Generalization_Script_SHA256']==hashes['Generalization_Script_SHA256'])
    for k,v in ctx['hashes'].items():audit.check('06血缘 '+k,m['Fingerprints'].get(k)==v)
    for r in ctx['nm']['Model_Packages']:
        k='Outer_Model_'+SHORT[r['Target']]+'_'+str(r['Outer_Fold']);audit.check('06外层包记录 '+k,m['Fingerprints'].get(k)==r['SHA256'])
    ctx['paths'].update(paths);ctx['hashes'].update(hashes);ctx.update(ad=ad,ab=ab,gm=m)
    verify_uncertainty_lineage(root,ctx,audit)
    ctx['full_dir']=root/'outputs'/'05_model_freeze'
    names=['20_全量拟合预测','31_冻结角色映射','21_训练参考特征','22_EN系数与截距']
    ctx['full_tables']=pd.read_excel(ctx['paths']['Model_Freeze_Workbook_SHA256'],sheet_name=names,engine='openpyxl')
    if verify_models:
        ctx['ad'].verify_outer_files(ctx,audit,versions)
        fm=ctx['fm'];audit.check('05模型包身份',len(fm['Model_Packages'])==4 and {r['Target'] for r in fm['Model_Packages']}==set(TARGETS))
        for k in ['Python','numpy','scipy','scikit-learn','xgboost','joblib']:
            # 05早期清单可能未保存scipy，存在的版本须严格相等；03/05同一原环境。
            for name,man in [('03',ctx['nm']),('05',fm)]:
                if k in man['Dependency_Versions']:audit.check(name+' 模型环境 '+k,versions[k]==man['Dependency_Versions'][k],str((versions[k],man['Dependency_Versions'][k])))
        for r in fm['Model_Packages']:
            p=ctx['full_dir']/r['File'];require(p.is_file(),'缺少05原始模型包：'+str(p));audit.check('05模型文件 '+r['File'],sha256_file(p)==r['SHA256']);key='Full_Model_'+SHORT[r['Target']];ctx['paths'][key]=p;ctx['hashes'][key]=r['SHA256']
    return ctx


# ---------------- model identity and actual feature matrix ----------------
def make_ensemble_predictor(bundle):
    members=bundle['Estimators'];require(len(members) in (1,5),'ML集成成员数错误')
    def predict(x):
        x=np.asarray(x,dtype=float);require(x.ndim==2 and x.shape[1]==len(bundle['Feature_Columns']) and np.isfinite(x).all(),'解释输入错误')
        preds=np.stack([np.asarray(est.predict(x),dtype=float).reshape(-1) for est in members]);p=preds.mean(0)
        require(len(p)==len(x) and np.isfinite(p).all(),'解释预测非有限');return p
    return predict


def verify_prediction_table(ctx,b,frame,q,training,audit):
    q=q.sort_values(DAY).reset_index(drop=True);ad=ctx['ad'];mid=b['Model_ID'];t=b['Target']
    audit.check(mid+' 样本身份',ad.canonical_identity(q.rename(columns={'Sample_ID':ID})).equals(ad.canonical_identity(frame)) and close(q.Observed,frame[t]))
    audit.check(mid+' 模型训练目标',b['Target']==t and set(q.Model_ID)=={mid})
    p=ctx['n'].predict_model_bundle(ctx['pre'],b,frame,training=training)
    diff=float(np.max(np.abs(p-q.Predicted.to_numpy(float))));audit.check(mid+' 正式预测复现',close(p,q.Predicted),diff)
    return p,diff


def build_explanation_reference(ctx,b,train,explain,package,fold,audit):
    pre=ctx['pre'];mid=b['Model_ID'];st=b['Preprocessor_State'];cols=b['Feature_Columns'];t=b['Target'];n=ctx['n']
    audit.check(mid+' 训练身份/白名单',list(map(int,b['Train_Sample_IDs']))==train[ID].astype(int).tolist() and cols==pre.get_feature_columns(t,b['Feature_Group']) and list(map(int,st['train_ids']))==train[ID].astype(int).tolist())
    audit.check(mid+' 随机成员身份',b['Seeds']==(n.SEEDS if b['Algorithm'] in n.STOCHASTIC else [None]) and len(b['Estimators'])==len(b['Seeds']))
    tr=pre.transform_split_data(train,st,training=True)
    if fold==0:
        r=package['Training_Reference_By_Group'][b['Feature_Group']]
        audit.check(mid+' 05参考矩阵',r['Feature_Columns']==cols and list(map(int,r['Sample_IDs']))==train[ID].astype(int).tolist() and close(r['Scaled'],tr['X']) and close(r['Unscaled'],tr['X_unscaled']))
        audit.check(mid+' 05参考状态',close(pre.transform_split_data(r['Reference_Frame'],st,training=False)['X'],r['Scaled']))
        # 与Excel中的独立保存矩阵复核，按样本ID/列顺序严格匹配。
        d=ctx['full_tables']['21_训练参考特征'];d=d[(d.Target==t)&(d.Feature_Group==b['Feature_Group'])]
        for c in cols:
            v=d[d.Feature==c].sort_values(DAY);j=cols.index(c);audit.check(mid+' 05 Excel参考 '+c,v.Sample_ID.astype(int).tolist()==train[ID].astype(int).tolist() and close(v.Scaled,r['Scaled'][:,j]) and close(v.Unscaled,r['Unscaled'][:,j]))
        x=pd.DataFrame(r['Scaled'],columns=cols);raw=pd.DataFrame(r['Unscaled'],columns=cols);tr_x=x.copy();tr_raw=raw.copy()
        ref_frame=r['Reference_Frame'].reset_index(drop=True).copy()
    else:
        v=pre.transform_split_data(explain,st);tr_x=tr['X'].reset_index(drop=True);tr_raw=tr['X_unscaled'].reset_index(drop=True);x=v['X'].reset_index(drop=True);raw=v['X_unscaled'].reset_index(drop=True)
        ref_frame=explain.reset_index(drop=True).copy()
        for c in pre.RAW_INPUTS:
            if c in raw:ref_frame[c]=raw[c].to_numpy(float)
        audit.check(mid+' 测试已插补参考复现',close(pre.transform_split_data(ref_frame,st)['X'],x))
    audit.check(mid+' 输入标准化复算',close(st['scaler'].transform(raw),x) and close(st['scaler'].transform(tr_raw),tr_x))
    predictor=make_ensemble_predictor(b);audit.check(mid+' 统一接口',close(predictor(x),n.predict_model_bundle(pre,b,explain,training=fold==0)))
    if fold:
        w=next(w for w in ctx['outer_windows'] if int(w['Fold'])==fold);train_bounds=(int(w['Train_Start']),int(w['Train_End']));explain_bounds=(int(w['Test_Start']),int(w['Test_End']))
    else:train_bounds=explain_bounds=(1,int(ctx['days']))
    return {'train':train.reset_index(drop=True),'explain':explain.reset_index(drop=True),'train_x':tr_x,'train_raw':tr_raw,'x':x,'raw':raw,'reference_frame':ref_frame,'predict':predictor,'original':predictor(x),'train_bounds':train_bounds,'explain_bounds':explain_bounds}


def model_identity_fields(b,fold,train,ex):
    def sample_hash(f):
        return fingerprint([[int(i),int(day),str(pd.Timestamp(date).date())] for i,day,date in zip(f[ID],f[DAY],f[DATE])])
    return {'Stream_ID':'Full_Data_Frozen' if fold==0 else 'Outer_Regression','Training_Sample_Hash':sample_hash(train),'Explanation_Population_Hash':sample_hash(ex),'Feature_Order_Hash':fingerprint(list(b.get('Feature_Columns',[])))}


def attach_model_identities(tables,audit):
    fields=['Stream_ID','Training_Sample_Hash','Explanation_Population_Hash','Feature_Order_Hash']
    ids=tables['reproduction'][['Model_ID']+fields].drop_duplicates()
    audit.check('模型流身份唯一',ids.Model_ID.is_unique)
    for k,d in list(tables.items()):
        if 'Model_ID' not in d or not len(d):continue
        # Reproduction maps all frozen models, including historical baseline bundles.
        missing=[f for f in fields if f not in d]
        if missing:tables[k]=d.merge(ids[['Model_ID']+missing],on='Model_ID',how='left',validate='many_to_one')
        q=tables[k];audit.check(k+' 模型流身份完整',q[fields].notna().all().all() and all(q[f].eq(q.Model_ID.map(ids.set_index('Model_ID')[f])).all() for f in fields))


def interpretation_roles(package,t,fold):
    mp=package['Role_Mapping'];models=package['Models'];r={'Best_Raw_ML':mp['Best_Raw_ML']}
    if fold:
        fixed='SVR' if t in TARGETS[:2] else 'ElasticNet';ids=[mid for mid,b in models.items() if b['Feature_Group']=='F2' and b['Algorithm']==fixed];require(len(ids)==1,'固定F2模型缺失/重复');r['Fixed_F2']=ids[0]
    if models[mp['Best_ML']]['Feature_Group']=='H-only':r['Best_ML_H_only']=mp['Best_ML']
    return r


# ---------------- SHAP exact finite-background semantics ----------------
def stratified_sample_indices(frame,target,n,seed,calendar_bounds=None):
    """Proportional largest remainder allocation; no replacement, no forced empty strata.
    Time tertiles of calendar span, concentration tertiles of observed values.
    """
    n=min(int(n),len(frame));require(n>0,'抽样空集');y=frame[target].to_numpy(float);day=frame[DAY].to_numpy(int);require(np.isfinite(y).all(),'分层目标非有限')
    start,end=calendar_bounds or (int(day.min()),int(day.max()));require(start<=day.min() and end>=day.max(),'分层日期越界')
    q=np.quantile(y,[1/3,2/3]);tb=np.minimum(2,((day-start)*3)//(end-start+1));yb=np.searchsorted(q,y,side='left');layers=3*tb+yb
    sizes=np.bincount(layers,minlength=9);ideal=n*sizes/len(frame);quota=np.floor(ideal).astype(int)
    for k in sorted(range(9),key=lambda j:(-(ideal[j]-quota[j]),j)):
        if quota.sum()==n:break
        if quota[k]<sizes[k]:quota[k]+=1
    require(quota.sum()==n and (quota<=sizes).all(),'分层名额错误')
    rng=np.random.default_rng(seed);idx=np.sort(np.concatenate([rng.choice(np.flatnonzero(layers==k),size=quota[k],replace=False) for k in range(9) if quota[k]]))
    require(len(idx)==n and len(np.unique(idx))==n,'分层抽样重复');return idx,layers


def calculate_linear_shap(bundle,bg,x):
    beta=np.asarray(bundle['Estimators'][0].coef_,float);predict=make_ensemble_predictor(bundle);return (x-bg.mean(0))*beta,float(predict(bg).mean())


def calculate_tree_shap(bundle,bg,x):
    import shap
    # Interventional, explicit finite background. A masker must not subsample background.
    bg=np.asarray(bg,float);vals=[];bases=[]
    for est in bundle['Estimators']:
        e=shap.TreeExplainer(est,data=bg,feature_perturbation='interventional',model_output='raw')
        require(e.data is not None and len(e.data)==len(bg) and close(e.data,bg),'Tree SHAP背景被改变')
        v=np.asarray(e.shap_values(x,check_additivity=False),float)
        if v.ndim==3 and v.shape[-1]==1:v=v[:,:,0]
        base=np.asarray(e.expected_value,float).reshape(-1);require(v.shape==x.shape and len(base)==1,'Tree SHAP返回形状错误')
        vals.append(v);bases.append(base[0])
    return np.mean(np.stack(vals),axis=0),float(np.mean(bases))


def calculate_permutation_shap(predict,bg,x,cycles,seed,jobs=1):
    """Finite-background marginal Shapley approximation: antithetic permutation paths.
    One forward and one reverse permutation per cycle, using the SAME background.
    Cache empty/full coalition outputs; max_evals=cycles*(2p+1) is path budget,
    not number of estimator calls. Shared seeded paths across rows allow exact
    paired sample-size comparison; batch blocks constrain peak memory.
    """
    bg=np.asarray(bg,float);x=np.asarray(x,float);p=x.shape[1];m=len(bg);require(p>0 and m>0 and len(x)>0,'SHAP空输入')
    rng=np.random.default_rng(seed);orders=[rng.permutation(p) for _ in range(cycles)];base=float(predict(bg).mean());full=predict(x)
    def work(start,end):
        v=x[start:end];n=len(v);out=np.zeros_like(v,dtype=float)
        # Per path evaluate interior coalitions in one bounded batch. Endpoints exact.
        for order in orders:
            for seq in (order,order[::-1]):
                a=np.broadcast_to(bg,(n,m,p)).copy();states=[]
                for j in seq[:-1]:
                    a[:,:,j]=v[:,j,None];states.append(a.copy())
                if states:
                    pred=predict(np.stack(states).reshape(-1,p)).reshape(p-1,n,m).mean(2)
                    path=np.vstack([np.full(n,base),pred,full[start:end]])
                else:path=np.vstack([np.full(n,base),full[start:end]])
                out[:,seq]+=np.diff(path,axis=0).T
        return out/(2*cycles)
    # Bound per-worker stacked arrays (about 2*8*p*p*m doubles per chunk at most).
    batch=max(1,min(8,200000//max(1,p*p*m)))
    blocks=[(i,min(i+batch,len(x))) for i in range(0,len(x),batch)]
    if jobs==1:parts=[work(a,b) for a,b in blocks]
    else:parts=Parallel(n_jobs=jobs,prefer='threads',batch_size=1)(delayed(work)(a,b) for a,b in blocks)
    return np.concatenate(parts),base


def calc_shap(bundle,predict,bg,x,method,cycles,seed,jobs):
    bg=np.asarray(bg,float);x=np.asarray(x,float)
    if method=='Linear_SHAP':v,base=calculate_linear_shap(bundle,bg,x)
    elif method=='Tree_SHAP':v,base=calculate_tree_shap(bundle,bg,x)
    else:v,base=calculate_permutation_shap(predict,bg,x,cycles,seed,jobs)
    p=predict(x);err=np.abs(base+v.sum(1)-p);base_err=abs(base-predict(bg).mean());tol=2e-5 if method=='Tree_SHAP' else 1e-9
    require(v.shape==x.shape and np.isfinite(v).all() and np.isfinite(base) and (err<=tol*(1+np.abs(p))).all() and base_err<=tol*(1+abs(base)),f'{method} 加和或背景基值失败 max={err.max()} base={base_err}')
    return v,base,p,float(err.max()),float(base_err)


def feature_categories(cols,t):
    hist=[t+'_lag1',t+'_lag2',t+'_roll3'];groups={'Influent':INF,'Operation_Structure':OP,'History':hist,'Mechanism':MECH,'Operating':OPERATING,'Reactor_Structure':STRUCTURE}
    return {g:[c for c in v if c in cols] for g,v in groups.items()}


def safe_rho(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or np.ptp(x)<=ZERO or np.ptp(y)<=ZERO:return np.nan
    return float(spearmanr(x,y).statistic)


def direction(x,v):
    rho=safe_rho(x,v)
    if not np.isfinite(rho):return rho,'NE'
    # descriptive monotonicity flag using ordered quantile-bin medians, not a test.
    edges=np.unique(np.quantile(x,[0,.2,.4,.6,.8,1]));groups=np.searchsorted(edges[1:-1],x,side='right');med=np.array([np.median(v[groups==k]) for k in np.unique(groups)])
    dif=np.diff(med);tol=max(ZERO,.05*np.ptp(med)) if len(med) else ZERO
    if (dif>tol).any() and (dif<-tol).any():return rho,'Nonmonotone_or_mixed'
    return rho,'Positive' if rho>=DIRECTION_RHO else ('Negative' if rho<=-DIRECTION_RHO else 'Weak')


def summarize_shap_importance(v,raw,cols,t):
    v=np.asarray(v,float);raw=np.asarray(raw,float);imp=np.mean(np.abs(v),axis=0);ranks=pd.Series(imp).rank(ascending=False,method='average').to_numpy();nz=np.flatnonzero(imp>ZERO);top=set(sorted(nz,key=lambda j:(-imp[j],cols[j]))[:5]);total=imp.sum();feature=[]
    for j,c in enumerate(cols):
        rho,d=direction(raw[:,j],v[:,j]);feature.append({'Feature':c,'Mean_Abs_SHAP':imp[j],'Mean_SHAP':v[:,j].mean(),'Median_SHAP':np.median(v[:,j]),'SHAP_P5':np.quantile(v[:,j],.05),'SHAP_P95':np.quantile(v[:,j],.95),'Positive_Fraction':(v[:,j]>0).mean(),'Negative_Fraction':(v[:,j]<0).mean(),'Exact_Zero_Fraction':(v[:,j]==0).mean(),'Rank':ranks[j],'Top5':j in top,'Nonzero_Importance':bool(imp[j]>ZERO),'Spearman_Rho':rho,'Direction_Status':d})
    groups=[]
    for g,members in feature_categories(cols,t).items():
        s=sum(imp[cols.index(c)] for c in members);groups.append({'Information_Group':g,'Members_JSON':jsonstr(members),'Feature_N':len(members),'Abs_SHAP_Total':s if members else np.nan,'Contribution_pct':100*s/total if members and total>ZERO else np.nan,'Per_Feature_Abs_SHAP':s/len(members) if members else np.nan,'Status':'Present' if members else 'Not_in_model'})
    return pd.DataFrame(feature),pd.DataFrame(groups)


def compare_importance(a,b):
    q=a.merge(b,on='Feature',suffixes=('_A','_B'));q=q[(q.Mean_Abs_SHAP_A>ZERO)|(q.Mean_Abs_SHAP_B>ZERO)];n=len(q)
    if not n:return {'Common_N':0,'Rank_Spearman':np.nan,'Top5_Overlap':0,'Top5_N':0,'Top5_Fraction':np.nan,'Direction_Comparable_N':0,'Direction_Agreement':np.nan,'Stable':False}
    va=q.Mean_Abs_SHAP_A.to_numpy();vb=q.Mean_Abs_SHAP_B.to_numpy();rho=safe_rho(va,vb)
    if not np.isfinite(rho) and close(va,vb):rho=1.
    def top(col):return set(q[q[col]>ZERO].sort_values([col,'Feature'],ascending=[False,True]).Feature.head(5))
    aa,bb=top('Mean_Abs_SHAP_A'),top('Mean_Abs_SHAP_B');den=max(len(aa),len(bb));overlap=len(aa&bb);important=q[q.Feature.isin(aa|bb|set(OP[:2]))];dd=important[important.Direction_Status_A.isin(['Positive','Negative']) & important.Direction_Status_B.isin(['Positive','Negative'])];agree=float((dd.Direction_Status_A==dd.Direction_Status_B).mean()) if len(dd) else np.nan
    # A direction appearing only in one run is uncertainty, not sign agreement.
    direction_changed=bool(((important.Direction_Status_A!=important.Direction_Status_B)&(important.Direction_Status_A.isin(['Positive','Negative'])|important.Direction_Status_B.isin(['Positive','Negative']))).any())
    return {'Common_N':n,'Rank_Spearman':rho,'Top5_Overlap':overlap,'Top5_N':den,'Top5_Fraction':overlap/den if den else np.nan,'Direction_Comparable_N':len(dd),'Direction_Agreement':agree,'Stable':bool(np.isfinite(rho) and rho>=RANK_RHO and overlap>=math.ceil(.8*den) and not direction_changed)}


def approximation_comparison(a,b,va,vb,cols,target):
    """Paired identical rows/background; global convergence diagnostics, not proof of exact SHAP.
    Rank/direction criterion retained; scale and group-share tolerances apply to both comparisons.
    """
    require(a.Feature.tolist()==b.Feature.tolist()==list(cols),'SHAP预算特征顺序错误')
    va=np.asarray(va,float);vb=np.asarray(vb,float)
    require(va.shape==vb.shape and va.ndim==2 and va.shape[1]==len(cols) and np.isfinite(va).all() and np.isfinite(vb).all(),'SHAP预算比较输入错误')
    r=compare_importance(a,b);ia=a.Mean_Abs_SHAP.to_numpy(float);ib=b.Mean_Abs_SHAP.to_numpy(float);sa=float(ia.sum());sb=float(ib.sum())
    relative=float(np.abs(ib-ia).sum()/max(sb,ZERO));local=float(np.abs(vb-va).mean());local_relative=float(np.abs(vb-va).sum()/max(np.abs(vb).sum(),ZERO))
    shares=[]
    if sa>ZERO and sb>ZERO:
        cats=feature_categories(cols,target)
        for g in ('Influent','Operation_Structure','History','Mechanism'):
            ix=[cols.index(c) for c in cats[g]];shares.append(abs(100*ia[ix].sum()/sa-100*ib[ix].sum()/sb))
    group_pp=max(shares) if shares else np.nan
    evaluable=bool(sa>ZERO and sb>ZERO and np.isfinite(r['Rank_Spearman']))
    stable=bool(evaluable and r['Stable'] and relative<=BUDGET_REL_TOL and group_pp<=BUDGET_GROUP_PP_TOL)
    return {**r,'Rank_Direction_Stable':r['Stable'],'Importance_Relative_Difference':relative,'Max_Group_Share_Difference_pp':group_pp,'Local_Mean_Abs_Difference':local,'Local_Relative_Difference':local_relative,'Comparison_Evaluable':evaluable,'Comparison_Status':'Stable' if stable else ('Unstable' if evaluable else 'Not_evaluable'),'Stable':stable}


def budget_selection(seed_pass,adjacent_pass,has_previous):
    return bool(has_previous and seed_pass and adjacent_pass)


class DetailWriter:
    """Bounded-memory output shards. Parquet default; gzip CSV explicit fallback."""
    def __init__(self,path,fmt):self.path=Path(path);self.fmt=fmt;self.writer=None;self.n=0;self.cols=None
    def write(self,d):
        if not len(d):return
        if self.cols is None:self.cols=list(d.columns)
        require(self.cols==list(d.columns),'原始明细字段变化')
        if self.fmt=='parquet':
            import pyarrow as pa, pyarrow.parquet as pq
            a=pa.Table.from_pandas(d,preserve_index=False)
            if self.writer is None:self.writer=pq.ParquetWriter(str(self.path),a.schema,compression='snappy')
            self.writer.write_table(a.cast(self.writer.schema))
        else:d.to_csv(self.path,index=False,mode='a' if self.n else 'w',header=not self.n,compression='gzip',encoding='utf-8',float_format='%.17g')
        self.n+=len(d)
    def close(self):
        if self.writer is not None:self.writer.close();self.writer=None


def write_shap_detail(writer,meta,exp,idx,cols,raw,z,v,base,p):
    f=exp.iloc[idx];n=len(idx);k=len(cols)
    d=pd.DataFrame({**meta,'Sample_ID':np.repeat(f[ID].to_numpy(np.int64),k),'Calendar_Day':np.repeat(f[DAY].to_numpy(np.int64),k),'Date':np.repeat(pd.to_datetime(f[DATE]).dt.strftime('%Y-%m-%d').to_numpy(),k),'Feature':np.tile(cols,n),'Feature_Index':np.tile(np.arange(1,k+1,dtype=np.int64),n),'Feature_Unscaled':raw.reshape(-1),'Feature_Scaled':z.reshape(-1),'SHAP':v.reshape(-1),'Base_Value':float(base),'Predicted':np.repeat(p,k),'Observed':np.repeat(f[meta['Target']].to_numpy(float),k)})
    writer.write(d)


def evaluate_shap_model(b,ref,meta,rows,writer,audit,jobs,quick=False,force_method=None):
    t=meta['Target'];fold=meta['Outer_Fold'];cols=b['Feature_Columns'];tr=ref['train'];ex=ref['explain'];z=ref['x'].to_numpy(float);raw=ref['raw'].to_numpy(float);train_z=ref['train_x'].to_numpy(float);predict=ref['predict'];p=len(cols)
    main_n=12 if quick else MAIN_N;main_idx,ex_layers=stratified_sample_indices(ex,t,main_n if not fold else len(ex),EXPLAIN_SEED,ref.get('explain_bounds'))
    all_idx=np.arange(len(ex));main_size=6 if quick else MAIN_BG;bg_sizes=[4,6,8] if quick else BG_SIZES;bg_seeds=BG_SEEDS[:2] if quick else BG_SEEDS;outer_seeds=BG_SEEDS[:2] if quick else BG_SEEDS[:3];budget=[1,2] if quick else CYCLES
    method=force_method or ('Linear_SHAP' if b['Algorithm']=='ElasticNet' else ('Tree_SHAP' if b['Algorithm'] in ['RandomForest','XGBoost'] else 'Permutation_SHAP'))
    counter=0;cache={};main_data=None
    def record(kind,size,bseed,eseed,cycles,idx,result,bgidx,bglayers,source='Direct',primary=False):
        nonlocal counter,main_data
        v,base,pred,err,berr=result;counter+=1;eid=meta['Model_ID']+'__E%03d'%counter
        m={**meta,'Experiment_ID':eid,'Experiment_Type':kind,'SHAP_Method':method,'Background_Size':int(len(bgidx)),'Background_Requested':int(size),'Background_Seed':int(bseed),'Explanation_Seed':int(eseed),'Cycles':int(cycles if method=='Permutation_SHAP' else 0),'Max_Evals':int(cycles*(2*p+1) if method=='Permutation_SHAP' else 0),'Explain_N':int(len(idx)),'Primary':bool(primary),'Computation_Source':source}
        audit.check(eid+' 加和复现',close(base+v.sum(1),pred,2e-5 if method=='Tree_SHAP' else 1e-9),err)
        add(rows,'experiments',[{**m,'Base_Value':base,'Additivity_Max_Abs_Diff':err,'Background_Base_Diff':berr,'Background_Time_Bounds_JSON':jsonstr(list(ref['train_bounds'])),'Explain_Time_Bounds_JSON':jsonstr(list(ref['explain_bounds'])),'Background_Conc_Tertiles_JSON':jsonstr(np.quantile(tr[t],[1/3,2/3]).tolist()),'Explain_Conc_Tertiles_JSON':jsonstr(np.quantile(ex[t],[1/3,2/3]).tolist())}]);
        add(rows,'background',pd.DataFrame({'Sample_ID':tr.iloc[bgidx][ID].to_numpy(np.int64),'Calendar_Day':tr.iloc[bgidx][DAY].to_numpy(np.int64),'Date':pd.to_datetime(tr.iloc[bgidx][DATE]).dt.strftime('%Y-%m-%d').to_numpy(),'Stratum':bglayers[bgidx]}),Experiment_ID=eid,Model_ID=meta['Model_ID'],Target=t,Outer_Fold=fold)
        add(rows,'explain_samples',pd.DataFrame({'Sample_ID':ex.iloc[idx][ID].to_numpy(np.int64),'Calendar_Day':ex.iloc[idx][DAY].to_numpy(np.int64),'Date':pd.to_datetime(ex.iloc[idx][DATE]).dt.strftime('%Y-%m-%d').to_numpy(),'Stratum':ex_layers[idx]}),Experiment_ID=eid,Model_ID=meta['Model_ID'],Target=t,Outer_Fold=fold)
        imp,grp=summarize_shap_importance(v,raw[idx],cols,t);add(rows,'shap_importance',imp,**m);add(rows,'shap_groups',grp,**m)
        write_shap_detail(writer,m,ex,idx,cols,raw[idx],z[idx],v,base,pred)
        if primary:main_data=pd.DataFrame({'Target':t,'Model_ID':meta['Model_ID'],'Outer_Fold':fold,'Feature':np.tile(cols,len(idx)),'Feature_Value':raw[idx].reshape(-1),'SHAP':v.reshape(-1),'Sample_ID':np.repeat(ex.iloc[idx][ID].to_numpy(np.int64),p)})
        return eid,imp
    def compute(size,bseed,eseed,cycles,idx):
        bi,bl=stratified_sample_indices(tr,t,size,bseed,ref.get('train_bounds'));result=calc_shap(b,predict,train_z[bi],z[idx],method,cycles,eseed,jobs);return result,bi,bl
    chosen=0;stable=True;seed_stable=None;adjacent_stable=None;seed_evaluable=None;adjacent_evaluable=None;previous=None;previous_cycle=None
    if method=='Permutation_SHAP':
        stable=False
        for cy in budget:
            current={}
            for seed in PERM_SEEDS:
                result,bi,bl=compute(main_size,BG_SEEDS[0],seed,cy,main_idx);eid,imp=record('Approximation',main_size,BG_SEEDS[0],seed,cy,main_idx,result,bi,bl)
                current[seed]=(eid,imp,result[0],bi.copy());cache[(cy,seed)]=(result,bi,bl)
            seed_checks=[];adjacent_checks=[]
            def compare(kind,ca,cb,sa,sb,a,b):
                ida,ia,va,ba=a;idb,ib,vb,bb=b
                require(np.array_equal(ba,bb),'SHAP预算背景身份不一致')
                r=approximation_comparison(ia,ib,va,vb,cols,t)
                add(rows,'approximation',[{**meta,'Comparison_Type':kind,'Cycles':cb,'Cycles_A':ca,'Cycles_B':cb,'Seed_A':sa,'Seed_B':sb,'Max_Evals':cb*(2*p+1),'Experiment_A':ida,'Experiment_B':idb,**r}]);return r
            for sa,sb in combinations(PERM_SEEDS,2):seed_checks.append(compare('Within_budget_seeds',cy,cy,sa,sb,current[sa],current[sb]))
            if previous is not None:
                for seed in PERM_SEEDS:adjacent_checks.append(compare('Adjacent_budget_same_seed',previous_cycle,cy,seed,seed,previous[seed],current[seed]))
            seed_stable=all(r['Stable'] for r in seed_checks);seed_evaluable=all(r['Comparison_Evaluable'] for r in seed_checks)
            adjacent_stable=all(r['Stable'] for r in adjacent_checks) if adjacent_checks else None
            adjacent_evaluable=all(r['Comparison_Evaluable'] for r in adjacent_checks) if adjacent_checks else None
            chosen=cy;stable=budget_selection(seed_stable,adjacent_stable,previous is not None)
            previous=current;previous_cycle=cy
            if stable:break
        audit.check(meta['Model_ID']+' 双重预算锁定',chosen in budget[1:] and (stable or chosen==budget[-1]))
        if not stable:add(rows,'warnings',[{**meta,'Stage':'SHAP_approximation','Message':'Maximum budget reached without both seed and adjacent-budget convergence criteria; retain results, interpret cautiously'}])
    # Full main sensitivity: fixed 300. At bg60 compute all once, then select same rows;
    # this is exact pairing, no new draws for the main subset.
    if fold==0:
        for size in bg_sizes:
            for bseed in bg_seeds:
                if size==main_size:
                    result,bi,bl=compute(size,bseed,PERM_SEEDS[0],chosen,all_idx)
                    v,base,pred,err,berr=result;sub=(v[main_idx],base,pred[main_idx],float(np.max(np.abs(base+v[main_idx].sum(1)-pred[main_idx]))),berr)
                    e1,a=record('Background',size,bseed,PERM_SEEDS[0],chosen,main_idx,sub,bi,bl,'Subset_of_full_same_paths',primary=bseed==BG_SEEDS[0]);e2,bb=record('All_samples',size,bseed,PERM_SEEDS[0],chosen,all_idx,result,bi,bl)
                    add(rows,'sample_sensitivity',[{**meta,'Background_Seed':bseed,'Main_Experiment':e1,'All_Experiment':e2,'Main_N':len(main_idx),'All_N':len(all_idx),**compare_importance(a,bb)}]);q=a[['Feature','Mean_Abs_SHAP','Rank','Direction_Status']].merge(bb[['Feature','Mean_Abs_SHAP','Rank','Direction_Status']],on='Feature',suffixes=('_300','_All'));add(rows,'sample_feature_delta',q,**meta,Background_Seed=bseed)
                else:
                    result,bi,bl=compute(size,bseed,PERM_SEEDS[0],chosen,main_idx);record('Background',size,bseed,PERM_SEEDS[0],chosen,main_idx,result,bi,bl)
    else:
        for bseed in outer_seeds:
            if method=='Permutation_SHAP' and bseed==BG_SEEDS[0]:result,bi,bl=cache[(chosen,PERM_SEEDS[0])];source='Reuse_approximation_same_seed'
            else:result,bi,bl=compute(main_size,bseed,PERM_SEEDS[0],chosen,main_idx);source='Direct'
            record('Outer_test',main_size,bseed,PERM_SEEDS[0],chosen,main_idx,result,bi,bl,source,primary=bseed==BG_SEEDS[0])
    add(rows,'budget',[{**meta,'SHAP_Method':method,'Selected_Cycles':chosen,'Selected_Max_Evals':chosen*(2*p+1),'Seed_Stable':seed_stable,'Adjacent_Budget_Stable':adjacent_stable,'Seed_Comparison_Evaluable':seed_evaluable,'Adjacent_Comparison_Evaluable':adjacent_evaluable,'Approximation_Stable':stable if method=='Permutation_SHAP' else None,'Stability_Status':('Stable' if stable else ('Not_evaluable' if not (seed_evaluable and adjacent_evaluable) else 'Unstable')) if method=='Permutation_SHAP' else 'Exact_or_tree_algorithm'}])
    if main_data is not None:add(rows,'plot_data',main_data)

# ---------------- paired within-fold PI ----------------
def build_correlated_groups(train_raw,cols):
    """Separate statistical edges and deterministic formula edges, then connected components."""
    corr=train_raw[cols].corr(method='spearman');edges=[];links={c:set() for c in cols}
    def edge(a,b,reason,rho):
        links[a].add(b);links[b].add(a);edges.append({'Feature_A':a,'Feature_B':b,'Reason':reason,'Spearman_Rho':rho})
    for a,b in combinations(cols,2):
        rho=corr.loc[a,b]
        if np.isfinite(rho) and abs(rho)>=RHO:edge(a,b,'Spearman_abs_ge_0.80',float(rho))
    for a in cols:
        for b in DEPS.get(a,[]):
            if b in links:edge(a,b,'Deterministic_formula',float(corr.loc[a,b]))
    seen=set();groups=[]
    for c in cols:
        if c in seen:continue
        queue=[c];comp=set()
        while queue:
            x=queue.pop()
            if x in comp:continue
            comp.add(x);queue.extend(links[x]-comp)
        seen|=comp
        if len(comp)>1:groups.append(sorted(comp))
    return groups,edges,corr


def pi_specs(cols,t,components):
    cats=feature_categories(cols,t);specs=[]
    def new(kind,key,members,mode,origin=None):
        members=sorted(set(members));
        if not members:return
        specs.append({'PI_Type':kind,'PI_Key':key,'Members':members,'Perturbation_Mode':mode,'Source_Components':origin or members})
    primary=[c for c in cols if c not in MECH]
    for c in primary:new('Raw_Single',c,[c],'Raw_Recompute')
    for name in ['Influent','Operation_Structure','History','Operating','Reactor_Structure']:new('Information_Group',name,cats[name],'Raw_Recompute')
    if cats['Mechanism']:
        # Direct column perturbations deliberately separate from primary raw information tests.
        for c in cols:new('Direct_Column',c,[c],'Direct_Column')
        new('Direct_Group','Mechanism',cats['Mechanism'],'Direct_Column')
    for comp in components:
        raw=sorted(set(c for a in comp for c in DEPS.get(a,[a]) if c in primary))
        new('Correlated_Group','Corr:'+'|'.join(raw),raw,'Raw_Recompute',comp)
    # Identical projected correlated groups can arise; merge their explicit provenance.
    unique={}
    for s in specs:
        k=(s['PI_Type'],s['PI_Key'],s['Perturbation_Mode'])
        if k in unique:unique[k]['Source_Components']=sorted(set(unique[k]['Source_Components']+s['Source_Components']))
        else:unique[k]=s
    return list(unique.values())


def perm_indices(n,fold,repeat):
    # Shared across targets/model roles/specifications with same fold/sample order.
    return np.random.default_rng(np.random.SeedSequence([PI_SEED,int(fold),int(repeat)])).permutation(n)


def loss_totals(y,p):
    e=np.asarray(p,float)-np.asarray(y,float);return float(np.dot(e,e)),float(np.abs(e).sum())


def loss_metrics(sse,sae,n,sst):
    return {'RMSE':math.sqrt(max(0.,sse/n)) if n else np.nan,'MAE':sae/n if n else np.nan,'R2':1-sse/sst if sst>ZERO and n>1 else np.nan}


def perturb_raw(pre,b,ref,members,ix):
    frame=ref['reference_frame'].copy()
    for c in members:frame[c]=frame[c].to_numpy()[ix]
    if b['Feature_Group']!='H-only':
        # Inference on already-imputed reference state: never fit a new scaler or imputer.
        require(pre.valid_operation(frame).all(),'PI扰动违反物理边界')
        if b['Feature_Group'] in ['F1','F3']:frame=pre.construct_mechanism_features(frame)
    # Direct frozen transform is equivalent to 02 inference on this complete state.
    # The first repeat of every specification is checked independently with the public API.
    x=frame[b['Feature_Columns']].astype(float);require(np.isfinite(x.to_numpy()).all(),'PI输入非有限');z=b['Preprocessor_State']['scaler'].transform(x);require(np.isfinite(z).all(),'PI标准化非有限')
    return z,frame


def evaluate_permutation_importance(ctx,b,ref,meta,rows,writer,audit,repeats=REPEATS):
    cols=b['Feature_Columns'];t=meta['Target'];fold=meta['Outer_Fold'];ex=ref['explain'];y=ex[t].to_numpy(float);n=len(y);p0=ref['original'];sse0,sae0=loss_totals(y,p0);sst=float(np.sum((y-y.mean())**2));base=loss_metrics(sse0,sae0,n,sst)
    groups,edges,corr=build_correlated_groups(ref['train_raw'],cols)
    add(rows,'correlation_edges',edges,**meta);add(rows,'correlation_matrix',corr.rename_axis('Feature_A').reset_index().melt(id_vars='Feature_A',var_name='Feature_B',value_name='Spearman_Rho'),**meta)
    for comp in groups:add(rows,'correlation_groups',[{**meta,'Members_JSON':jsonstr(comp),'Raw_Projection_JSON':jsonstr(sorted(set(c for a in comp for c in DEPS.get(a,[a]) if c in cols and c not in MECH)))}])
    specs=pi_specs(cols,t,groups);z0=ref['x'].to_numpy(float);raw=ref['raw'];ad=ctx['ad'];op_state=ad.fit_operation_ad(ref['train']);op0=ad.evaluate_operation_ad(ref['reference_frame'],op_state).Support_P95.to_numpy(str)
    ids=ex[ID].to_numpy(np.int64);days=ex[DAY].to_numpy(np.int64);dates=pd.to_datetime(ex[DATE]).dt.strftime('%Y-%m-%d').to_numpy()
    for s in specs:
        key=s['PI_Key'];members=s['Members'];kind=s['PI_Type'];mode=s['Perturbation_Mode'];m={**meta,'PI_Type':kind,'PI_Key':key,'Perturbation_Mode':mode,'Members_JSON':jsonstr(members),'Source_Components_JSON':jsonstr(s['Source_Components'])}
        a=raw[members].to_numpy(float);unique=int(len(np.unique(a,axis=0)));vary=unique>1;status='Evaluable' if vary else 'NE_Constant';add(rows,'pi_evaluable',[{**m,'Unique_Tuples':unique,'Status':status,'N':n,'Evaluable_N':n if vary else 0,'Original_SSE':sse0,'Original_SAE':sae0,'Sum_Y':float(y.sum()),'Sum_Y2':float(y@y),'Original_RMSE':base['RMSE'],'Original_MAE':base['MAE'],'Original_R2':base['R2']}])
        if not vary:continue
        # Chunk repeats, transform with frozen preprocessor before a single predict batch.
        for start in range(1,repeats+1,10):
            zs=[];indices=[];opstats=[];changed=[]
            for r in range(start,min(start+10,repeats+1)):
                ix=perm_indices(n,fold,r);audit_needed=(r==1)
                if audit_needed:audit.check(meta['Model_ID']+' '+kind+' '+key+' 置换索引',np.array_equal(np.sort(ix),np.arange(n)))
                if mode=='Raw_Recompute':
                    zz,frame=perturb_raw(ctx['pre'],b,ref,members,ix)
                    ops=ad.evaluate_operation_ad(frame,op_state).Support_P95.to_numpy(str) if set(members)&set(OP) else op0
                    if audit_needed:
                        for c in members:audit.check(meta['Model_ID']+' '+key+' '+c+' 联合索引',close(frame[c],ref['reference_frame'][c].to_numpy()[ix]))
                        audit.check(meta['Model_ID']+' '+key+' 02推理等价',close(zz,ctx['pre'].transform_split_data(frame,b['Preprocessor_State'])['X']) and close(frame[t],y))
                        if b['Feature_Group'] in ['F1','F3']:
                            derived=ctx['pre'].construct_mechanism_features(frame);audit.check(meta['Model_ID']+' '+key+' 机理重算',close(derived[cols],frame[cols]) and close(b['Preprocessor_State']['scaler'].transform(derived[cols]),zz))
                else:
                    zz=z0.copy();ci=[cols.index(c) for c in members];zz[:,ci]=z0[ix][:,ci];ops=np.full(n,'Not_applicable_direct_column')
                zs.append(zz);indices.append(ix);opstats.append(ops);changed.append(np.any(a!=a[ix],axis=1))
            pred=ref['predict'](np.concatenate(zs)).reshape(len(zs),n)
            details=[];repeat_rows=[]
            for off,(pp,ix,ops,ch) in enumerate(zip(pred,indices,opstats,changed)):
                r=start+off;sse,sae=loss_totals(y,pp);met=loss_metrics(sse,sae,n,sst)
                repeat_rows.append({**m,'Repeat':r,'Status':'Evaluable','N':n,'Original_SSE':sse0,'Original_SAE':sae0,'Permuted_SSE':sse,'Permuted_SAE':sae,'Original_RMSE':base['RMSE'],'Permuted_RMSE':met['RMSE'],'Delta_RMSE':met['RMSE']-base['RMSE'],'Delta_MAE':met['MAE']-base['MAE'],'Delta_R2':base['R2']-met['R2'],'Changed_N':int(ch.sum()),'Operation_Low_Support_N':int((ops=='Low').sum()) if mode=='Raw_Recompute' else np.nan})
                details.append(pd.DataFrame({**m,'Repeat':int(r),'Sample_ID':ids,'Calendar_Day':days,'Date':dates,'Source_Sample_ID':ids[ix],'Source_Calendar_Day':days[ix],'Observed':y,'Original_Predicted':p0,'Permuted_Predicted':pp,'Changed':ch,'Perturbed_Operation_Support':ops}))
            add(rows,'pi_repeats',repeat_rows);writer.write(pd.concat(details,ignore_index=True))
    add(rows,'pi_baseline',[{**meta,'N':n,'Sum_Y':float(y.sum()),'Sum_Y2':float(y@y),'Original_SSE':sse0,'Original_SAE':sae0,**base}])


def extract_en_coefficients(b,ref,meta,rows,audit):
    if b['Algorithm']!='ElasticNet':return
    e=b['Estimators'][0];sc=b['Preprocessor_State']['scaler'];beta=np.asarray(e.coef_,float);raw=beta/sc.scale_;inter=float(e.intercept_);raw_inter=inter-float(raw@sc.mean_);p=ref['original']
    audit.check(b['Model_ID']+' EN原尺度系数复现',close(raw_inter+ref['raw'].to_numpy(float)@raw,p) and close(inter+ref['x'].to_numpy(float)@beta,p))
    for j,c in enumerate(b['Feature_Columns']):add(rows,'coefficients',[{**meta,'Feature':c,'Feature_Index':j+1,'Standardized_Coefficient':beta[j],'Raw_Coefficient':raw[j],'Standardized_Intercept':inter,'Raw_Intercept':raw_inter,'Exact_Zero':bool(beta[j]==0),'Near_Zero':bool(abs(beta[j])<=ZERO),'Nonzero_N':int(np.count_nonzero(beta)),'Nonzero_Fraction':float(np.count_nonzero(beta)/len(beta))}])


def load_interpretation_models(ctx,t,fold,audit):
    d=ctx['data'][t].reset_index(drop=True);n=ctx['n'];pre=ctx['pre']
    if fold==0:
        package=ctx['freeze'].load_final_package(t,ctx['full_dir'],ctx['fm']);train=ex=d
        rm=ctx['full_tables']['31_冻结角色映射'];rm=rm[rm.Target==t];q=ctx['full_tables']['20_全量拟合预测'];q=q[q.Target==t]
        audit.check(t+' 05全部角色',package['Role_Mapping']==dict(zip(rm.Model_Role,rm.Model_ID)))
    else:
        w=next(w for w in ctx['outer_windows'] if int(w['Fold'])==fold);train,ex=pre.window_frames(d,w);train=train.reset_index(drop=True);ex=ex.reset_index(drop=True)
        package=n.load_fold_package(t,fold,ctx['nested_dir'],ctx['nm']);audit.check(t+' fold'+str(fold)+' 03时间窗',package['Window']==w)
        rm=ctx['preds']['19_外层角色映射'];rm=rm[(rm.Target==t)&(rm.Outer_Fold==fold)];audit.check(t+' fold'+str(fold)+' 03全部角色',package['Role_Mapping']==dict(zip(rm.Model_Role,rm.Model_ID)))
        mr=next(r for r in ctx['nm']['Model_Packages'] if r['Target']==t and int(r['Outer_Fold'])==fold);audit.check(t+' fold'+str(fold)+' 03包内身份',set(package['Models'])==set(json.loads(mr['Model_IDs_JSON'])) and package['Role_Mapping']==json.loads(mr['Role_Mapping_JSON']))
        q=pd.concat([ctx['preds']['16_外层预测明细'],ctx['preds']['18_外层基线预测']],ignore_index=True);q=q[(q.Target==t)&(q.Outer_Fold==fold)]
    # Every saved model prediction is independently reproduced before interpretation.
    rows=defaultdict(list);roles=interpretation_roles(package,t,fold)
    for mid,b in package['Models'].items():
        p,diff=verify_prediction_table(ctx,b,ex,q[q.Model_ID==mid],fold==0,audit)
        audit.check(mid+' 训练身份/数据血缘',list(map(int,b['Train_Sample_IDs']))==train[ID].astype(int).tolist() and b['Fingerprints']==package['Fingerprints'])
        add(rows,'reproduction',[{'Target':t,'Outer_Fold':fold,'Model_ID':mid,'Algorithm':b['Algorithm'],'Feature_Group':b['Feature_Group'],'Train_N':len(train),'Explain_N':len(ex),'Max_Abs_Diff':diff,'Status':'PASS',**model_identity_fields(b,fold,train,ex)}])
    for role,mid in roles.items():
        b=package['Models'][mid];add(rows,'roles',[{'Target':t,'Outer_Fold':fold,'Model_ID':mid,'Interpretation_Role':role,'Algorithm':b['Algorithm'],'Feature_Group':b['Feature_Group'],'Selected_Predictor_ID':package['Role_Mapping']['Selected_Predictor'],'Is_Selected_Predictor':mid==package['Role_Mapping']['Selected_Predictor'],'Scope':'Training_reference' if fold==0 else 'Outer_test'}])
    return package,train,ex,roles,rows


# ---------------- per-model temporary shards / output ----------------
def shard_name(kind,fmt):return kind+'.'+fmt

def run_model(ctx,b,ref,meta,directory,fmt,jobs,quick=False):
    directory.mkdir(parents=True,exist_ok=True);audit=Audit();rows=defaultdict(list)
    # Fallback restarts the ENTIRE explanation experiment for this model, ensuring
    # a consistent SHAP method for all backgrounds and sample sizes.
    method=None;tree=b['Algorithm'] in ['RandomForest','XGBoost'];reason=None
    while True:
        sw=DetailWriter(directory/shard_name('shap',fmt),fmt);sr=defaultdict(list);sa=Audit()
        try:
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter('always');evaluate_shap_model(b,ref,meta,sr,sw,sa,jobs,quick,force_method=method)
            sw.close()
            for message in sorted(set(str(w.message) for w in rec)):add(sr,'warnings',[{**meta,'Stage':'SHAP_library','Message':message[:3000]}])
            extend(rows,sr);audit.rows.extend(sa.rows);break
        except Exception as exc:
            sw.close()
            if not tree or method=='Permutation_SHAP':raise
            reason=type(exc).__name__+': '+str(exc);LOG.warning('%s Tree SHAP fallback: %s',meta['Model_ID'],reason);method='Permutation_SHAP'
            # Only delete partial temporary shard from this unfinished model, not old outputs.
            if sw.path.exists():sw.path.unlink()
    if reason:add(rows,'warnings',[{**meta,'Stage':'Tree_SHAP_fallback','Message':reason[:3000]}])
    pw=DetailWriter(directory/shard_name('pi',fmt),fmt)
    try:
        if meta['Outer_Fold']:evaluate_permutation_importance(ctx,b,ref,meta,rows,pw,audit,3 if quick else REPEATS)
        extract_en_coefficients(b,ref,meta,rows,audit)
    finally:pw.close()
    add(rows,'model_metrics',[{**meta,**ctx['n'].calc_metrics(ref['explain'][meta['Target']],ref['original'])}])
    files={}
    for k,w in [('shap',sw),('pi',pw)]:
        if w.n:files[k]={'File':w.path.name,'Rows':w.n,'SHA256':sha256_file(w.path)}
    return rows,audit.rows,files


def combine_shards(units,kind,path,fmt):
    """Stream merge and verify output. Parquet compare every row group to source.
    No giant prediction table kept in memory.
    """
    sources=[(d/r[kind]['File'],r[kind]['Rows']) for d,r in units if kind in r];require(sources,'无'+kind+'明细');total=sum(n for _,n in sources);cols=None
    if fmt=='parquet':
        import pyarrow.parquet as pq
        wr=None;schema=None;groups=[]
        try:
            for p,n in sources:
                pf=pq.ParquetFile(p);require(pf.metadata.num_rows==n,'分片行数错误');
                if schema is None:schema=pf.schema_arrow;wr=pq.ParquetWriter(str(path),schema,compression='snappy')
                require(pf.schema_arrow.names==schema.names,'分片字段不一致')
                for i in range(pf.num_row_groups):
                    a=pf.read_row_group(i).cast(schema);wr.write_table(a,row_group_size=max(1,len(a)));groups.append((p,i,len(a)))
        finally:
            if wr is not None:wr.close()
        result=pq.ParquetFile(path);require(result.metadata.num_rows==total and result.num_row_groups==len(groups),'Parquet合并行组/行数错误')
        # Comparing one row group at a time also verifies numeric and identity data.
        pos=0
        for p,n in sources:
            pf=pq.ParquetFile(p)
            for i in range(pf.num_row_groups):
                a=pf.read_row_group(i).cast(schema);b=result.read_row_group(pos);require(a.equals(b,check_metadata=False),'Parquet逐行组读回不一致');pos+=1
        cols=schema.names
    else:
        import gzip,csv
        with gzip.open(path,'wt',encoding='utf-8',newline='') as fout:
            for i,(p,n) in enumerate(sources):
                with gzip.open(p,'rt',encoding='utf-8',newline='') as fin:
                    head=fin.readline();current=next(csv.reader([head]));
                    if cols is None:cols=current;fout.write(head)
                    require(current==cols,'CSV分片字段变化');shutil.copyfileobj(fin,fout)
        with gzip.open(path,'rt',encoding='utf-8',newline='') as f:reader=csv.reader(f);require(next(reader)==cols,'CSV读回表头');require(sum(1 for _ in reader)==total,'CSV读回行数')
    return parquet_record(path,schema,total,1,kind) if fmt=='parquet' else {'File':path.name,'Rows':total,'SHA256':sha256_file(path),'Columns':cols,'Readback_Verified':True,'Readback_Scope':'CSV header and row count'}

def pi_split_boundary(counts):
    """Nearest half-total boundary, strictly between complete repetitions; earlier on ties."""
    a=np.asarray(counts,dtype=np.int64);require(a.ndim==1 and len(a)>=2 and (a>0).all(),'PI拆分需要至少两个完整重复')
    c=np.cumsum(a);total=int(c[-1]);return int(c[:-1][np.argmin(np.abs(2*c[:-1]-total))])


def parquet_record(path,schema,rows,part,kind):
    return {'File':path.name,'Rows':int(rows),'Bytes':path.stat().st_size,'SHA256':sha256_file(path),'Columns':schema.names,'Data_Types':[str(f.type) for f in schema],'Part':part,'Logical_Dataset':kind,'Readback_Verified':True,'Readback_Scope':'all parquet row groups exact equality'}


def validate_pi_group(frame,expected,seen,identity=None):
    """One original row group contains complete repeats (writer writes batches of ten).
    Check exact ordered repeat coverage and per-repeat sample/permutation identity.
    """
    for key,q in frame.groupby(PI_KEYS,sort=False,dropna=False):
        require(key not in seen and key in expected,'PI重复或未知重复身份 '+str(key));seen.add(key)
        n=expected[key];require(len(q)==n and q.Sample_ID.is_unique and q.Source_Sample_ID.is_unique,'PI重复样本身份/数量错误')
        ids=q.Sample_ID.to_numpy(np.int64);src=q.Source_Sample_ID.to_numpy(np.int64)
        require(np.array_equal(src,ids[perm_indices(n,int(key[1]),int(key[-1]))]),'PI置换来源身份错误')
        if identity is not None:
            i,day=identity[(key[0],int(key[1]))];require(np.array_equal(ids,i) and np.array_equal(q.Calendar_Day.to_numpy(np.int64),day) and np.array_equal(q.Source_Calendar_Day.to_numpy(np.int64),day[perm_indices(n,int(key[1]),int(key[-1]))]),'PI测试样本身份错误')


def split_pi_shards(units,directory,repeat_table,audit,identity=None):
    """Write two physical Parquets directly from temporary model shards.
    Split at the closest complete repeat to the midpoint, never mid-repeat.
    Only one bounded row group is loaded at a time; each written group is read back.
    """
    import pyarrow.parquet as pq
    sources=[(d/r['pi']['File'],r['pi']) for d,r in units if 'pi' in r]
    require(sources and not repeat_table.duplicated(PI_KEYS).any(),'PI源或重复汇总身份错误')
    expected={tuple(row[:-1]):int(row[-1]) for row in repeat_table[PI_KEYS+['N']].itertuples(index=False,name=None)}
    total=sum(expected.values());boundary=pi_split_boundary(list(expected.values()));require(total==sum(r['Rows'] for _,r in sources),'PI源/汇总行数错误')
    paths=[directory/DETAIL_NAMES[k] for k in PI_PARTS];writers=[None,None];schema=None;counts=[0,0];groups=[[],[]];seen=set();pos=0;order=list(expected)
    try:
        for p,r in sources:
            require(sha256_file(p)==r['SHA256'],'PI临时分片指纹错误');pf=pq.ParquetFile(p);require(pf.metadata.num_rows==r['Rows'],'PI临时分片行数错误')
            if schema is None:
                schema=pf.schema_arrow
                for i,path in enumerate(paths):writers[i]=pq.ParquetWriter(str(path),schema,compression='snappy')
            require(pf.schema_arrow.equals(schema,check_metadata=False),'PI临时分片数据类型/字段不一致')
            for j in range(pf.num_row_groups):
                a=pf.read_row_group(j).cast(schema);n=len(a);old=len(seen)
                frame=a.select(PI_KEYS+['Sample_ID','Source_Sample_ID','Calendar_Day','Source_Calendar_Day']).to_pandas()
                validate_pi_group(frame,expected,seen,identity)
                actual_order=list(frame.groupby(PI_KEYS,sort=False,dropna=False).indices)
                require(actual_order==order[old:len(seen)],'PI明细与重复汇总顺序不一致')
                # Contiguous repetitions: group sizes alone cannot prove row ordering.
                offset=0
                for key,indices in frame.groupby(PI_KEYS,sort=False,dropna=False).indices.items():
                    require(np.array_equal(indices,np.arange(offset,offset+expected[key])),'PI重复记录不连续');offset+=expected[key]
                if pos<boundary<pos+n:
                    cut=boundary-pos;require(cut in np.cumsum([expected[k] for k in actual_order]),'PI拆分位置不在重复边界');pieces=[(0,0,cut),(1,cut,n-cut)]
                else:pieces=[(0 if pos<boundary else 1,0,n)]
                for part,start,length in pieces:
                    writers[part].write_table(a.slice(start,length),row_group_size=length);groups[part].append((p,j,start,length));counts[part]+=length
                pos+=n
    finally:
        for w in writers:
            if w is not None:w.close()
    audit.check('PI两分片行数及完整重复身份',pos==total and counts==[boundary,total-boundary] and seen==set(expected))
    records={}
    for i,path in enumerate(paths):
        pf=pq.ParquetFile(path);require(pf.metadata.num_rows==counts[i] and pf.num_row_groups==len(groups[i]) and pf.schema_arrow.equals(schema,check_metadata=False),'PI分片读回结构错误')
        # Keep just one input reader open; avoids repeatedly reading footer for each batch.
        previous=None;src=None
        for j,(p,rg,start,length) in enumerate(groups[i]):
            if p!=previous:src=pq.ParquetFile(p);previous=p
            a=src.read_row_group(rg).cast(schema).slice(start,length);b=pf.read_row_group(j)
            require(a.equals(b,check_metadata=False),'PI分片逐行组读回不一致')
        records[PI_PARTS[i]]=parquet_record(path,schema,counts[i],i+1,'pi')
    audit.check('PI分片逐行组读回及数据类型',records[PI_PARTS[0]]['Columns']==records[PI_PARTS[1]]['Columns'] and records[PI_PARTS[0]]['Data_Types']==records[PI_PARTS[1]]['Data_Types'])
    return records


def logical_detail_datasets(details):
    return {'shap':{'Parts':['shap'],'Rows':int(details['shap']['Rows'])},'pi':{'Parts':list(PI_PARTS),'Rows':sum(int(details[k]['Rows']) for k in PI_PARTS),'Split_Rule':'nearest half-total complete PI repetition; earlier tie'}}


def verify_detail_manifest(directory,m,verify_files=True):
    """Strict v2 contract; never silently fall back to the old single PI file."""
    d=Path(directory);details=m['Detail_Files'];require(set(details)==set(DETAIL_NAMES),'08明细分片清单错误')
    require(m['Logical_Datasets']==logical_detail_datasets(details),'08逻辑数据集行数/顺序错误')
    for k,r in details.items():
        require(r['File']==DETAIL_NAMES[k] and r['Readback_Verified'] and int(r['Rows'])>0 and int(r['Bytes'])>0,'08明细身份错误 '+k)
        require(r['Logical_Dataset']==('shap' if k=='shap' else 'pi') and int(r['Part'])==(1 if k=='shap' else PI_PARTS.index(k)+1),'08明细分片顺序错误 '+k)
        p=d/r['File'];require(p.is_file() and p.stat().st_size==r['Bytes'],'08明细缺失或字节数错误 '+k)
        if verify_files:
            import pyarrow.parquet as pq
            require(sha256_file(p)==r['SHA256'],'08明细指纹错误 '+k)
            pf=pq.ParquetFile(p);require(pf.metadata.num_rows==r['Rows'] and pf.schema_arrow.names==r['Columns'] and [str(f.type) for f in pf.schema_arrow]==r['Data_Types'],'08明细读回结构错误 '+k)
    a,b=(details[k] for k in PI_PARTS);require(a['Columns']==b['Columns'] and a['Data_Types']==b['Data_Types'],'PI分片schema不一致')
    return details


def iter_detail_batches(output_dir=OUTPUT_DIR,kind='pi',batch_size=65536,columns=None):
    """Public reader: yields pyarrow RecordBatch in manifest order, validates both parts first."""
    import pyarrow.parquet as pq
    require(kind in ('shap','pi') and int(batch_size)>0,'非法明细类型或批大小')
    m=load_interpretation_results(output_dir,load_tables=False,verify_details=True)
    for k in m['Logical_Datasets'][kind]['Parts']:
        yield from pq.ParquetFile(Path(output_dir)/m['Detail_Files'][k]['File']).iter_batches(batch_size=int(batch_size),columns=columns)


# ---------------- stability and pooled evidence ----------------
def attach_roles(d,roles):
    return d.merge(roles[['Target','Outer_Fold','Model_ID','Interpretation_Role']],on=['Target','Outer_Fold','Model_ID'],how='inner',validate='many_to_many')


def distribution(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return dict(Mean=np.nan,Median=np.nan,Min=np.nan,Max=np.nan,IQR=np.nan,SD=np.nan,P025=np.nan,P975=np.nan)
    return dict(Mean=float(x.mean()),Median=float(np.median(x)),Min=float(x.min()),Max=float(x.max()),IQR=float(np.quantile(x,.75)-np.quantile(x,.25)),SD=float(x.std(ddof=1)) if len(x)>1 else 0.,P025=float(np.quantile(x,.025)),P975=float(np.quantile(x,.975)))


def summarize_shap_stability(tables):
    imp=tables['shap_importance'];grp=tables['shap_groups'];main=imp[imp.Experiment_Type.isin(['Background','Outer_test'])];gmain=grp[grp.Experiment_Type.isin(['Background','Outer_test'])];rows=defaultdict(list)
    for keys,q in main.groupby(['Target','Outer_Fold','Model_ID','Feature']):
        directions=q.Direction_Status;valid=directions[directions.isin(['Positive','Negative'])];meta=dict(zip(['Target','Outer_Fold','Model_ID','Feature'],keys))
        add(rows,'feature_stability',[{**meta,'Experiment_N':len(q),**{'Importance_'+k:v for k,v in distribution(q.Mean_Abs_SHAP).items()},**{'Rank_'+k:v for k,v in distribution(q.Rank).items()},'Top5_Frequency':float(q.Top5.mean()),'Direction_Evaluable_N':len(valid),'Direction_Consistency':float(valid.value_counts().max()/len(valid)) if len(valid) else np.nan,'Direction_Evaluable_Fraction':len(valid)/len(q),'Positive_N':int((valid=='Positive').sum()),'Negative_N':int((valid=='Negative').sum()),'Mixed_or_Weak_N':int(directions.isin(['Weak','Nonmonotone_or_mixed']).sum())}])
        for size,s in q.groupby('Background_Requested'):add(rows,'background_size',[{**meta,'Background_Requested':int(size),'Repeat_N':len(s),**{'Importance_'+k:v for k,v in distribution(s.Mean_Abs_SHAP).items()},'Top5_Frequency':float(s.Top5.mean()),'Median_Rank':float(s.Rank.median())}])
    for keys,q in gmain.groupby(['Target','Outer_Fold','Model_ID','Information_Group']):
        add(rows,'group_stability',[{**dict(zip(['Target','Outer_Fold','Model_ID','Information_Group'],keys)),'Experiment_N':len(q),'Present_N':int(q.Status.eq('Present').sum()),**{'Contribution_'+k:v for k,v in distribution(q.Contribution_pct).items()},**{'Abs_SHAP_'+k:v for k,v in distribution(q.Abs_SHAP_Total).items()}}])
    for keys,q in main.groupby(['Target','Outer_Fold','Model_ID']):
        items=list(q.groupby('Experiment_ID'))
        for (ida,a),(idb,b) in combinations(items,2):add(rows,'rank_stability',[{**dict(zip(['Target','Outer_Fold','Model_ID'],keys)),'Experiment_A':ida,'Experiment_B':idb,'Background_Size_A':int(a.Background_Size.iloc[0]),'Background_Size_B':int(b.Background_Size.iloc[0]),'Seed_A':int(a.Background_Seed.iloc[0]),'Seed_B':int(b.Background_Seed.iloc[0]),**compare_importance(a,b)}])
    outer=attach_roles(main[main.Outer_Fold>0],tables['roles']);outerg=attach_roles(gmain[gmain.Outer_Fold>0],tables['roles'])
    # First average background repeats within fold, then compare only common features.
    med=outer.groupby(['Target','Interpretation_Role','Outer_Fold','Model_ID','Feature'],as_index=False).agg(Mean_Abs_SHAP=('Mean_Abs_SHAP','median'),Mean_Abs_SHAP_Average=('Mean_Abs_SHAP','mean'),Explain_N=('Explain_N','first'),Top5_Frequency=('Top5','mean'),Direction_Status=('Direction_Status',lambda s:s.iloc[0] if s.nunique()==1 else 'Unstable'))
    for keys,q in med.groupby(['Target','Interpretation_Role']):
        for (fa,a),(fb,b) in combinations(list(q.groupby('Outer_Fold')),2):
            same_set=set(a.Feature)==set(b.Feature);r=compare_importance(a,b);add(rows,'cross_rank',[{'Target':keys[0],'Interpretation_Role':keys[1],'Fold_A':int(fa),'Fold_B':int(fb),'Feature_Set_Identical':same_set,'Comparison_Scope':'All_shared_features' if same_set else 'Common_features_only',**r}])
            common=set(a.Feature)&set(b.Feature)&set(INF+OP);r=compare_importance(a[a.Feature.isin(common)],b[b.Feature.isin(common)]);add(rows,'cross_rank',[{'Target':keys[0],'Interpretation_Role':keys[1],'Fold_A':int(fa),'Fold_B':int(fb),'Feature_Set_Identical':same_set,'Comparison_Scope':'Common_original_variables',**r}])
    add(rows,'outer_importance',med)
    for keys,q in outerg.groupby(['Target','Interpretation_Role','Outer_Fold','Model_ID','Information_Group']):
        add(rows,'outer_groups',[{**dict(zip(['Target','Interpretation_Role','Outer_Fold','Model_ID','Information_Group'],keys)),'Explain_N':int(q.Explain_N.iloc[0]),'Feature_N':int(q.Feature_N.iloc[0]),'Background_N':len(q),**{'Contribution_'+k:v for k,v in distribution(q.Contribution_pct).items()},'Abs_SHAP_Total_Mean':float(q.Abs_SHAP_Total.mean()) if q.Abs_SHAP_Total.notna().any() else np.nan}])
    tables.update(collect(rows))


def summarize_pooled_pi(tables,repeats,audit):
    ev=attach_roles(tables['pi_evaluable'],tables['roles']);rp=attach_roles(tables['pi_repeats'],tables['roles']);base=attach_roles(tables['pi_baseline'],tables['roles']);rows=defaultdict(list);summaries=[];rep_rows=[]
    keys=['Target','Interpretation_Role','PI_Type','PI_Key','Perturbation_Mode','Members_JSON']
    # Aggregate actual folds per role. H-only auxiliary may exist on fewer than five folds.
    repeat_groups={k:v for k,v in rp.groupby(keys,sort=False)};base_groups={k:v.sort_values('Outer_Fold') for k,v in base.groupby(['Target','Interpretation_Role'],sort=False)}
    for key,e in ev.groupby(keys,sort=False):
        meta=dict(zip(keys,key));t,role,kind,name,mode,members=key
        allb=base_groups[(t,role)];require(not allb.Outer_Fold.duplicated().any(),'PI角色折重复')
        good=e[e.Status=='Evaluable'];folds=sorted(good.Outer_Fold.astype(int).tolist());ne=sorted(e[e.Status!='Evaluable'].Outer_Fold.astype(int).tolist());absent=sorted(set(allb.Outer_Fold.astype(int))-set(e.Outer_Fold.astype(int)))
        a=repeat_groups.get(key,rp.iloc[:0])
        audit.check(t+' '+role+' '+kind+' '+name+' 重复覆盖',len(a)==repeats*len(folds) and (not len(a) or a.groupby('Outer_Fold').Repeat.apply(lambda s:sorted(s)==list(range(1,repeats+1))).all()))
        ev_n=int(good.N.sum());status='Rank_eligible' if len(folds)>=MIN_RANK_FOLDS else ('Limited_evidence' if folds else 'NE')
        common={**meta,'Role_Fold_N':len(allb),'Evaluable_Fold_N':len(folds),'Evaluable_N':ev_n,'Total_N':int(allb.N.sum()),'Evaluable_Folds_JSON':jsonstr(folds),'Constant_Folds_JSON':jsonstr(ne),'Absent_Spec_Folds_JSON':jsonstr(absent),'Evidence_Status':status}
        for scope in ['All_role_folds','Evaluable_folds_only']:
            b=allb if scope=='All_role_folds' else allb[allb.Outer_Fold.isin(folds)];n=int(b.N.sum());sumy=float(b.Sum_Y.sum());sst=float(b.Sum_Y2.sum()-sumy**2/n) if n else 0.;sst=max(0.,sst);sse0=float(b.Original_SSE.sum());sae0=float(b.Original_SAE.sum());bm=loss_metrics(sse0,sae0,n,sst)
            effect={**common,'Pool_Scope':scope,'Pooled_N':n,'Original_RMSE':bm['RMSE'],'Original_MAE':bm['MAE'],'Original_R2':bm['R2']}
            if not folds:
                # Do not invent a zero importance for a nonvarying variable.
                summaries.append({**effect,'Repeat_N':0,**{f'{c}_{k}':np.nan for c in ['Delta_RMSE','Delta_MAE','Delta_R2'] for k in distribution([])},'RMSE_Interval_Direction':'NE'});continue
            z=a.groupby('Repeat')[['Original_SSE','Original_SAE','Permuted_SSE','Permuted_SAE']].sum().reindex(range(1,repeats+1));require(z.notna().all().all(),'PI重复汇总缺失')
            # Unperturbed NE and absent folds contribute original loss, not fabricated zero PI evidence.
            se=sse0+(z.Permuted_SSE-z.Original_SSE).to_numpy();ae=sae0+(z.Permuted_SAE-z.Original_SAE).to_numpy();rm=np.sqrt(np.maximum(se,0)/n);ma=ae/n;r2=1-se/sst if sst>ZERO and n>1 else np.full(repeats,np.nan)
            dr=rm-bm['RMSE'];dm=ma-bm['MAE'];d2=bm['R2']-r2
            d=pd.DataFrame({**effect,'Repeat':np.arange(1,repeats+1),'Permuted_SSE':se,'Permuted_SAE':ae,'Permuted_RMSE':rm,'Permuted_MAE':ma,'Permuted_R2':r2,'Delta_RMSE':dr,'Delta_MAE':dm,'Delta_R2':d2});rep_rows.append(d)
            ds={f'{c}_{k}':v for c,arr in [('Delta_RMSE',dr),('Delta_MAE',dm),('Delta_R2',d2)] for k,v in distribution(arr).items()};di='Positive' if ds['Delta_RMSE_P025']>0 else ('Negative' if ds['Delta_RMSE_P975']<0 else 'Includes_zero')
            summaries.append({**effect,'Repeat_N':repeats,**ds,'RMSE_Interval_Direction':di})
    s=pd.DataFrame(summaries);s['Formal_Rank']=np.nan
    mask=s.Evidence_Status.eq('Rank_eligible') & s.PI_Type.eq('Raw_Single')
    s.loc[mask,'Formal_Rank']=s[mask].groupby(['Target','Interpretation_Role','Pool_Scope']).Delta_RMSE_Mean.rank(ascending=False,method='min')
    tables['pi_pooled_repeats']=pd.concat(rep_rows,ignore_index=True) if rep_rows else pd.DataFrame();tables['pi_summary']=s
    # Per-fold repetition intervals and constant NE rows.
    out=[];foldkeys=['Target','Outer_Fold','Model_ID','PI_Type','PI_Key','Perturbation_Mode'];v=tables['pi_repeats'];foldrep={k:g for k,g in v.groupby(foldkeys,sort=False)}
    for key,e in tables['pi_evaluable'].groupby(foldkeys):
        row=e.iloc[0].to_dict();a=foldrep.get(key,v.iloc[:0])
        out.append({**row,'Repeat_N':len(a),**{f'{c}_{k}':val for c in ['Delta_RMSE','Delta_MAE','Delta_R2'] for k,val in distribution(a[c]).items()}})
    tables['pi_fold_summary']=pd.DataFrame(out)


def summarize_coefficients(tables):
    c=tables.get('coefficients',pd.DataFrame())
    if not len(c):return
    v=attach_roles(c[c.Outer_Fold>0],tables['roles']);out=[]
    for key,g in v.groupby(['Target','Interpretation_Role','Feature_Group','Feature']):
        x=g.Standardized_Coefficient.to_numpy();non=x!=0;pos=int((x>0).sum());neg=int((x<0).sum());n=len(x)
        out.append({**dict(zip(['Target','Interpretation_Role','Feature_Group','Feature'],key)),'Fold_N':n,'Folds_JSON':jsonstr(sorted(g.Outer_Fold.astype(int).tolist())),'Exact_Zero_N':int((~non).sum()),'Nonzero_Frequency':float(non.mean()),'Positive_N':pos,'Negative_N':neg,'Conditional_Sign_Consistency':max(pos,neg)/non.sum() if non.any() else np.nan,'Near_Zero_N':int((np.abs(x)<=ZERO).sum()),**{'Standardized_'+k:z for k,z in distribution(x).items()},**{'Raw_'+k:z for k,z in distribution(g.Raw_Coefficient).items()}})
    tables['coefficient_stability']=pd.DataFrame(out)


PRIMARY_GROUPS=('Influent','Operation_Structure','History','Mechanism')
ALL_GROUPS=PRIMARY_GROUPS+('Operating','Reactor_Structure')


def outer_shap_allocations(t,roles,imp,grp,base,audit,expected_folds=(1,2,3,4,5),expected_backgrounds=3):
    """Fold mean across backgrounds, then test-N weighted allocation across role folds.

    Structural absence is zero ONLY in the all-fold allocation numerator. It is
    excluded from conditional means and never imputed in the source SHAP tables.
    Missing/invalid contribution of a present feature is a hard error.
    """
    tag=t+' Best_Raw_ML';r=roles[(roles.Target==t)&(roles.Outer_Fold>0)&(roles.Interpretation_Role=='Best_Raw_ML')]
    audit.check(tag+' 汇总角色折身份',not r.Outer_Fold.duplicated().any() and set(r.Outer_Fold)==set(expected_folds))
    i=imp[(imp.Target==t)&(imp.Outer_Fold>0)&(imp.Experiment_Type=='Outer_test')]
    g=grp[(grp.Target==t)&(grp.Outer_Fold>0)&(grp.Experiment_Type=='Outer_test')]
    fdata=[];gdata=[];sizes={};features_by_fold={}
    for row in r.itertuples():
        k=int(row.Outer_Fold);mid=row.Model_ID;label=tag+' fold'+str(k)
        b=base[(base.Target==t)&(base.Outer_Fold==k)&(base.Model_ID==mid)]
        audit.check(label+' PI基准唯一且样本数有效',len(b)==1 and np.isfinite(b.N).all() and (b.N>0).all() and (b.N==np.floor(b.N)).all())
        n=int(b.N.iloc[0]);sizes[k]=n
        fg=row.Feature_Group;hist=[t+'_lag1',t+'_lag2',t+'_roll3']
        audit.check(label+' 特征组合法',fg in ['F0','F1','F2','F3','H-only'])
        cols=(INF+OP if fg!='H-only' else [])+(hist if fg in ['F2','F3','H-only'] else [])+(MECH if fg in ['F1','F3'] else [])
        cats=feature_categories(cols,t);features_by_fold[k]=set(cols)
        x=i[(i.Outer_Fold==k)&(i.Model_ID==mid)];z=g[(g.Outer_Fold==k)&(g.Model_ID==mid)]
        eids=set(x.Experiment_ID)
        audit.check(label+' 背景实验身份',len(eids)==expected_backgrounds and eids==set(z.Experiment_ID) and x.Background_Seed.nunique()==expected_backgrounds and z.Background_Seed.nunique()==expected_backgrounds and set(x.Background_Seed)==set(z.Background_Seed))
        audit.check(label+' 背景重复同一测试分母',x.Explain_N.eq(n).all() and z.Explain_N.eq(n).all())
        for eid in sorted(eids):
            xx=x[x.Experiment_ID==eid];zz=z[z.Experiment_ID==eid]
            audit.check(eid+' 特征与信息组完整',len(xx)==len(cols) and set(xx.Feature)==set(cols) and len(zz)==len(ALL_GROUPS) and set(zz.Information_Group)==set(ALL_GROUPS) and xx.Background_Seed.nunique()==1 and zz.Background_Seed.nunique()==1 and xx.Background_Seed.iloc[0]==zz.Background_Seed.iloc[0])
            v=xx.set_index('Feature').Mean_Abs_SHAP.astype(float);total=float(v.sum())
            audit.check(eid+' 有效SHAP总量',np.isfinite(v).all() and (v>=0).all() and total>ZERO)
            gg=zz.set_index('Information_Group');allocation={}
            for name,members in cats.items():
                q=gg.loc[name];present=bool(members);value=float(q.Contribution_pct)
                audit.check(eid+' '+name+' 结构性缺失与贡献',q.Feature_N==len(members) and set(json.loads(q.Members_JSON))==set(members) and q.Status==('Present' if present else 'Not_in_model') and ((np.isfinite(value) and value>=0 and close(value,100*float(v[members].sum())/total,1e-9) and close(q.Abs_SHAP_Total,float(v[members].sum()),1e-9)) if present else (pd.isna(value) and pd.isna(q.Abs_SHAP_Total))))
                allocation[name]=value if present else 0.
            audit.check(eid+' 主组100%及子组一致',close(sum(allocation[a] for a in PRIMARY_GROUPS),100,1e-9) and close(allocation['Operating']+allocation['Reactor_Structure'],allocation['Operation_Structure'],1e-9))
        audit.check(label+' 背景种子与实验一一对应',x[['Experiment_ID','Background_Seed']].drop_duplicates().shape[0]==expected_backgrounds and z[['Experiment_ID','Background_Seed']].drop_duplicates().shape[0]==expected_backgrounds)
        for name in cols:
            a=x[x.Feature==name];fdata.append({'Outer_Fold':k,'Key':name,'Present':True,'Value':float(a.Mean_Abs_SHAP.mean())})
        for name,members in cats.items():
            a=z[z.Information_Group==name];gdata.append({'Outer_Fold':k,'Key':name,'Present':bool(members),'Value':float(a.Contribution_pct.mean()) if members else np.nan})
    total_n=sum(sizes.values());folds=sorted(sizes)
    def aggregate(records,names):
        d=pd.DataFrame(records);out={}
        for name in names:
            q=d[d.Key==name];present=q[q.Present];available=sorted(present.Outer_Fold.astype(int).tolist());absent=sorted(set(folds)-set(available));den=sum(sizes[k] for k in available)
            audit.check(tag+' '+name+' 跨折贡献输入',not q.Outer_Fold.duplicated().any() and np.isfinite(present.Value).all() and q[~q.Present].Value.isna().all())
            numerator=sum(sizes[int(k)]*float(v) for k,v in zip(present.Outer_Fold,present.Value))
            out[name]={'pooled':numerator/total_n,'conditional':numerator/den if den else np.nan,'available':available,'absent':absent,'available_n':den,'total_n':total_n,'fold_n':len(folds),'status':'Present_all_folds' if not absent else ('Present_partial_folds' if available else 'Not_in_model')}
        return out
    fa=aggregate(fdata,sorted(set().union(*features_by_fold.values())));ga=aggregate(gdata,ALL_GROUPS)
    audit.check(tag+' 五折主组总体贡献100%',close(sum(ga[a]['pooled'] for a in PRIMARY_GROUPS),100,1e-9))
    audit.check(tag+' 五折子组总体贡献一致',close(ga['Operating']['pooled']+ga['Reactor_Structure']['pooled'],ga['Operation_Structure']['pooled'],1e-9))
    return fa,ga,sizes


def shap_coverage(a,prefix):
    return {prefix+'Available_Fold_N':len(a['available']),prefix+'Role_Fold_N':a['fold_n'],prefix+'Absent_Fold_N':len(a['absent']),prefix+'Available_Folds_JSON':jsonstr(a['available']),prefix+'Absent_Folds_JSON':jsonstr(a['absent']),prefix+'Coverage_Fraction':len(a['available'])/a['fold_n'],prefix+'Available_Sample_N':a['available_n'],prefix+'Total_Sample_N':a['total_n'],prefix+'Sample_Coverage_Fraction':a['available_n']/a['total_n'],prefix+'Status':a['status']}


def paired_pi_metadata(pi,t,key,kind,mode,a,sizes,audit):
    q=pi[(pi.Target==t)&(pi.Interpretation_Role=='Best_Raw_ML')&(pi.PI_Key==key)&(pi.Pool_Scope=='All_role_folds')&(pi.PI_Type==kind)]
    label=t+' '+key+' SHAP-PI';audit.check(label+' PI规格唯一/存在性',len(q)==int(bool(a['available'])))
    if not len(q):
        return {'PI_Type':kind,'PI_Perturbation_Mode':mode,'PI_Pool_Scope':'Not_applicable','PI_Delta_RMSE_Mean':np.nan,'PI_P025':np.nan,'PI_P975':np.nan,'PI_Evaluable_Fold_N':0,'PI_Role_Fold_N':a['fold_n'],'PI_Evaluable_N':0,'PI_Total_N':a['total_n'],'PI_Pooled_N':0,'PI_Evaluable_Folds_JSON':'[]','PI_Constant_Folds_JSON':'[]','PI_Absent_Spec_Folds_JSON':jsonstr(a['absent']),'PI_Evidence_Status':'Not_in_model','PI_Formal_Rank':np.nan,'PI_Interval_Interpretation':'Random permutation empirical percentiles; not sampling confidence interval'}
    v=q.iloc[0];ev=json.loads(v.Evaluable_Folds_JSON);ne=json.loads(v.Constant_Folds_JSON);ab=json.loads(v.Absent_Spec_Folds_JSON)
    audit.check(label+' PI扰动类型',v.Perturbation_Mode==mode)
    audit.check(label+' PI总体分母与折覆盖',v.Total_N==v.Pooled_N==a['total_n'] and v.Role_Fold_N==a['fold_n'] and sorted(ab)==a['absent'] and sorted(ev+ne)==a['available'] and len(set(ev+ne+ab))==len(ev+ne+ab)==len(sizes) and v.Evaluable_Fold_N==len(ev) and v.Evaluable_N==sum(sizes[k] for k in ev))
    audit.check(label+' PI可评价状态',v.Evidence_Status==('Rank_eligible' if len(ev)>=MIN_RANK_FOLDS else ('Limited_evidence' if ev else 'NE')) and ((np.isfinite(v.Delta_RMSE_Mean) and np.isfinite(v.Delta_RMSE_P025) and np.isfinite(v.Delta_RMSE_P975)) if ev else pd.isna(v.Delta_RMSE_Mean)))
    return {'PI_Type':kind,'PI_Perturbation_Mode':mode,'PI_Pool_Scope':v.Pool_Scope,'PI_Delta_RMSE_Mean':float(v.Delta_RMSE_Mean),'PI_P025':float(v.Delta_RMSE_P025),'PI_P975':float(v.Delta_RMSE_P975),'PI_Evaluable_Fold_N':int(v.Evaluable_Fold_N),'PI_Role_Fold_N':int(v.Role_Fold_N),'PI_Evaluable_N':int(v.Evaluable_N),'PI_Total_N':int(v.Total_N),'PI_Pooled_N':int(v.Pooled_N),'PI_Evaluable_Folds_JSON':v.Evaluable_Folds_JSON,'PI_Constant_Folds_JSON':v.Constant_Folds_JSON,'PI_Absent_Spec_Folds_JSON':v.Absent_Spec_Folds_JSON,'PI_Evidence_Status':v.Evidence_Status,'PI_Formal_Rank':float(v.Formal_Rank),'PI_Interval_Interpretation':'Random permutation empirical percentiles; not sampling confidence interval'}


def integrate_interpretation_evidence(ctx,tables,audit,quick=False):
    # Distinct estimands; do not form a composite score.
    tables['ablation_evidence']=ctx['evidence'].copy();tables['holm_reference']=ctx['holm'].copy();tables['outer_performance_reference']=ctx['outer_perf'].copy()
    grp=attach_roles(tables['shap_groups'],tables['roles']);pi=tables['pi_summary'];out=[];comp=[]
    for t in TARGETS:
        role=tables['roles'];rr=role[(role.Target==t)&(role.Outer_Fold>0)&(role.Interpretation_Role=='Best_Raw_ML')]
        if quick and not len(rr):continue
        fa,ga,sizes=outer_shap_allocations(t,role,tables['shap_importance'],tables['shap_groups'],tables['pi_baseline'],audit,expected_folds=tuple(sorted(rr.Outer_Fold.unique())) if quick else (1,2,3,4,5),expected_backgrounds=2 if quick else 3)
        if not quick:audit.check(t+' 正式总体340样本',sum(sizes.values())==340)
        a=grp[(grp.Target==t)&(grp.Outer_Fold==0)&(grp.Interpretation_Role=='Best_Raw_ML')&grp.Primary]
        # Check the separately exported fold-level means as well as raw experiments.
        oi=tables['outer_importance'];og=tables['outer_groups'];oi=oi[(oi.Target==t)&(oi.Interpretation_Role=='Best_Raw_ML')];og=og[(og.Target==t)&(og.Interpretation_Role=='Best_Raw_ML')]
        for g in ALL_GROUPS:
            aa=a[a.Information_Group==g];q=og[og.Information_Group==g];s=ga[g];audit.check(t+' '+g+' 18表折均值复算',len(q)==len(sizes) and q.Outer_Fold.is_unique and all(int(r.Explain_N)==sizes[int(r.Outer_Fold)] for r in q.itertuples()) and sorted(q[q.Feature_N>0].Outer_Fold.tolist())==s['available'] and q[q.Feature_N==0].Contribution_Mean.isna().all() and close(sum(float(r.Contribution_Mean)*int(r.Explain_N) for r in q[q.Feature_N>0].itertuples())/s['total_n'],s['pooled']))
            audit.check(t+' '+g+' 全量主解释唯一',len(aa)==1)
            kind,mode=('Direct_Group','Direct_Column') if g=='Mechanism' else ('Information_Group','Raw_Recompute');pm=paired_pi_metadata(pi,t,g,kind,mode,s,sizes,audit)
            names={'History':['Delta_H0','Delta_H1','Delta_Hist_Lag1','Delta_Hist_Roll3'],'Mechanism':['Delta_M0','Delta_M1','I'],'Influent':['Delta_Raw'],'Operation_Structure':['Delta_Raw'],'Operating':['Delta_Raw'],'Reactor_Structure':['Delta_Raw']}[g]
            ev=ctx['evidence'][(ctx['evidence'].Target==t)&ctx['evidence'].Contrast_ID.isin(names)]
            out.append({'Target':t,'Information_Group':g,'Group_Level':'Primary' if g in PRIMARY_GROUPS else 'Subgroup','Full_SHAP_Contribution_pct':float(aa.Contribution_pct.iloc[0]),'Outer_SHAP_Contribution_pct_PooledAllFolds':s['pooled'],'Outer_SHAP_Contribution_pct_Conditional':s['conditional'],**shap_coverage(s,'Outer_SHAP_'),**pm,'04_Contrast_IDs_JSON':jsonstr(ev.Contrast_ID.tolist()),'04_Context':'Delta_Raw combines original inputs; cannot isolate influent/operation/structure' if g in ['Influent','Operation_Structure','Operating','Reactor_Structure'] else 'Refer to separate 04 fixed-structure contrast; not same estimand','Interpretation':'Model allocation vs perturbed test loss vs refitted predictive increment; structural absence is zero allocation only; no causal inference'})
        for c,s in fa.items():
            q=oi[oi.Feature==c];audit.check(t+' '+c+' 17表折均值复算',q.Outer_Fold.is_unique and sorted(q.Outer_Fold.tolist())==s['available'] and all(int(r.Explain_N)==sizes[int(r.Outer_Fold)] for r in q.itertuples()) and close(sum(float(r.Mean_Abs_SHAP_Average)*int(r.Explain_N) for r in q.itertuples())/s['total_n'],s['pooled']))
            kind,mode=('Direct_Column','Direct_Column') if c in MECH else ('Raw_Single','Raw_Recompute');pm=paired_pi_metadata(pi,t,c,kind,mode,s,sizes,audit)
            comp.append({'Target':t,'Feature':c,'Outer_SHAP_MeanAbs_PooledAllFolds':s['pooled'],'Outer_SHAP_MeanAbs_Conditional':s['conditional'],**shap_coverage(s,'SHAP_'),**pm})
    tables['integrated_evidence']=pd.DataFrame(out);tables['shap_pi_comparison']=pd.DataFrame(comp)
    for t,q in tables['integrated_evidence'].groupby('Target'):
        audit.check(t+' 32表四主组合计100%',len(q[q.Group_Level=='Primary'])==4 and close(q[q.Group_Level=='Primary'].Outer_SHAP_Contribution_pct_PooledAllFolds.sum(),100,1e-9))


# ---------------- publication figures (all white background, 600 dpi) ----------------
def draw_figures(directory,tables):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    from PIL import Image
    directory.mkdir(parents=True,exist_ok=True);out=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    blue='#386C93';orange='#B16B4F';gray='#8A949B';green='#40877A';colors=[blue,orange,green,'#826B99','#B6A06B','#8A949B']
    def save(fig,name):
        p=directory/name;fig.tight_layout();fig.savefig(p,dpi=DPI,bbox_inches='tight',facecolor='white');plt.close(fig)
        with Image.open(p) as im:dpi=im.info.get('dpi',(0,0));require(abs(dpi[0]-DPI)<1 and abs(dpi[1]-DPI)<1,'图件DPI错误');out.append({'file':'figures/'+name,'SHA256':sha256_file(p),'Pixel_Size':list(im.size),'DPI':list(dpi)})
    def panels():return plt.subplots(2,2,figsize=(9,6.6),squeeze=False)
    def title(ax,t):ax.set_title(SHORT[t],loc='left',fontweight='bold')
    roles=tables['roles'];imp=attach_roles(tables['shap_importance'],roles);grp=attach_roles(tables['shap_groups'],roles);main=imp[(imp.Outer_Fold==0)&imp.Primary&(imp.Interpretation_Role=='Best_Raw_ML')];mg=grp[(grp.Outer_Fold==0)&grp.Primary&(grp.Interpretation_Role=='Best_Raw_ML')];plot=attach_roles(tables['plot_data'],roles);pi=tables['pi_summary'];pim=pi[(pi.Interpretation_Role=='Best_Raw_ML')&(pi.Pool_Scope=='All_role_folds')];outer=tables['outer_importance'];og=tables['outer_groups'];rng=np.random.default_rng(20260620)
    for t in TARGETS:
        q=main[main.Target==t].sort_values('Mean_Abs_SHAP');d=plot[(plot.Target==t)&(plot.Outer_Fold==0)&(plot.Interpretation_Role=='Best_Raw_ML')];fig,ax=plt.subplots(figsize=(7,max(3.2,.28*len(q)+1.3)))
        for i,c in enumerate(q.Feature):
            z=d[d.Feature==c];v=z.Feature_Value.to_numpy();lo,hi=np.quantile(v,[.05,.95]);color=np.clip((v-lo)/(hi-lo),0,1) if hi>lo else np.full(len(v),.5);sv=z.SHAP.to_numpy(float);bins=np.floor((sv-sv.min())/(np.ptp(sv)+1e-30)*99).astype(int);offset=np.zeros(len(sv));
            for bn in np.unique(bins):
                ix=rng.permutation(np.flatnonzero(bins==bn));seq=np.arange(len(ix));offset[ix]=np.where(seq%2==1,(seq+1)//2,-(seq//2))
            offset*=.32/max(1,np.abs(offset).max());ax.scatter(sv,i+offset,c=color,cmap='coolwarm',vmin=0,vmax=1,s=6,alpha=.65,linewidths=0)
        ax.set_yticks(range(len(q)),q.Feature);ax.axvline(0,color=gray,lw=.8);ax.set_xlabel('SHAP value (mg/L)');ax.set_title(SHORT[t]+' | primary background');cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='coolwarm'),ax=ax,pad=.02,shrink=.75,ticks=[0,1]);cb.ax.set_yticklabels(['Low','High']);cb.set_label('Relative feature value');save(fig,'shap_beeswarm_'+SHORT[t]+'.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=main[main.Target==t].sort_values('Mean_Abs_SHAP').tail(10);ax.barh(q.Feature,q.Mean_Abs_SHAP,color=blue);ax.set_xlabel('Mean |SHAP| (mg/L)');title(ax,t)
    save(fig,'shap_global_importance.png')
    fig,ax=plt.subplots(figsize=(7,3.5));groups=['Influent','Operation_Structure','History','Mechanism'];bottom=np.zeros(4)
    for g,c in zip(groups,colors):
        vals=np.array([mg[(mg.Target==t)&(mg.Information_Group==g)].Contribution_pct.fillna(0).sum() for t in TARGETS]);ax.bar([SHORT[t] for t in TARGETS],vals,bottom=bottom,label=g,color=c);bottom+=vals
    ax.set_ylabel('Absolute SHAP allocation (%)');ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2);save(fig,'shap_group_contribution.png')
    fig,ax=plt.subplots(figsize=(7,3.5));bottom=np.zeros(4);integrated=tables['integrated_evidence']
    for g,c in zip(groups,colors):
        vals=np.array([float(integrated[(integrated.Target==t)&(integrated.Information_Group==g)].Outer_SHAP_Contribution_pct_PooledAllFolds.iloc[0]) for t in TARGETS]);ax.bar([SHORT[t] for t in TARGETS],vals,bottom=bottom,label=g,color=c);bottom+=vals
    require(close(bottom,100,1e-9),'Outer SHAP figure allocation not 100%');ax.set_ylim(0,100);ax.set_ylabel('Outer all-fold SHAP allocation (%)');ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2);save(fig,'shap_outer_group_contribution.png')
    fig,axs=plt.subplots(4,5,figsize=(12,8),squeeze=False)
    for i,t in enumerate(TARGETS):
        d=plot[(plot.Target==t)&(plot.Outer_Fold==0)&(plot.Interpretation_Role=='Best_Raw_ML')]
        for j,c in enumerate(OP):
            ax=axs[i,j];q=d[d.Feature==c];ax.scatter(q.Feature_Value,q.SHAP,s=5,alpha=.5,color=blue);ax.axhline(0,color=gray,lw=.5);ax.set_title(SHORT[t]+' '+c.replace('_Fraction','').replace('Anaerobic','Ana.').replace('Anoxic','Anox.'),fontsize=7);ax.set_ylabel('SHAP (mg/L)') if j==0 else None
    save(fig,'shap_operation_dependence.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        d=imp[(imp.Target==t)&(imp.Outer_Fold==0)&(imp.Experiment_Type=='Background')&(imp.Interpretation_Role=='Best_Raw_ML')];top=main[main.Target==t].nlargest(5,'Mean_Abs_SHAP').Feature
        for i,c in enumerate(top):
            a=d[d.Feature==c].groupby('Background_Requested').Mean_Abs_SHAP.agg(['median','min','max']);ax.plot(a.index,a['median'],marker='o',label=c,color=colors[i]);ax.fill_between(a.index.to_numpy(float),a['min'].to_numpy(float),a['max'].to_numpy(float),alpha=.12,color=colors[i])
        title(ax,t);ax.set_xlabel('Background N');ax.set_ylabel('Mean |SHAP|');ax.legend(fontsize=6)
    save(fig,'shap_background_sensitivity.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=tables.get('sample_feature_delta',pd.DataFrame());q=q[(q.Target==t)&(q.Model_ID.isin(main[main.Target==t].Model_ID))];ax.scatter(q.Mean_Abs_SHAP_300,q.Mean_Abs_SHAP_All,s=12,alpha=.7,color=blue);hi=max(q.Mean_Abs_SHAP_300.max(),q.Mean_Abs_SHAP_All.max(),.001);ax.plot([0,hi],[0,hi],color=gray,ls='--');ax.set_xlabel('300 rows');ax.set_ylabel('All rows');title(ax,t)
    save(fig,'shap_sample_size_sensitivity.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4));ap=tables.get('approximation',pd.DataFrame())
    for ax,col,threshold,label in zip(axs,['Rank_Spearman','Importance_Relative_Difference','Max_Group_Share_Difference_pp'],[RANK_RHO,BUDGET_REL_TOL,BUDGET_GROUP_PP_TOL],['Minimum rank Spearman','Maximum relative importance difference','Maximum group-share difference (pp)']):
        if len(ap):
            for t,c in zip(TARGETS,colors):
                for kind,ls in [('Within_budget_seeds','-'),('Adjacent_budget_same_seed','--')]:
                    q=ap[(ap.Target==t)&(ap.Outer_Fold==0)&(ap.Comparison_Type==kind)];a=q.groupby('Cycles')[col].agg('min' if col=='Rank_Spearman' else 'max')
                    if len(a):ax.plot(a.index,a.values,marker='o',ls=ls,label=SHORT[t]+(' seeds' if ls=='-' else ' adjacent'),color=c)
            ax.axhline(threshold,color=gray,ls=':');ax.set_xlabel('Permutation cycles');ax.set_ylabel(label)
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=6)
        else:ax.text(.5,.5,'No permutation SHAP models',ha='center',transform=ax.transAxes)
    save(fig,'shap_approximation_stability.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=tables['feature_stability'];q=q[(q.Target==t)&(q.Outer_Fold==0)&q.Model_ID.isin(main[main.Target==t].Model_ID)].sort_values('Top5_Frequency').tail(10);ax.barh(q.Feature,q.Top5_Frequency,color=blue);ax.set_xlim(0,1);ax.set_xlabel('Top-5 frequency');title(ax,t)
    save(fig,'shap_rank_stability.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=outer[(outer.Target==t)&(outer.Interpretation_Role=='Best_Raw_ML')];a=q.pivot(index='Feature',columns='Outer_Fold',values='Mean_Abs_SHAP');a=a.loc[a.mean(1).sort_values(ascending=False).head(12).index];im=ax.imshow(a,cmap='Blues',aspect='auto');ax.set_xticks(range(len(a.columns)),a.columns);ax.set_yticks(range(len(a.index)),a.index,fontsize=6);fig.colorbar(im,ax=ax,shrink=.7);title(ax,t);ax.set_xlabel('Outer fold; blank = absent')
    save(fig,'shap_cross_fold_heatmap.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=og[(og.Target==t)&(og.Interpretation_Role=='Fixed_F2')];
        for g,c in zip(groups,colors):
            a=q[(q.Information_Group==g)&q.Contribution_Median.notna()].sort_values('Outer_Fold');ax.plot(a.Outer_Fold,a.Contribution_Median,marker='o',label=g,color=c)
        ax.set_xlabel('Outer fold');ax.set_ylabel('SHAP allocation (%)');ax.legend(fontsize=6);title(ax,t)
    save(fig,'shap_fixed_f2_comparison.png')
    for kind,filename in [('Raw_Single','pi_feature_importance.png'),('Information_Group','pi_group_importance.png')]:
        fig,axs=panels()
        for t,ax in zip(TARGETS,axs.flat):
            q=pim[(pim.Target==t)&(pim.PI_Type==kind)].sort_values('Delta_RMSE_Mean',na_position='first');pos=np.arange(len(q));ax.set_yticks(pos,q.PI_Key,fontsize=6);ax.axvline(0,color=gray,lw=.6)
            for i,r in enumerate(q.itertuples()):
                if not np.isfinite(r.Delta_RMSE_Mean):ax.text(0,i,'NE',color=gray,fontsize=7,va='center');continue
                c=blue if r.Evidence_Status=='Rank_eligible' else gray;ax.hlines(i,r.Delta_RMSE_P025,r.Delta_RMSE_P975,color=c);ax.scatter(r.Delta_RMSE_Mean,i,c=c,s=14,marker='o' if r.Evidence_Status=='Rank_eligible' else 'x')
            title(ax,t);ax.set_xlabel('Delta RMSE (mg/L); x = limited evidence')
        save(fig,filename)
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=pim[(pim.Target==t)&(pim.PI_Type=='Raw_Single')].sort_values('Evaluable_Fold_N');ax.barh(q.PI_Key,q.Evaluable_Fold_N,color=[blue if x>=3 else gray for x in q.Evaluable_Fold_N]);ax.set_xlim(0,5);ax.set_xlabel('Evaluable folds (minimum 3 for rank)');title(ax,t)
    save(fig,'pi_evaluable_folds.png')
    fig,axs=panels()
    for t,ax in zip(TARGETS,axs.flat):
        q=tables['shap_pi_comparison'];q=q[(q.Target==t)&q.PI_Delta_RMSE_Mean.notna()]
        for mode,marker,label in [('Raw_Recompute','o','Raw recompute'),('Direct_Column','^','Direct column')]:
            a=q[q.PI_Perturbation_Mode==mode];ax.scatter(a.Outer_SHAP_MeanAbs_PooledAllFolds,a.PI_Delta_RMSE_Mean,c=[blue if status=='Rank_eligible' else gray for status in a.PI_Evidence_Status],s=23,marker=marker,label=label)
        ax.axhline(0,color=gray,lw=.6);ax.set_xlabel('All-fold mean |SHAP| (mg/L)');ax.set_ylabel('PI delta RMSE (mg/L)');title(ax,t);ax.legend(fontsize=6,title='Blue: eligible; gray: limited',title_fontsize=6)
    save(fig,'pi_shap_comparison.png')
    fig,axs=plt.subplots(1,2,figsize=(10,4.7),squeeze=False)
    for t,ax in zip(TARGETS[2:],axs.flat):
        q=tables.get('coefficient_stability',pd.DataFrame());q=q[(q.Target==t)&(q.Interpretation_Role=='Fixed_F2')].sort_values('Standardized_Median');pos=np.arange(len(q));ax.hlines(pos,q.Standardized_Min,q.Standardized_Max,color=gray);ax.scatter(q.Standardized_Median,pos,color=blue,s=18);ax.set_yticks(pos,q.Feature,fontsize=7);ax.axvline(0,color=gray,lw=.7);ax.set_xlabel('Standardized coefficient: median and range');title(ax,t)
    save(fig,'elastic_net_coefficient_stability.png')
    # Three different estimands, three separate axes: never form a composite score.
    fig,axs=plt.subplots(4,3,figsize=(11,10),squeeze=False)
    for i,t in enumerate(TARGETS):
        q=tables['integrated_evidence'];q=q[(q.Target==t)&q.Information_Group.isin(groups)];pos=np.arange(len(q));ax=axs[i,0];ax.barh(pos,q.Outer_SHAP_Contribution_pct_PooledAllFolds,color=blue);ax.set_yticks(pos,q.Information_Group,fontsize=7);ax.set_xlabel('Outer all-fold SHAP allocation (%)');title(ax,t)
        ax=axs[i,1];ax.set_yticks(pos,q.Information_Group,fontsize=7);ax.axvline(0,color=gray,lw=.5)
        for j,r in enumerate(q.itertuples()):
            if np.isfinite(r.PI_Delta_RMSE_Mean):ax.hlines(j,r.PI_P025,r.PI_P975,color=orange);ax.scatter(r.PI_Delta_RMSE_Mean,j,color=orange,s=16,marker='^' if r.PI_Perturbation_Mode=='Direct_Column' else 'o')
            else:ax.text(0,j,'NE',va='center',fontsize=7,color=gray)
        ax.set_xlabel('Outer PI delta RMSE (mg/L)\no: raw recompute; triangle: direct column');ax=axs[i,2];v=tables['ablation_evidence'];v=v[(v.Target==t)&v.Contrast_ID.isin(['Delta_M0','Delta_M1','Delta_H0','Delta_H1','Delta_Raw'])];ax.barh(v.Contrast_ID,v.Point_Delta_RMSE,color=[green if a>=0 else orange for a in v.Point_Delta_RMSE]);ax.axvline(0,color=gray,lw=.5);ax.set_xlabel('04 predictive increment (mg/L)')
    save(fig,'interpretation_ablation_evidence.png')
    return out

# ---------------- top-level validation and release ----------------
SHEETS=[('01_运行设置','config'),('02_模型解释对象','roles'),('03_模型预测复现','reproduction'),('04_SHAP实验配置','experiments'),('05_SHAP背景样本','background'),('06_SHAP解释样本','explain_samples'),('07_SHAP单变量统计','shap_importance'),('08_SHAP信息分组','shap_groups'),('09_SHAP背景规模敏感性','background_size'),('10_SHAP特征稳定性','feature_stability'),('11_SHAP组稳定性','group_stability'),('12_SHAP解释样本敏感性','sample_sensitivity'),('13_SHAP样本特征差异','sample_feature_delta'),('14_SHAP近似计算稳定性','approximation'),('15_SHAP锁定计算预算','budget'),('16_SHAP排名稳定性','rank_stability'),('17_外层SHAP特征汇总','outer_importance'),('18_外层SHAP信息组汇总','outer_groups'),('19_跨折SHAP排名比较','cross_rank'),('20_PI可评价性','pi_evaluable'),('21_训练相关矩阵','correlation_matrix'),('22_相关性及公式关系','correlation_edges'),('23_相关变量联合组','correlation_groups'),('24_PI分折重复结果','pi_repeats'),('25_PI分折汇总','pi_fold_summary'),('26_PI总体重复结果','pi_pooled_repeats'),('27_PI总体汇总','pi_summary'),('28_PI原始基准损失','pi_baseline'),('29_EN系数明细','coefficients'),('30_EN系数稳定性','coefficient_stability'),('31_SHAP与PI对照','shap_pi_comparison'),('32_综合解释证据','integrated_evidence'),('33_04消融证据参考','ablation_evidence'),('34_04基线检验参考','holm_reference'),('35_03外层性能参考','outer_performance_reference'),('36_解释模型性能','model_metrics'),('37_主图数据','plot_data'),('38_原始明细索引','detail_index'),('39_解释警告','warnings'),('40_方法与结果核查','checks')]


def verify_results(ctx,tables,audit,detail_files,quick=False):
    roles=tables['roles'];exp=tables['experiments'];bg=tables['background'];es=tables['explain_samples'];imp=tables['shap_importance'];grp=tables['shap_groups'];p=tables['pi_summary'];ev=tables['pi_evaluable'];bud=tables['budget']
    audit.check('每模型每角色唯一',not roles.duplicated(['Target','Outer_Fold','Interpretation_Role']).any())
    audit.check('每模型仅一主解释',exp[exp.Primary].groupby('Model_ID').size().eq(1).all() and set(exp[exp.Primary].Model_ID)==set(roles.Model_ID))
    audit.check('解释实验ID唯一',not exp.Experiment_ID.duplicated().any() and not imp.duplicated(['Experiment_ID','Feature']).any())
    audit.check('固定特征数与SHAP明细',sum(int(r.Explain_N)*len(imp[imp.Experiment_ID==r.Experiment_ID]) for r in exp.itertuples())==detail_files['shap']['Rows'])
    audit.check('PI明细与重复样本数',int(tables['pi_repeats'].N.sum())==sum(detail_files[k]['Rows'] for k in PI_PARTS))
    audit.check('全部SHAP有限',np.isfinite(imp.Mean_Abs_SHAP).all() and (imp.Mean_Abs_SHAP>=0).all())
    audit.check('NE无正式排名/数值',p[p.Evidence_Status=='NE'].Delta_RMSE_Mean.isna().all() and p[p.Evaluable_Fold_N<MIN_RANK_FOLDS].Formal_Rank.isna().all())
    audit.check('PI恒定无置换记录',not set(zip(ev[ev.Status!='Evaluable'].Model_ID,ev[ev.Status!='Evaluable'].PI_Type,ev[ev.Status!='Evaluable'].PI_Key))&set(zip(tables['pi_repeats'].Model_ID,tables['pi_repeats'].PI_Type,tables['pi_repeats'].PI_Key)))
    audit.check('Permutation SHAP最小预算',exp[exp.SHAP_Method=='Permutation_SHAP'].Cycles.ge(1 if quick else 5).all())
    for r in exp.itertuples():
        b=bg[bg.Experiment_ID==r.Experiment_ID];s=es[es.Experiment_ID==r.Experiment_ID];f=int(r.Outer_Fold);d=ctx['data'][r.Target]
        if f:w=next(w for w in ctx['outer_windows'] if int(w['Fold'])==f);tr,te=ctx['pre'].window_frames(d,w)
        else:tr=te=d
        audit.check(r.Experiment_ID+' 背景及解释时间/身份',len(b)==r.Background_Size and len(s)==r.Explain_N and b.Sample_ID.is_unique and s.Sample_ID.is_unique and set(b.Sample_ID)<=set(tr[ID]) and set(s.Sample_ID)<=set(te[ID]))
        if f and r.Experiment_Type=='Outer_test':audit.check(r.Experiment_ID+' 完整外层测试身份',set(s.Sample_ID.astype('int64'))==set(te[ID].astype('int64')))
        q=grp[(grp.Experiment_ID==r.Experiment_ID)&grp.Information_Group.isin(['Influent','Operation_Structure','History','Mechanism'])];z=q.Contribution_pct.dropna();audit.check(r.Experiment_ID+' 信息组比例',not len(z) or abs(z.sum()-100)<1e-8)
    for mid,q in exp.groupby('Model_ID'):
        if q.SHAP_Method.iloc[0]=='Permutation_SHAP':
            row=bud[bud.Model_ID==mid];audit.check(mid+' 预算记录唯一',len(row)==1);r=row.iloc[0];a=tables['approximation'];a=a[a.Model_ID==mid];cycles=[1,2] if quick else CYCLES;chosen=int(r.Selected_Cycles)
            audit.check(mid+' 预算阶梯完整',chosen in cycles[1:] and sorted(a.Cycles.unique())==[c for c in cycles if c<=chosen])
            for k in [c for c in cycles if c<=chosen]:
                z=a[a.Cycles==k];within=z[z.Comparison_Type=='Within_budget_seeds'];adj=z[z.Comparison_Type=='Adjacent_budget_same_seed'];has_previous=k!=cycles[0]
                audit.check(mid+' 双重比较覆盖 '+str(k),len(within)==3 and len(adj)==(3 if has_previous else 0) and set(zip(within.Seed_A,within.Seed_B))==set(combinations(PERM_SEEDS,2)) and (not has_previous or set(zip(adj.Seed_A,adj.Seed_B))=={(seed,seed) for seed in PERM_SEEDS}))
                passed=budget_selection(within.Stable.all(),adj.Stable.all(),has_previous)
                if k<chosen:audit.check(mid+' 不提前终止 '+str(k),not passed)
                else:audit.check(mid+' 最终预算判定',bool(r.Approximation_Stable)==passed and bool(r.Seed_Stable)==bool(within.Stable.all()) and bool(r.Adjacent_Budget_Stable)==bool(adj.Stable.all()) and (passed or k==cycles[-1]))
            for z in a.itertuples():
                ea=q[q.Experiment_ID==z.Experiment_A];eb=q[q.Experiment_ID==z.Experiment_B]
                audit.check(mid+' 预算配对 '+z.Experiment_A+' '+z.Experiment_B,len(ea)==len(eb)==1 and int(ea.iloc[0].Cycles)==z.Cycles_A and int(eb.iloc[0].Cycles)==z.Cycles_B and int(ea.iloc[0].Explanation_Seed)==z.Seed_A and int(eb.iloc[0].Explanation_Seed)==z.Seed_B and bg[bg.Experiment_ID==z.Experiment_A].Sample_ID.tolist()==bg[bg.Experiment_ID==z.Experiment_B].Sample_ID.tolist() and es[es.Experiment_ID==z.Experiment_A].Sample_ID.tolist()==es[es.Experiment_ID==z.Experiment_B].Sample_ID.tolist())
            audit.check(mid+' 正式解释使用锁定预算',q[q.Experiment_Type!='Approximation'].Cycles.eq(chosen).all())
        audit.check(mid+' 方法及锁定预算',q.SHAP_Method.nunique()==1 and q[q.Experiment_Type!='Approximation'].Cycles.nunique()==1)
        fixed=q[q.Experiment_Type.isin(['Background','Outer_test'])];first=set(es[es.Experiment_ID==fixed.Experiment_ID.iloc[0]].Sample_ID)
        audit.check(mid+' 背景对照固定解释集',all(set(es[es.Experiment_ID==e].Sample_ID)==first for e in fixed.Experiment_ID))
        for r in q[q.Experiment_Type=='All_samples'].itertuples():
            a=fixed[(fixed.Background_Requested==r.Background_Requested)&(fixed.Background_Seed==r.Background_Seed)];audit.check(r.Experiment_ID+' 样本数对照同背景',len(a)==1 and set(bg[bg.Experiment_ID==a.Experiment_ID.iloc[0]].Sample_ID)==set(bg[bg.Experiment_ID==r.Experiment_ID].Sample_ID))
    if not quick:
        for t in TARGETS:
            r=roles[(roles.Target==t)&(roles.Interpretation_Role=='Best_Raw_ML')];audit.check(t+' 主解释6个窗口',set(r.Outer_Fold)==set(range(6)))
            r=roles[(roles.Target==t)&(roles.Interpretation_Role=='Fixed_F2')];audit.check(t+' 固定F2五折',set(r.Outer_Fold)==set(range(1,6)))
            mid=roles[(roles.Target==t)&(roles.Outer_Fold==0)&(roles.Interpretation_Role=='Best_Raw_ML')].Model_ID.iloc[0];q=exp[(exp.Model_ID==mid)&(exp.Experiment_Type=='Background')];audit.check(t+' 全量背景15组',len(q)==15 and q.groupby('Background_Requested').size().to_dict()=={30:5,60:5,100:5} and q.Explain_N.eq(300).all())
            audit.check(t+' 全样本敏感性5组',len(exp[(exp.Model_ID==mid)&(exp.Experiment_Type=='All_samples')])==5)
        for mid in roles[roles.Outer_Fold>0].Model_ID.unique():audit.check(mid+' 外层3背景',len(exp[(exp.Model_ID==mid)&(exp.Experiment_Type=='Outer_test')])==3)


def aggregation_self_tests(a):
    """Regression fixtures for v1.0.0 denominator defect, including NE vs absence."""
    t='eff.TP';hist=[t+'_lag1',t+'_lag2',t+'_roll3'];roles=[];base=[];imp=[];grp=[];sizes=[2,3,4,5,6]
    for k,n in enumerate(sizes,1):
        fg='F3' if k==5 else 'F2';cols=INF+OP+hist+(MECH if fg=='F3' else []);meta={'Target':t,'Outer_Fold':k,'Model_ID':'aggregate_'+str(k),'Feature_Group':fg}
        roles.append({**meta,'Interpretation_Role':'Best_Raw_ML'});base.append({**meta,'N':n})
        for j,seed in enumerate(BG_SEEDS[:3]):
            # Two background experiments need not yield the same allocation.
            v=np.ones((n,len(cols)));v[:,0]=1+j
            f,g=summarize_shap_importance(v,np.zeros_like(v),cols,t);mm={**meta,'Experiment_Type':'Outer_test','Experiment_ID':meta['Model_ID']+'_'+str(j),'Background_Seed':seed,'Explain_N':n}
            imp.extend(f.assign(**mm).to_dict('records'));grp.extend(g.assign(**mm).to_dict('records'))
    rr,ii,gg,bb=map(pd.DataFrame,(roles,imp,grp,base));internal=Audit();fa,ga,ns=outer_shap_allocations(t,rr,ii,gg,bb,internal)
    mechanism=np.mean([900/(21+j) for j in range(3)])
    a.check('v1.0.1 unequal folds and mixed F2/F3 group denominator',close(ga['Mechanism']['conditional'],mechanism) and close(ga['Mechanism']['pooled'],mechanism*6/20) and ga['Mechanism']['available']==[5] and ga['Mechanism']['available_n']==6 and close(sum(ga[g]['pooled'] for g in PRIMARY_GROUPS),100))
    a.check('v1.0.1 feature structural absence and all-fold denominator',close(fa[MECH[0]]['pooled'],6/20) and close(fa[MECH[0]]['conditional'],1.) and fa[MECH[0]]['absent']==[1,2,3,4])
    a.check('v1.0.1 fold mean then weight',close(fa[INF[0]]['pooled'],2.) and close(ga['Operating']['pooled']+ga['Reactor_Structure']['pooled'],ga['Operation_Structure']['pooled']))
    # Single F2 role: entirely absent group has zero allocation, conditional NE.
    _,only,ns2=outer_shap_allocations(t,rr[rr.Outer_Fold==1],ii[ii.Outer_Fold==1],gg[gg.Outer_Fold==1],bb[bb.Outer_Fold==1],Audit(),expected_folds=(1,))
    a.check('v1.0.1 all-absent group not in model',only['Mechanism']['status']=='Not_in_model' and only['Mechanism']['pooled']==0 and pd.isna(only['Mechanism']['conditional']))
    def reject(label,fn):
        try:fn()
        except ValueError:a.check(label,True)
        else:a.check(label,False,'invalid input was accepted')
    bad=gg.copy();bad.loc[(bad.Outer_Fold==5)&(bad.Information_Group=='Mechanism'),'Contribution_pct']=np.nan
    reject('v1.0.1 present NaN rejected',lambda:outer_shap_allocations(t,rr,ii,bad,bb,Audit()))
    bad=gg.copy();bad.loc[(bad.Outer_Fold==1)&(bad.Information_Group=='Mechanism'),'Contribution_pct']=0.
    reject('v1.0.1 absent source zero rejected',lambda:outer_shap_allocations(t,rr,ii,bad,bb,Audit()))
    reject('v1.0.1 missing feature row rejected',lambda:outer_shap_allocations(t,rr,ii.iloc[1:],gg,bb,Audit()))
    bad=ii.copy();bad.loc[0,'Explain_N']=99
    reject('v1.0.1 inconsistent test denominator rejected',lambda:outer_shap_allocations(t,rr,bad,gg,bb,Audit()))
    pp=pd.DataFrame([{'Target':t,'Interpretation_Role':'Best_Raw_ML','PI_Key':MECH[0],'PI_Type':'Direct_Column','Pool_Scope':'All_role_folds','Perturbation_Mode':'Direct_Column','Total_N':20,'Pooled_N':20,'Role_Fold_N':5,'Evaluable_Fold_N':1,'Evaluable_N':6,'Evaluable_Folds_JSON':'[5]','Constant_Folds_JSON':'[]','Absent_Spec_Folds_JSON':'[1,2,3,4]','Evidence_Status':'Limited_evidence','Delta_RMSE_Mean':-.1,'Delta_RMSE_P025':-.2,'Delta_RMSE_P975':0.,'Formal_Rank':np.nan}])
    z=paired_pi_metadata(pp,t,MECH[0],'Direct_Column','Direct_Column',fa[MECH[0]],ns,Audit())
    a.check('v1.0.1 Direct PI metadata and negative effect',z['PI_Evaluable_N']==6 and z['PI_Total_N']==20 and z['PI_Perturbation_Mode']=='Direct_Column' and z['PI_Delta_RMSE_Mean']==-.1)
    reject('v1.0.1 wrong PI perturbation mode rejected',lambda:paired_pi_metadata(pp.assign(Perturbation_Mode='Raw_Recompute'),t,MECH[0],'Direct_Column','Direct_Column',fa[MECH[0]],ns,Audit()))
    reject('v1.0.1 wrong PI fold coverage rejected',lambda:paired_pi_metadata(pp.assign(Evaluable_N=7),t,MECH[0],'Direct_Column','Direct_Column',fa[MECH[0]],ns,Audit()))


def synthetic_pi_fixture():
    """Two small model shards: midpoint lies within the first row group, on a repeat boundary."""
    frames=[];repeats=[];identity={}
    for fold,n,nr in [(1,4,4),(2,3,2)]:
        ids=np.arange(100*fold+1,100*fold+1+n,dtype=np.int64);days=ids+50;identity[('eff.TP',fold)]=(ids,days);pieces=[]
        for r in range(1,nr+1):
            key=dict(Target='eff.TP',Outer_Fold=fold,Model_ID='synthetic_'+str(fold),PI_Type='Raw_Single',PI_Key='Inf.TP',Perturbation_Mode='Raw_Recompute',Repeat=r)
            ix=perm_indices(n,fold,r);repeats.append({**key,'N':n});pieces.append(pd.DataFrame({**key,'Sample_ID':ids,'Source_Sample_ID':ids[ix],'Calendar_Day':days,'Source_Calendar_Day':days[ix],'Value':np.arange(n,dtype=float)+r}))
        frames.append(pd.concat(pieces,ignore_index=True))
    return frames,pd.DataFrame(repeats),identity


def require_rejected(a,name,fn):
    try:fn()
    except (ValueError,FileNotFoundError):a.check(name,True);return
    a.check(name,False)


def revised_self_tests(a):
    cols=['Inf.TP','Aerobic_DO','eff.TP_lag1'];rng=np.random.default_rng(808);x=rng.normal(size=(12,3));v=x*np.array([3.,1.,.2]);imp,_=summarize_shap_importance(v,x,cols,'eff.TP')
    q=approximation_comparison(imp,imp,v,v,cols,'eff.TP');a.check('v2 equal SHAP budget comparison',q['Stable'] and q['Importance_Relative_Difference']==q['Max_Group_Share_Difference_pp']==q['Local_Mean_Abs_Difference']==0)
    v2=1.2*v;imp2,_=summarize_shap_importance(v2,x,cols,'eff.TP');q=approximation_comparison(imp,imp2,v,v2,cols,'eff.TP');a.check('v2 rank-only stable cannot pass magnitude criterion',q['Rank_Direction_Stable'] and not q['Stable'] and q['Importance_Relative_Difference']>BUDGET_REL_TOL)
    v3=v*np.array([1.,1.5,1.]);imp3,_=summarize_shap_importance(v3,x,cols,'eff.TP');q=approximation_comparison(imp,imp3,v,v3,cols,'eff.TP');a.check('v2 group-share change measured',q['Max_Group_Share_Difference_pp']>BUDGET_GROUP_PP_TOL and not q['Stable'])
    z=np.zeros_like(v);iz,_=summarize_shap_importance(z,x,cols,'eff.TP');q=approximation_comparison(iz,iz,z,z,cols,'eff.TP');a.check('v2 zero SHAP not-evaluable',not q['Stable'] and not q['Comparison_Evaluable'] and np.isnan(q['Max_Group_Share_Difference_pp']))
    a.check('v2 budget gate requires previous budget and both tests',not budget_selection(True,True,False) and not budget_selection(True,False,True) and not budget_selection(False,True,True) and budget_selection(True,True,True))
    # Exercise the actual budget loop, not just the isolated decision helper.
    class Sink:
        def __init__(self):self.n=0
        def write(self,d):self.n+=len(d)
    tr=pd.DataFrame({ID:np.arange(1,13),DAY:np.arange(1,13),DATE:pd.date_range('2024-01-01',periods=12),'eff.TP':x[:,0]+2})
    ex=tr.copy();ex[ID]+=12;ex[DAY]+=12;ex[DATE]+=pd.Timedelta(days=12)
    meta=dict(Target='eff.TP',Outer_Fold=1,Model_ID='synthetic_budget',Algorithm='SVR',Feature_Group='synthetic',Roles_JSON='[]')
    b={'Algorithm':'SVR','Feature_Columns':cols};xx=pd.DataFrame(x,columns=cols)
    ref=dict(train=tr,explain=ex,x=xx,raw=xx,train_x=xx,train_bounds=(1,12),explain_bounds=(13,24))
    for name,predict,expected in [('additive',lambda z:np.asarray(z)@np.array([3.,1.,.2]),10),('constant',lambda z:np.full(len(z),2.),20)]:
        rr=defaultdict(list);sink=Sink();ref['predict']=predict
        evaluate_shap_model(b,ref,meta,rr,sink,a,1);tables=collect(rr);r=tables['budget'].iloc[0];ap=tables['approximation']
        a.check('v2 actual budget loop '+name,int(r.Selected_Cycles)==expected and bool(r.Approximation_Stable)==(name=='additive') and len(ap[ap.Comparison_Type=='Adjacent_budget_same_seed'])==(3 if expected==10 else 6) and sink.n>0)
        if name=='constant':a.check('v2 maximum-budget non-evaluable warning retained',r.Stability_Status=='Not_evaluable' and len(tables['warnings'])==1)
    frames,rep,identity=synthetic_pi_fixture();expected={tuple(row[:-1]):int(row[-1]) for row in rep[PI_KEYS+['N']].itertuples(index=False,name=None)}
    a.check('v2 midpoint nearest complete repeat and tie',pi_split_boundary(rep.N)==12 and pi_split_boundary([3,4,3])==3)
    seen=set()
    for f in frames:validate_pi_group(f,expected,seen,identity)
    a.check('v2 PI ordered identity coverage',seen==set(expected))
    require_rejected(a,'v2 repeated PI group rejected',lambda:validate_pi_group(frames[0],expected,seen,identity))
    bad=frames[0].copy();bad.loc[0,'Sample_ID']=bad.loc[1,'Sample_ID'];require_rejected(a,'v2 duplicate PI sample rejected',lambda:validate_pi_group(bad,expected,set(),identity))
    require_rejected(a,'v2 incomplete PI repeat rejected',lambda:validate_pi_group(frames[0].iloc[1:],expected,set(),identity))
    bad=frames[0].copy();bad.loc[0,'Source_Sample_ID']=9999;require_rejected(a,'v2 wrong PI source rejected',lambda:validate_pi_group(bad,expected,set(),identity))
    h=model_identity_fields({'Feature_Columns':cols},1,tr,ex);h2=model_identity_fields({'Feature_Columns':cols[::-1]},0,tr,ex)
    a.check('v2 model stream and feature order identity',h['Stream_ID']=='Outer_Regression' and h2['Stream_ID']=='Full_Data_Frozen' and h['Feature_Order_Hash']!=h2['Feature_Order_Hash'] and h['Training_Sample_Hash']!=h['Explanation_Population_Hash'])


def self_tests():
    """Fast synthetic tests; no official model load, no project results written."""
    from sklearn.linear_model import ElasticNet
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR
    a=Audit();rng=np.random.default_rng(44);x=rng.normal(size=(40,4));y=x@np.array([1.,-2.,0.,.3])+1.;bg=x[:12];z=x[12:22];e=ElasticNet(alpha=1e-5,l1_ratio=.5).fit(x,y);b={'Algorithm':'ElasticNet','Estimators':[e],'Feature_Columns':['a','b','c','d']};p=make_ensemble_predictor(b)
    vl,bl,*_=calc_shap(b,p,bg,z,'Linear_SHAP',0,1,1);vp,bp,*_=calc_shap(b,p,bg,z,'Permutation_SHAP',5,1,2);a.check('Linear exact vs permutation',close(vl,vp) and close(bl,bp))
    r=[RandomForestRegressor(n_estimators=4,max_depth=3,random_state=i,n_jobs=1).fit(x,y) for i in range(5)];b={'Algorithm':'RandomForest','Estimators':r,'Feature_Columns':['a','b','c','d']};p=make_ensemble_predictor(b);vp,bp,*_=calc_shap(b,p,bg,z,'Permutation_SHAP',5,1,2);a.check('Five-member prediction',close(p(z),np.mean([m.predict(z) for m in r],axis=0)))
    try:
        vt,bt,*_=calc_shap(b,p,bg,z,'Tree_SHAP',0,1,1);a.check('Tree SHAP five member additivity',close(bt+vt.sum(1),p(z),2e-5))
    except Exception as exc:LOG.warning('Tree SHAP environment test failed; formal model will use explicit fallback: %s',exc)
    const=lambda z:np.full(len(z),2.);v,base=calculate_permutation_shap(const,bg,z,5,3,2);a.check('Constant output zero contribution',close(v,0) and base==2.)
    q=pd.DataFrame({DAY:np.arange(1,41),'eff.TP':y});i,l=stratified_sample_indices(q,'eff.TP',17,4);j,_=stratified_sample_indices(q,'eff.TP',17,4);a.check('Stratified sampling deterministic',len(i)==len(set(i))==17 and np.array_equal(i,j));a.check('All rows sampling',len(stratified_sample_indices(q,'eff.TP',100,4)[0])==40)
    f=pd.DataFrame({'a':np.arange(40),'b':-np.arange(40),'c':1.});g,edges,_=build_correlated_groups(f,['a','b','c']);a.check('Correlation graph and constant',g==[['a','b']] and len(edges)==1)
    ix=perm_indices(40,1,1);a.check('PI pairing permutation',np.array_equal(np.sort(ix),np.arange(40)) and np.array_equal(ix,perm_indices(40,1,1)))
    a.check('Negative PI retained',loss_metrics(1,1,4,4)['RMSE']-loss_metrics(4,4,4,4)['RMSE']<0)
    im,_=summarize_shap_importance(np.zeros((10,4)),z,['a','b','c','d'],'eff.TP');a.check('Zero SHAP no top5',not im.Top5.any())
    # Interaction function: exhaustive permutations yield exact marginal contributions.
    ff=lambda a:a[:,0]*a[:,1]+a[:,2];b2=np.zeros((1,3));x2=np.array([[2.,3.,4.]]);v,base=calculate_permutation_shap(ff,b2,x2,5,3);a.check('Antithetic interaction symmetry',close(v,[[3.,3.,4.]]) and base==0)
    # Pooled effect: one evaluable fold and one constant fold; not a zero-valued NE.
    meta={'Target':'eff.TP','Feature_Group':'F2','Algorithm':'SVR','Roles_JSON':'[]'};ev=[];rr=[];base=[];roles=[]
    for k in [1,2]:
        m={**meta,'Outer_Fold':k,'Model_ID':'m'+str(k)};roles.append({**m,'Interpretation_Role':'Best_Raw_ML'});base.append({**m,'N':2,'Sum_Y':2.,'Sum_Y2':4.,'Original_SSE':2.,'Original_SAE':2.});s={**m,'PI_Type':'Raw_Single','PI_Key':'a','Perturbation_Mode':'Raw_Recompute','Members_JSON':'["a"]','Status':'Evaluable' if k==1 else 'NE_Constant','N':2};ev.append(s)
        if k==1:
            for r in [1,2,3]:rr.append({**s,'Repeat':r,'Original_SSE':2.,'Original_SAE':2.,'Permuted_SSE':8.,'Permuted_SAE':4.,'Delta_RMSE':1.,'Delta_MAE':1.,'Delta_R2':-3.})
        ev.append({**s,'PI_Key':'b','Members_JSON':'["b"]','Status':'NE_Constant'})
    tables={'roles':pd.DataFrame(roles),'pi_evaluable':pd.DataFrame(ev),'pi_repeats':pd.DataFrame(rr),'pi_baseline':pd.DataFrame(base)};summarize_pooled_pi(tables,3,a);s=tables['pi_summary'];r=s[(s.PI_Key=='a')&(s.Pool_Scope=='All_role_folds')].iloc[0];a.check('Pooled sqrt not mean fold',close(r.Delta_RMSE_Mean,np.sqrt(10/4)-1) and pd.isna(r.Formal_Rank));a.check('Constant all NE',s[s.PI_Key=='b'].Delta_RMSE_Mean.isna().all())
    aggregation_self_tests(a);revised_self_tests(a)
    LOG.info('Synthetic tests passed: %d',len(a.rows));return a.rows


def load_interpretation_results(output_dir=OUTPUT_DIR,load_tables=True,verify_details=True):
    d=Path(output_dir);m=read_json(d/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Readback_Verified'] and m['Interface_Version']==INTERFACE_VERSION and m['Script_Version']==VERSION and m['Config']['Mode']=='FORMAL','08未正式发布');require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'],'08结果指纹错误');require(sha256_file(Path(__file__))==m['Fingerprints']['Model_Interpretation_Script_SHA256'],'08脚本指纹错误')
    verify_detail_manifest(d,m,verify_files=verify_details)
    if not load_tables:return m
    return pd.read_excel(d/WORKBOOK,sheet_name=['02_模型解释对象','15_SHAP锁定计算预算','17_外层SHAP特征汇总','27_PI总体汇总','29_EN系数明细','30_EN系数稳定性','32_综合解释证据'],engine='openpyxl'),m


def detail_output_self_test(fmt,audit):
    with tempfile.TemporaryDirectory(prefix='a2o08_detail_test_') as tmp:
        root=Path(tmp);units=[]
        for i in range(2):
            d=root/str(i);d.mkdir();w=DetailWriter(d/shard_name('shap',fmt),fmt)
            q=pd.DataFrame({'Model_ID':['test_'+str(i),'测试'],'Sample_ID':np.array([1,2],dtype=np.int64),'Value':[.125,-.375],'Flag':[True,False]})
            w.write(q);w.write(q.iloc[:1]);w.close();units.append((d,{'shap':{'File':w.path.name,'Rows':3,'SHA256':sha256_file(w.path)}}))
        result=combine_shards(units,'shap',root/('merged.'+fmt),fmt);audit.check('明细格式预检及读回',result['Rows']==6 and result['Readback_Verified'])
    if fmt=='parquet':parquet_split_self_test(audit)


def parquet_split_self_test(audit):
    """Executed before every formal run in user's pyarrow environment, and with --self-test."""
    import pyarrow as pa,pyarrow.parquet as pq
    with tempfile.TemporaryDirectory(prefix='a2o08_split_test_') as tmp:
        root=Path(tmp);units=[];frames,rep,identity=synthetic_pi_fixture()
        for i,frame in enumerate(frames):
            d=root/str(i);d.mkdir();w=DetailWriter(d/'pi.parquet','parquet');w.write(frame);w.close();units.append((d,{'pi':{'File':w.path.name,'Rows':w.n,'SHA256':sha256_file(w.path)}}))
        records=split_pi_shards(units,root,rep,audit,identity)
        merged=pa.concat_tables([pq.read_table(root/records[k]['File']) for k in PI_PARTS]);original=pa.Table.from_pandas(pd.concat(frames,ignore_index=True),preserve_index=False)
        audit.check('v2 two Parquets recover full original stream',records[PI_PARTS[0]]['Rows']==12 and records[PI_PARTS[1]]['Rows']==10 and merged.equals(original,check_metadata=False))
        dummy=units[0][0]/'pi.parquet';shap=root/DETAIL_NAMES['shap'];shutil.copyfile(dummy,shap);pf=pq.ParquetFile(shap);records['shap']=parquet_record(shap,pf.schema_arrow,pf.metadata.num_rows,1,'shap');pf.close()
        m={'Detail_Files':records,'Logical_Datasets':logical_detail_datasets(records)};verify_detail_manifest(root,m);audit.check('v2 split manifest valid',True)
        part=root/DETAIL_NAMES['pi_part02'];backup=part.with_suffix('.bak');part.rename(backup)
        require_rejected(audit,'v2 missing PI partition rejected',lambda:verify_detail_manifest(root,m));backup.rename(part)
        with part.open('ab') as f:f.write(b'bad')
        require_rejected(audit,'v2 changed PI partition rejected',lambda:verify_detail_manifest(root,m))


def verify_summary_readback(book,tables):
    for name,key in [('31_SHAP与PI对照','shap_pi_comparison'),('32_综合解释证据','integrated_evidence')]:
        expected=tables[key].reset_index(drop=True);actual=pd.read_excel(book,sheet_name=name,engine='openpyxl',keep_default_na=False)
        require(list(actual.columns)==list(expected.columns) and len(actual)==len(expected),'修订表读回结构 '+name)
        for c in expected.columns:
            if pd.api.types.is_numeric_dtype(expected[c]):
                require(close(pd.to_numeric(actual[c].replace('',np.nan),errors='raise'),expected[c],1e-10),'修订表读回数值 '+name+' '+c)
            else:
                require(actual[c].astype(str).tolist()==expected[c].fillna('').astype(str).tolist(),'修订表读回文本 '+name+' '+c)


def write_run_status(out,status,error=None):
    out.mkdir(parents=True,exist_ok=True)
    data={'Run_Status':status,'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat(),'Readback_Verified':False,'Run_From_Scratch':True}
    if error is not None:data['Error']=str(error)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=out,prefix='08_status_',suffix='.tmp',delete=False) as f:
        tmp=Path(f.name);json.dump(data,f,ensure_ascii=False,indent=2)
    try:os.replace(tmp,out/MANIFEST)
    finally:
        if tmp.exists():tmp.unlink()


def run(args):
    out=Path(args.root).resolve()/'outputs'/'08_model_interpretation'
    # Exclusive guard against concurrent formal writers. A hard-kill may leave the guard;
    # remove only after confirming no 08 process is running.
    out.mkdir(parents=True,exist_ok=True);lock=out/'.08_running.lock'
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('08运行锁已存在；确认没有08进程后才可手动删除 '+str(lock))
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(str(os.getpid()))
        write_run_status(out,'RUNNING')
        try:return run_full(args)
        except BaseException as exc:
            write_run_status(out,'FAILED',exc);raise
    finally:lock.unlink()


def run_full(args):
    require(args.detail_format=='parquet','正式08固定Parquet输出；CSV仅用于显式 --self-test')
    start=time.perf_counter();versions=check_dependencies(args.detail_format);audit=Audit();audit.rows.extend(self_tests());detail_output_self_test(args.detail_format,audit)
    root=Path(args.root).resolve();out=root/'outputs'/'08_model_interpretation';out.mkdir(parents=True,exist_ok=True)
    LOG.info('[1/5] Check formal 01–07 lineage and 24 original packages')
    ctx=load_project_context(root,audit,versions);ctx['paths']['Model_Interpretation_Script_SHA256']=Path(__file__).resolve();ctx['hashes']['Model_Interpretation_Script_SHA256']=sha256_file(__file__)
    config={'Mode':'FORMAL','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Targets':TARGETS,'Background_Sizes':BG_SIZES,'Background_Seeds':BG_SEEDS,'Stratification':'calendar-span time tertiles and observed-concentration tertiles; proportional largest remainder, no replacement','Main_Explain_N':MAIN_N,'Explain_Sample_Seed':EXPLAIN_SEED,'Outer_Background_N':MAIN_BG,'Outer_Background_Seeds':BG_SEEDS[:3],'Permutation_Seeds':PERM_SEEDS,'Permutation_Cycles':CYCLES,'Permutation_Budget':'cycles*(2p+1); shared forward/reverse paths; endpoints cached','Rank_Stability_Rho':RANK_RHO,'Top5_Overlap_Fraction':.8,'Direction_Rho_Threshold':DIRECTION_RHO,'PI_Seed':PI_SEED,'PI_Repeats':REPEATS,'PI_Min_Evaluable_Folds':MIN_RANK_FOLDS,'Correlation_Threshold':RHO,'Near_Zero':ZERO,'Detail_Format':args.detail_format,'SHAP_Background_Semantics':'interventional finite empirical background; no causal meaning','SHAP_Tree_Fallback':'entire model to Permutation_SHAP, explicitly logged','PI_Main':'raw perturbation then recalculate mechanism; within fold only','PI_Interval':'empirical repeat range, not sampling confidence interval','PI_Absent_Spec':'all-role pool leaves folds with no matching spec unperturbed; conditional pool uses evaluable folds only','History_Single_PI_Limitation':'individual lag permutation can disrupt history dependencies; History group preserves row-level relation','SHAP_Feature_Masking_Limitation':'interventional masking may break feature formula and empirical dependence; not causal','Refit_Count':0,'Synthetic_Test_Fits':'self-test fixtures only; excluded from formal model fitting count','Figure_DPI':DPI,'Figures_Enabled':True,'SHAP_Outer_Aggregation':'arithmetic mean within fold across backgrounds, then test-N weighted all-role folds; structural absence zero allocation only; conditional mean separately','Run_From_Scratch':True,'Parallel_Jobs':args.jobs,'Permutation_Seed_Stability':'rank, top5, direction, magnitude and group shares','Adjacent_Budget_Stability':'same seed, same background and explanation rows; 5 to 10, if needed 10 to 20','Budget_Relative_Importance_Tolerance':BUDGET_REL_TOL,'Budget_Group_Share_Tolerance_pp':BUDGET_GROUP_PP_TOL,'Minimum_Locked_Cycles':10,'Local_Difference':'diagnostic only; not a local convergence guarantee','PI_Partition':'two files; nearest half row count at complete repeat boundary','Actual_Computation_Dependency':'01-06; 03/05 frozen models; 07 v2 verified as project gate only','Model_Identity_Hash':'SHA256 canonical JSON of sample ID/calendar day/date; feature order separately'}
    signature={**ctx['hashes'],'Config_Fingerprint':fingerprint(config),'Dependency_Versions':versions};allrows=defaultdict(list);units=[]
    with tempfile.TemporaryDirectory(prefix='08_work_',dir=out) as temp,threadpool_limits(limits=1):
        stage=Path(temp)
        LOG.info('[2/5] Reproduce models; SHAP and out-of-sample PI')
        for t in TARGETS:
            for fold in range(6):
                LOG.info('%s %s',t,'FULL' if fold==0 else 'fold'+str(fold));package,train,ex,roles,rows=load_interpretation_models(ctx,t,fold,audit);extend(allrows,rows)
                for mid in dict.fromkeys(roles.values()):
                    b=package['Models'][mid];meta={'Target':t,'Outer_Fold':fold,'Model_ID':mid,'Algorithm':b['Algorithm'],'Feature_Group':b['Feature_Group'],'Roles_JSON':jsonstr([r for r,m in roles.items() if m==mid]),**model_identity_fields(b,fold,train,ex)};ref=build_explanation_reference(ctx,b,train,ex,package,fold,audit)
                    # EN coefficients of selected interpretation models; fixed F2 five folds included.
                    directory=stage/'units'/mid;directory.mkdir(parents=True,exist_ok=True)
                    LOG.info('  %s | %s (%d features)',mid,b['Algorithm'],len(b['Feature_Columns']));rr,cc,files=run_model(ctx,b,ref,meta,directory,args.detail_format,args.jobs)
                    extend(allrows,rr);audit.rows.extend(cc);units.append((directory,files))
                # Preserve coefficients for any other EN model already in the package, without additional SHAP/PI.
                for mid,b in package['Models'].items():
                    if mid in roles.values() or b['Algorithm']!='ElasticNet':continue
                    ref=build_explanation_reference(ctx,b,train,ex,package,fold,audit);meta={'Target':t,'Outer_Fold':fold,'Model_ID':mid,'Algorithm':b['Algorithm'],'Feature_Group':b['Feature_Group'],'Roles_JSON':jsonstr([r for r,m in package['Role_Mapping'].items() if m==mid]+['Coefficient_only']),**model_identity_fields(b,fold,train,ex)};extract_en_coefficients(b,ref,meta,allrows,audit)
                del package
        LOG.info('[3/5] Aggregate SHAP stability and pooled PI; stream detail files')
        tables=collect(allrows);summarize_shap_stability(tables);summarize_pooled_pi(tables,REPEATS,audit);summarize_coefficients(tables);integrate_interpretation_evidence(ctx,tables,audit)
        attach_model_identities(tables,audit)
        identity={}
        for t in TARGETS:
            for w in ctx['outer_windows']:
                _,te=ctx['pre'].window_frames(ctx['data'][t],w);identity[(t,int(w['Fold']))]=(te[ID].to_numpy(np.int64),te[DAY].to_numpy(np.int64))
        details={'shap':combine_shards(units,'shap',stage/DETAIL_NAMES['shap'],args.detail_format)}
        details.update(split_pi_shards(units,stage,tables['pi_repeats'],audit,identity))
        datasets=logical_detail_datasets(details)
        verify_detail_manifest(stage,{'Detail_Files':details,'Logical_Datasets':datasets})
        verify_results(ctx,tables,audit,details);audit.check('输入运行期间未变',all(sha256_file(v)==ctx['hashes'][k] for k,v in ctx['paths'].items()))
        tables['detail_index']=pd.DataFrame([{**r,'Columns':jsonstr(r['Columns']),'Data_Types':jsonstr(r['Data_Types']),'Kind':k,'Logical_Total_Rows':datasets[r['Logical_Dataset']]['Rows']} for k,r in details.items()]);tables['config']=pd.DataFrame([{'Key':k,'Value':jsonstr(v) if isinstance(v,(list,dict)) else v} for k,v in config.items()]+[{'Key':k,'Value':jsonstr(v) if isinstance(v,dict) else v} for k,v in signature.items()]);tables['checks']=pd.DataFrame(audit.rows)
        LOG.info('[4/5] Generate figures');figures=draw_figures(stage/'figures',tables);require(len(figures)==20 and len({r['file'] for r in figures})==20,'正式图件数量错误')
        LOG.info('[5/5] Export and read back Excel');sheets=[]
        for name,key in SHEETS:
            d=tables.get(key,pd.DataFrame(columns=['No_Records']));require(not d.columns.duplicated().any(),'重复列 '+name);sheets.append((name,d))
        require(not(set(tables)-{k for _,k in SHEETS}),'未导出的表 '+str(set(tables)-{k for _,k in SHEETS}))
        book=stage/WORKBOOK;ctx['n']._write_workbook(book,sheets);ctx['freeze'].verify_excel(book,sheets);verify_summary_readback(book,tables)
        manifest={'Run_Status':'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':datetime.now(timezone.utc).isoformat(),'Config':config,'Config_Fingerprint':fingerprint(config),'Fingerprints':signature,'Input_Paths':{k:str(v) for k,v in ctx['paths'].items()},'Workbook_SHA256':sha256_file(book),'Output_Workbook':str(out/WORKBOOK),'Model_Refit_Count':0,'Model_Package_Count':24,'Unique_Explained_Model_Count':int(tables['roles'].Model_ID.nunique()),'SHAP_Experiment_Count':len(tables['experiments']),'PI_Repeat_Count':len(tables['pi_repeats']),'Detail_Files':details,'Logical_Datasets':datasets,'Worksheet_Rows':{name:len(d) for name,d in sheets},'Check_Count':len(audit.rows),'Readback_Verified':True,'Readback_Scope':'Excel dimensions and all small tables including 14/15/38; sheets 31/32 all cells explicitly; large tables endpoints/counts; all detail parquet row groups; PI complete repetition/source identity','Dependency_Versions':versions,'Figures':figures,'Elapsed_Seconds':time.perf_counter()-start,'Resume_Enabled':False,'Resumed_Units':0,'Parallel_Jobs':args.jobs}
        (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        for rel in [WORKBOOK]+[r['File'] for r in details.values()]+[r['file'] for r in figures]:
            p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,p)
        verify_detail_manifest(out,manifest)
        legacy=out/'permutation_predictions.parquet'
        if legacy.is_file():legacy.unlink()
        os.replace(stage/MANIFEST,out/MANIFEST)
    LOG.info('SUCCESS | no refitting | %d checks | %s',len(audit.rows),out);return manifest


def main():
    parser=argparse.ArgumentParser(description='08 model interpretation and feature stability');parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1));parser.add_argument('--detail-format',choices=['parquet','csv.gz'],default='parquet');parser.add_argument('--self-test',action='store_true',help='Synthetic tests only, no official model load or output')
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout,force=True)
    try:
        require(1<=args.jobs<=4,'--jobs须为1至4');
        if args.self_test:
            a=Audit();a.rows.extend(self_tests());detail_output_self_test(args.detail_format,a);LOG.info('Self-test including detail format: %d passed',len(a.rows))
        else:run(args)
    except (Exception,KeyboardInterrupt):LOG.exception('08 failed; no new SUCCESS manifest published');sys.exit(1)


if __name__=='__main__':main()
