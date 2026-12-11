# -*- coding: utf-8 -*-
"""A2O 03：嵌套扩展时间验证（回归）。独立运行；也可供05/06/07导入。

正式运行: python 03_nested_validation.py
可选: --jobs 4 --resume --no-figures --inner-format csv.gz
--smoke-test 为隔离的功能测试：仅TP/外层第1折/每算法首个配置，
默认输出03_nested_validation_smoke；永不发布正式SUCCESS。
正式默认完整搜索、重新计算、不读取旧结果、不删除旧文件。
依赖: numpy pandas scikit-learn xgboost joblib threadpoolctl openpyxl
       xlsxwriter matplotlib pyarrow（默认Parquet；csv.gz模式不要求pyarrow）。
公开接口：load_preprocessing_module、build_parameter_grid、build_model、calc_metrics、
run_inner_search、fit_model_bundle、predict_model_bundle、load_fold_package、
load_nested_results。普通字典模型包；导入不运行主程序。
本程序仅使用02正式动态基础表。主预测为逐次获得实测历史出水的单步条件预测，
不是多步递推、因果干预或独立外部验证。外层测试结果不参与当折模型选择。
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

VERSION = 'A2O_03_nested_validation_v1.0.0'
INTERFACE_VERSION = 'A2O_nested_validation_interface_v1'
PROJECT_ROOT = Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
INPUT_DIR = PROJECT_ROOT / 'outputs' / '02_preprocessing'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / '03_nested_validation'
PREPROCESS_SCRIPT = PROJECT_ROOT / 'scripts' / '02_preprocessing.py'
WORKBOOK_NAME = 'A2O_嵌套时间验证结果.xlsx'
MANIFEST_NAME = 'nested_validation_manifest.json'
ID, DATE, DAY = '样本序号', 'Date', 'Calendar_Day'
TARGETS = ['eff.TP', 'eff.TN', 'eff.NH4+-N', 'eff.COD']
SHORT = dict(zip(TARGETS, ['TP','TN','NH4','COD']))
GROUPS = ['F0','F1','F2','F3','H-only']
ALGORITHMS = ['ElasticNet','SVR','GPR','RandomForest','XGBoost','MLP']
STOCHASTIC = ['RandomForest','XGBoost','MLP']
SEEDS = [20261629,20268539,20276021,20283623,20291633]
BASELINES = ['lag1','roll3']
FIXED_ALGO = dict(zip(TARGETS,['SVR','SVR','ElasticNet','ElasticNet']))
LIMITS = dict(zip(TARGETS,[.5,15.,5.,50.]))
TOL = 1e-10
SHORTLIST_N = 3
BASELINE_TOLERANCE = 1.01
DPI = 600
LOG = logging.getLogger('A2O.nested_validation')


def check_dependencies(inner_format='parquet'):
    pkgs = {'numpy':'numpy','pandas':'pandas','scikit-learn':'sklearn',
            'xgboost':'xgboost','joblib':'joblib','threadpoolctl':'threadpoolctl',
            'openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib'}
    if inner_format == 'parquet': pkgs['pyarrow']='pyarrow'
    versions, errors = {'Python':platform.python_version()}, []
    for p,m in pkgs.items():
        try:
            import_module(m); versions[p]=version(p)
        except Exception as e: errors.append((p,str(e)))
    if errors:
        raise RuntimeError('依赖缺失或导入失败：\n'+'\n'.join(f'{p}: {e}' for p,e in errors)
            + f'\n当前解释器: {sys.executable}\n安装: "{sys.executable}" -m pip install '
            + ' '.join(p for p,_ in errors)
            + '\n若仅缺少pyarrow，可显式使用 --inner-format csv.gz；不改变计算方法。')
    return versions

# CLI启动时先检查依赖，再加载第三方库，避免训练后才发现不能写出。
if __name__ == '__main__':
    _startup_parser=argparse.ArgumentParser(add_help=False)
    _startup_parser.add_argument('--inner-format',choices=['parquet','csv.gz'],default='parquet')
    _startup_args,_unknown=_startup_parser.parse_known_args()
    if not any(x in sys.argv[1:] for x in ['-h','--help']):
        try: STARTUP_VERSIONS=check_dependencies(_startup_args.inner_format)
        except Exception as exc:
            print(f'ERROR | {exc}',file=sys.stderr);sys.exit(1)

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed, parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,Matern
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from openpyxl import load_workbook


def require(condition,message):
    if not bool(condition): raise ValueError(message)


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def jsonstr(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def fingerprint(obj): return hashlib.sha256(jsonstr(obj).encode('utf-8')).hexdigest()


def same(a,b,tol=1e-11):
    return np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=tol,rtol=tol,equal_nan=True)


def utcnow(): return datetime.now(timezone.utc).isoformat()


def load_preprocessing_module(path=PREPROCESS_SCRIPT):
    path=Path(path).resolve();require(path.is_file(),f'缺少02公共脚本: {path}')
    name='a2o_preprocessing_'+sha256_file(path)[:16]
    spec=importlib.util.spec_from_file_location(name,str(path))
    require(spec is not None and spec.loader is not None,'02模块无法导入')
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    require(mod.INTERFACE_VERSION=='A2O_preprocessing_interface_v1','02接口版本不兼容')
    require(list(mod.TARGETS)==TARGETS and list(mod.FEATURE_GROUPS)==GROUPS,'02目标或特征组不一致')
    return mod


def build_parameter_grid(smoke=False):
    """稳定的预定义候选ID；不依赖任何观测或旧模型排名。"""
    spaces={
      'ElasticNet':{'alpha':[.0001,.0003,.001,.003,.01,.03,.1,.3,1.], 'l1_ratio':[.1,.3,.5,.7,.9]},
      'SVR':{'C':[.3,1,3,10,30],'epsilon':[.01,.05,.10],'gamma':['scale',.01,.03]},
      'GPR':{'kernel_type':['RBF','Matern'],'length_scale':[1,2,5],'alpha':[.001,.01]},
      'RandomForest':{'n_estimators':[300,600],'max_depth':[None,6,12],'min_samples_leaf':[1,3,5],
                      'min_samples_split':[2,5],'max_features':[.7,1.]},
      'XGBoost':{'n_estimators':[200,500],'max_depth':[2,3],'learning_rate':[.03,.05,.10],
                 'subsample':[.8,1.],'colsample_bytree':[.8,1.]},
      'MLP':{'hidden_layer_sizes':[[8],[16],[32],[16,8],[32,16]],'activation':['relu','tanh'],
             'alpha':[.0001,.001,.01],'learning_rate_init':[.0003,.001]}}
    fixed={'ElasticNet':{'max_iter':50000,'selection':'cyclic','tol':1e-4,'fit_intercept':True},
           'SVR':{'kernel':'rbf','tol':1e-3,'max_iter':-1,'shrinking':True,'cache_size':100},
           'GPR':{'constant_value':1.,'nu':1.5,'optimizer':None,'normalize_y':True},
           'RandomForest':{'n_jobs':1,'criterion':'squared_error','bootstrap':True},
           'XGBoost':{'n_jobs':1,'reg_lambda':1.,'objective':'reg:squarederror','verbosity':0,'tree_method':'hist'},
           'MLP':{'batch_size':32,'max_iter':1000,'n_iter_no_change':30,'early_stopping':False,
                  'solver':'adam','shuffle':True,'tol':1e-4}}
    result={}
    for a,s in spaces.items():
        result[a]=[{'Algorithm':a,'Candidate_ID':f'{a}_{i:03d}', 'Params':{**dict(zip(s,vals)),**fixed[a]}}
                   for i,vals in enumerate(itertools.product(*s.values()),1)]
    require([len(result[a]) for a in ALGORITHMS]==[45,45,12,72,48,60],'网格数量错误')
    return {a:v[:1] for a,v in result.items()} if smoke else result


def build_model(algorithm,params,seed=None):
    p=dict(params)
    if algorithm=='ElasticNet': return ElasticNet(**p)
    if algorithm=='SVR': return SVR(**p)
    if algorithm=='GPR':
        typ=p.pop('kernel_type'); length=p.pop('length_scale'); nu=p.pop('nu'); constant=p.pop('constant_value')
        k=RBF(length_scale=length,length_scale_bounds='fixed') if typ=='RBF' else Matern(length_scale=length,length_scale_bounds='fixed',nu=nu)
        return GaussianProcessRegressor(kernel=ConstantKernel(constant,constant_value_bounds='fixed')*k,**p)
    require(seed is not None and int(seed) in SEEDS,'随机算法必须使用预设种子')
    if algorithm=='RandomForest': return RandomForestRegressor(random_state=int(seed),**p)
    if algorithm=='XGBoost': return XGBRegressor(random_state=int(seed),**p)
    if algorithm=='MLP':
        p['hidden_layer_sizes']=tuple(p['hidden_layer_sizes']);return MLPRegressor(random_state=int(seed),**p)
    raise ValueError(f'未知算法：{algorithm}')


def calc_metrics(y,p):
    """严格覆盖全部规定样本才评价；失败预测不剔除后计算。残差=预测-实测。"""
    y=np.asarray(y,dtype=float).reshape(-1);p=np.asarray(p,dtype=float).reshape(-1)
    require(len(y)==len(p) and len(y)>0 and np.isfinite(y).all(),'评价样本或目标异常')
    valid=np.isfinite(p);n=len(y);ok=bool(valid.all())
    d={'N':n,'Valid_Prediction_N':int(valid.sum()),'Prediction_Coverage':float(valid.mean()),
       'Negative_Prediction_N':int(np.sum(valid & (p<0))),'Metric_Status':'SUCCESS' if ok else 'FAILED',
       'RMSE':np.nan,'MAE':np.nan,'R2':np.nan,'Bias':np.nan,'Residual_P5':np.nan,
       'Residual_P50':np.nan,'Residual_P95':np.nan,'SSE':np.nan,'SAE':np.nan}
    if ok:
        e=p-y; sse=float(np.dot(e,e));sae=float(np.abs(e).sum());sst=float(np.dot(y-y.mean(),y-y.mean()))
        d.update(RMSE=float(np.sqrt(sse/n)),MAE=sae/n,R2=(1-sse/sst if n>1 and sst>0 else np.nan),
                 Bias=float(e.mean()),Residual_P5=float(np.quantile(e,.05)),Residual_P50=float(np.quantile(e,.5)),
                 Residual_P95=float(np.quantile(e,.95)),SSE=sse,SAE=sae)
    return d


def _metric_equal(a,b):
    return all(same([a[k]],[b[k]]) for k in ['N','Valid_Prediction_N','Prediction_Coverage','Negative_Prediction_N','RMSE','MAE','R2','Bias','Residual_P5','Residual_P50','Residual_P95','SSE','SAE'])


def rank_valid(rows):
    """RMSE容差组以当轮最小值为锚点，避免非传递的两两近似比较。"""
    remain=[r for r in rows if r.get('Metric_Status')=='SUCCESS' and np.isfinite(r.get('RMSE',np.nan))]
    ordered=[]
    while remain:
        m=min(r['RMSE'] for r in remain)
        tie=[r for r in remain if r['RMSE']<=m+TOL]
        tie.sort(key=lambda r:(r['MAE'],r.get('Feature_N',0),r['Candidate_ID'],r.get('Algorithm',''),r.get('Feature_Group','')))
        ordered+=tie;ids={id(r) for r in tie};remain=[r for r in remain if id(r) not in ids]
    return ordered


def choose_baseline(rows):
    require(len(rows)==2 and all(r['Metric_Status']=='SUCCESS' for r in rows),'历史基线不完整')
    a=next(r for r in rows if r['Algorithm']=='lag1'); b=next(r for r in rows if r['Algorithm']=='roll3')
    return a if a['RMSE']<=b['RMSE']+TOL else b


def select_predictor(best_ml,baseline_rows):
    b=choose_baseline(baseline_rows);emin=min(best_ml['RMSE'],*(r['RMSE'] for r in baseline_rows))
    return b if b['RMSE']<=BASELINE_TOLERANCE*emin else best_ml


def model_id(target,outer_fold,group,algorithm,cid):
    return f'{SHORT[target]}_fold{outer_fold:02d}_{group}_{algorithm}_{cid}'


def meta(target,outer_fold,group,candidate,feature_n):
    a,c=candidate['Algorithm'],candidate['Candidate_ID']
    return {'Target':target,'Outer_Fold':outer_fold,'Feature_Group':group,'Algorithm':a,'Candidate_ID':c,
            'Model_ID':model_id(target,outer_fold,group,a,c),'Feature_N':feature_n,'Params_JSON':jsonstr(candidate['Params'])}


def _fit_one(algorithm,params,seed,x,y,xv):
    start=time.perf_counter();model=None;pred=np.full(len(xv),np.nan);error='';caught=[];nit=np.nan;loss=np.nan
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with threadpool_limits(limits=1):
                model=build_model(algorithm,params,seed);model.fit(x,y)
                z=np.asarray(model.predict(xv),dtype=float).reshape(-1)
            require(len(z)==len(xv) and np.isfinite(z).all(),'预测长度不符或含非有限值')
            pred=z
        if hasattr(model,'n_iter_'): nit=int(np.max(np.atleast_1d(model.n_iter_)))
        if hasattr(model,'loss_'): loss=float(model.loss_);loss=loss if np.isfinite(loss) else np.nan
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}';model=None
    msgs=[f'{w.category.__name__}: {w.message}' for w in caught]
    info={'Fit_Status':'FAILED' if error else 'SUCCESS','Fit_Seconds':time.perf_counter()-start,
          'Warning_N':len(msgs),'Warnings':' | '.join(msgs)[:30000], 'Error':error[:30000],
          'Actual_Iterations':nit,'Training_Loss':loss}
    return pred,info,model


def fit_predict_candidate(candidate,seed,arrays):
    """独立并行任务：同一候选/种子依次拟合三个内层折，不传递外层测试数据。"""
    results=[]
    for x,y,xv in arrays:
        p,info,_=_fit_one(candidate['Algorithm'],candidate['Params'],seed,x,y,xv)
        results.append((p,info))
    return results


def _arrays(splits):
    return [(s['prep']['X_train'].to_numpy(dtype=float),s['prep']['y_train'],s['prep']['X_valid'].to_numpy(dtype=float)) for s in splits]


def _dates(s): return pd.to_datetime(s).dt.strftime('%Y-%m-%d').to_numpy()


def _prepare_windows(pre,frame,target,group,windows,strategy):
    result=[]
    for w in windows:
        tr,va=pre.window_frames(frame,w)
        require(len(tr)>=2 and len(va)>=1,f'{target}/{group}: 时间窗口样本不足 {w}')
        p=pre.prepare_split(tr,va,target,group,strategy=strategy)
        require(p['feature_columns']==pre.get_feature_columns(target,group),'特征列顺序不一致')
        require(tr[DAY].max()<=w['Train_End']<va[DAY].min() and va[DAY].max()<=w['Test_End'],'折时间泄漏')
        require(set(p['train_ids']).isdisjoint(p['valid_ids']),'折样本重叠')
        require(np.isfinite(p['X_train'].to_numpy()).all() and np.isfinite(p['X_valid'].to_numpy()).all(),'预处理矩阵非有限')
        result.append({'window':w,'train':tr,'valid':va,'prep':p})
    return result


def _window_metadata(s,outer_fold,inner_fold,target):
    w,tr,va=s['window'],s['train'],s['valid']
    return {'Target':target,'Outer_Fold':outer_fold,'Inner_Fold':inner_fold,
            'Train_Start_Day':w['Train_Start'],'Train_End_Day':w['Train_End'],
            'Test_Start_Day':w['Test_Start'],'Test_End_Day':w['Test_End'],
            'Train_Start':str(tr[DATE].iloc[0].date()),'Train_End':str(tr[DATE].iloc[-1].date()),
            'Test_Start':str(va[DATE].iloc[0].date()),'Test_End':str(va[DATE].iloc[-1].date()),
            'Train_N':len(tr),'Test_N':len(va),'Train_Target_Variance':float(tr[target].var(ddof=0)),
            'Test_Target_Variance':float(va[target].var(ddof=0)),
            'Train_ID_Fingerprint':fingerprint([int(x) for x in tr[ID]]),'Test_ID_Fingerprint':fingerprint([int(x) for x in va[ID]])}


def _append_frame(rows,df,extra):
    if len(df): rows.extend(df.assign(**extra).to_dict('records'))


def record_preprocessing(tables,s,target,group,outer_fold,inner_fold,first_group=False):
    p=s['prep'];w=s['window'];prefix={'Target':target,'Outer_Fold':outer_fold,'Inner_Fold':inner_fold,'Feature_Group':group}
    _append_frame(tables['imputation'],p['imputation_summary'],prefix)
    for role in ['train','valid']:_append_frame(tables['imputation_detail'],p[role+'_audit'],prefix)
    state=p['state'];sc=state['scaler']
    for j,c in enumerate(p['feature_columns']):
        tables['scaler'].append({**prefix,'Feature_Index':j+1,'Feature':c,'Mean':float(sc.mean_[j]),'Variance':float(sc.var_[j]),'Scale':float(sc.scale_[j]),
            'Training_N':len(p['train_ids']),'Is_Constant':int(sc.var_[j]==0),'Near_Zero_Variance':int(sc.var_[j]<=1e-12),
            'Strategy':state['strategy'],'Train_ID_Fingerprint':fingerprint([int(x) for x in p['train_ids']])})
    require(same(sc.mean_,p['X_train_unscaled'].to_numpy().mean(axis=0)) and same(sc.var_,p['X_train_unscaled'].to_numpy().var(axis=0)), 'Scaler非训练集统计')
    if first_group:
        tables['windows'].append(_window_metadata(s,outer_fold,inner_fold,target))
        for role,f in [('Train',s['train']),('Test' if inner_fold==0 else 'Validation',s['valid'])]:
            for i,d,day in zip(f[ID],_dates(f[DATE]),f[DAY]):
                tables['samples'].append({'Target':target,'Outer_Fold':outer_fold,'Inner_Fold':inner_fold,'Role':role,'Sample_ID':int(i),'Date':d,'Calendar_Day':int(day)})

# 预测明细统一字段；Inner_Fold=0表示外层，Seed为明确字符串，不混淆单种子/集成。
PRED_STR=['Target','Feature_Group','Algorithm','Candidate_ID','Model_ID','Model_Role','Stage','Seed','Date','Stage_ID','Operation_Block_ID','Operation_Combination_ID','Train_Start','Train_End','Physical_Prediction_Flag','Fit_Status']
PRED_INT=['Outer_Fold','Inner_Fold','Sample_ID','Calendar_Day','Train_Start_Day','Train_End_Day','History_Source_ID','History_Age_Days','Imputation_Flag']
PRED_FLOAT=['Observed','Predicted','Lag1_Predicted','Roll3_Predicted','Residual','Actual_Exceedance','Predicted_Exceedance']
PRED_COLUMNS=PRED_STR+PRED_INT+PRED_FLOAT


def prediction_frame(s,m,p,stage,seed,inner_fold,status='SUCCESS',role='Structure_Best',baseline=False):
    f=s['valid'];w=s['window'];target=m['Target'];y=f[target].to_numpy(dtype=float);p=np.asarray(p,dtype=float)
    require(len(p)==len(y),'预测行数不匹配');valid=np.isfinite(p)
    out={k:m[k] for k in ['Target','Feature_Group','Algorithm','Candidate_ID','Model_ID','Outer_Fold']}
    out.update(Model_Role=role,Stage=stage,Seed=str(seed),Date=_dates(f[DATE]),
        Stage_ID=f['Stage_ID'].fillna('').astype(str).to_numpy() if 'Stage_ID' in f else '',
        Operation_Block_ID=f['Operation_Block_ID'].fillna('').astype(str).to_numpy(),
        Operation_Combination_ID=f['Operation_Combination_ID'].fillna('').astype(str).to_numpy(),
        Train_Start=str(s['train'][DATE].iloc[0].date()),Train_End=str(s['train'][DATE].iloc[-1].date()),
        Physical_Prediction_Flag=np.where(~valid,'Nonfinite',np.where(p<0,'Negative','Valid')),Fit_Status=status,
        Inner_Fold=int(inner_fold),Sample_ID=f[ID].to_numpy(dtype=np.int64),Calendar_Day=f[DAY].to_numpy(dtype=np.int64),
        Train_Start_Day=int(w['Train_Start']),Train_End_Day=int(w['Train_End']),History_Source_ID=f.Lag1_Source_ID.to_numpy(dtype=np.int64),
        History_Age_Days=f.Lag1_Age_Days.to_numpy(dtype=np.int64),
        Imputation_Flag=np.zeros(len(f),dtype=np.int64) if baseline else s['prep']['valid_flags']['Imputation_Flag'].to_numpy(dtype=np.int64),
        Observed=y,Predicted=p,Lag1_Predicted=f[target+'_lag1'].to_numpy(dtype=float),Roll3_Predicted=f[target+'_roll3'].to_numpy(dtype=float),
        Residual=p-y,Actual_Exceedance=(y>LIMITS[target]).astype(float),Predicted_Exceedance=np.where(valid,(p>LIMITS[target]).astype(float),np.nan))
    return pd.DataFrame(out,columns=PRED_COLUMNS)


class InnerSink:
    """按块写入Parquet，或显式选用gzip CSV；不在内存保留数百万行。每折独立分片。"""
    def __init__(self,path,fmt):
        self.path=Path(path);self.fmt=fmt;self.frames=[];self.buffer_n=0;self.count=0;self.writer=None;self.schema=None
        if fmt=='parquet':
            import pyarrow as pa
            import pyarrow.parquet as pq
            self.pa,self.pq=pa,pq
            self.schema=pa.schema([(x,pa.string()) for x in PRED_STR]+[(x,pa.int64()) for x in PRED_INT]+[(x,pa.float64()) for x in PRED_FLOAT])
            self.writer=pq.ParquetWriter(str(path),self.schema,compression='snappy',use_dictionary=PRED_STR)
        else:
            self.writer=gzip.open(path,'wt',encoding='utf-8',newline='',compresslevel=4)
            # 分片不写表头；最终合并时仅写一次。
    def add(self,df):
        require(list(df.columns)==PRED_COLUMNS,'内层预测字段不一致')
        self.frames.append(df);self.buffer_n+=len(df);self.count+=len(df)
        if self.buffer_n>=50000:self.flush()
    def flush(self):
        if not self.frames:return
        d=pd.concat(self.frames,ignore_index=True)
        if self.fmt=='parquet': self.writer.write_table(self.pa.Table.from_pandas(d,schema=self.schema,preserve_index=False,safe=True),row_group_size=50000)
        else:d.to_csv(self.writer,index=False,header=False,float_format='%.17g',lineterminator='\n')
        self.frames=[];self.buffer_n=0
    def close(self):
        if self.writer is not None:
            try:self.flush()
            finally:self.writer.close();self.writer=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def _merge_inner(shards,dest,fmt,expected):
    if fmt=='parquet':
        import pyarrow.parquet as pq
        schema=pq.ParquetFile(str(shards[0])).schema_arrow
        with pq.ParquetWriter(str(dest),schema,compression='snappy',use_dictionary=PRED_STR) as out:
            for src in shards:
                f=pq.ParquetFile(str(src));require(f.schema_arrow.equals(schema),'内层分片schema不一致')
                for batch in f.iter_batches(batch_size=50000):
                    import pyarrow as pa
                    out.write_table(pa.Table.from_batches([batch],schema=schema))
        f=pq.ParquetFile(str(dest));require(f.metadata.num_rows==expected and f.schema_arrow.names==PRED_COLUMNS,'Parquet读回行数或字段不符')
    else:
        with gzip.open(dest,'wt',encoding='utf-8',newline='') as f:csv.writer(f).writerow(PRED_COLUMNS)
        # gzip支持多成员连续流；各分片没有表头。
        with Path(dest).open('ab') as out:
            for src in shards:
                with Path(src).open('rb') as f:shutil.copyfileobj(f,out,1024*1024)
        with gzip.open(dest,'rt',encoding='utf-8',newline='') as f:
            reader=csv.reader(f);require(next(reader)==PRED_COLUMNS,'压缩CSV表头不符')
            require(sum(1 for _ in reader)==expected,'压缩CSV读回行数不符')


def _log_warning(tables,m,stage,inner_fold,seed,info):
    if info['Warning_N'] or info['Fit_Status']!='SUCCESS':
        tables['warnings'].append({**m,'Stage':stage,'Inner_Fold':inner_fold,'Seed':str(seed),**info})


def _summarize_run(splits,m,results,stage,seed,tables,sink,table_key):
    yy=[];pp=[];fold_metrics=[]
    for i,(s,(p,info)) in enumerate(zip(splits,results),1):
        y=s['prep']['y_valid'];metric=calc_metrics(y,p);row={**m,'Stage':stage,'Inner_Fold':i,'Seed':str(seed),**metric,**info}
        tables[table_key].append(row);_log_warning(tables,m,stage,i,seed,info)
        if sink is not None:sink.add(prediction_frame(s,m,p,stage,seed,i,info['Fit_Status'],role='Inner_Candidate'))
        yy.append(y);pp.append(p);fold_metrics.append(metric)
    r={**m,'Stage':stage,'Inner_Fold':0,'Seed':str(seed),**calc_metrics(np.concatenate(yy),np.concatenate(pp))}
    r['Fold_RMSE_SD']=float(np.std([x['RMSE'] for x in fold_metrics],ddof=1)) if len(fold_metrics)>1 and all(x['Metric_Status']=='SUCCESS' for x in fold_metrics) else np.nan
    r['Fit_Seconds']=float(sum(x[1]['Fit_Seconds'] for x in results));r['Warning_N']=int(sum(x[1]['Warning_N'] for x in results))
    if r['Metric_Status']=='SUCCESS':
        require(same([r['SSE'],r['SAE']],[sum(x['SSE'] for x in fold_metrics),sum(x['SAE'] for x in fold_metrics)]),'内层合并误差复算失败')
    return r


def _ensemble_results(seed_results):
    ens=[]
    for i in range(len(seed_results[0])):
        ps=[s[i][0] for s in seed_results];infos=[s[i][1] for s in seed_results]
        ok=all(a['Fit_Status']=='SUCCESS' for a in infos)
        p=np.mean(np.stack(ps),axis=0) if ok else np.full(len(ps[0]),np.nan)
        ens.append((p,{'Fit_Status':'SUCCESS' if ok else 'FAILED','Fit_Seconds':0.,'Warning_N':0,'Warnings':'',
                       'Error':'' if ok else '至少一个集成成员失败','Actual_Iterations':np.nan,'Training_Loss':np.nan}))
    return ens


def _baseline_candidate(name):return {'Algorithm':name,'Candidate_ID':name,'Params':{}}


def _baseline_rows(splits,target,outer_fold,tables,sink):
    pooled=[]
    for name in BASELINES:
        m=meta(target,outer_fold,'Historical_Baseline',_baseline_candidate(name),1 if name=='lag1' else 3)
        yall=[];pall=[]
        for i,s in enumerate(splits,1):
            y=s['valid'][target].to_numpy(dtype=float);p=s['valid'][target+'_'+name].to_numpy(dtype=float)
            tables['baseline_inner'].append({**m,'Inner_Fold':i,'Seed':'rule',**calc_metrics(y,p)})
            if sink is not None:sink.add(prediction_frame(s,m,p,'inner_baseline','rule',i,role='Historical_Baseline',baseline=True))
            yall.append(y);pall.append(p)
        r={**m,'Inner_Fold':0,'Seed':'rule',**calc_metrics(np.concatenate(yall),np.concatenate(pall))};pooled.append(r);tables['baseline_inner'].append(r)
    return pooled


def choose_roles(selected,baseline_rows):
    """仅接受内层汇总表。额外Best_Fg用于不依赖外层排名的特征组比较。"""
    all_best=rank_valid(selected);require(len(all_best)>0,'无有效机器学习配置')
    best=all_best[0];raw=next(r for r in all_best if r['Feature_Group']!='H-only');hist=next(r for r in all_best if r['Feature_Group']=='H-only')
    b=choose_baseline(baseline_rows);pred=select_predictor(best,baseline_rows)
    roles={'Best_ML':best,'Best_Raw_ML':raw,'Best_H_only_ML':hist,'Best_Historical_Baseline':b,'Selected_Predictor':pred}
    for g in GROUPS:roles['Best_'+g]=next(r for r in all_best if r['Feature_Group']==g)
    return roles


def run_inner_search(pre,frame,target,calendar_days,train_end,outer_fold=0,grid=None,parallel=None,sink=None,strategy='linear_median'):
    """后续05/06/07可复用：仅使用day<=train_end的训练前缀。
    返回 selected（30个结构最优）、roles、baseline_rows、tables。没有外层预测/拟合。
    sink=None时不保存全部内层预测；仍完整评价和保存指标。grid默认正式282配置。
    """
    if grid is None:grid=build_parameter_grid()
    prefix=frame.loc[frame[DAY]<=train_end].copy().reset_index(drop=True)
    require(len(prefix)>=2 and prefix[DAY].max()<=train_end,'训练前缀无效')
    windows=pre.make_time_windows(calendar_days,train_end=train_end)
    tables=defaultdict(list);selected=[];baseline_rows=None
    for gi,g in enumerate(GROUPS):
        splits=_prepare_windows(pre,prefix,target,g,windows,strategy)
        for i,s in enumerate(splits,1):record_preprocessing(tables,s,target,g,outer_fold,i,first_group=gi==0)
        if gi==0:baseline_rows=_baseline_rows(splits,target,outer_fold,tables,sink)
        arrays=_arrays(splits);n_features=len(splits[0]['prep']['feature_columns'])
        for a in ALGORITHMS:
            candidates=grid[a];seed=SEEDS[0] if a in STOCHASTIC else None
            tasks=[(c,seed) for c in candidates]
            results=(parallel(delayed(fit_predict_candidate)(c,z,arrays) for c,z in tasks) if parallel is not None else [fit_predict_candidate(c,z,arrays) for c,z in tasks])
            initial=[];initial_map={};cand_map={c['Candidate_ID']:c for c in candidates}
            for c,rr in zip(candidates,results):
                m=meta(target,outer_fold,g,c,n_features);label=str(seed) if seed is not None else 'deterministic'
                r=_summarize_run(splits,m,rr,'inner_initial',label,tables,sink,'initial_fold')
                initial.append(r);initial_map[c['Candidate_ID']]=rr
            ranked=rank_valid(initial)
            ranks={r['Candidate_ID']:i for i,r in enumerate(ranked,1)}
            for r in initial:tables['initial_summary'].append({**r,'Initial_Rank':ranks.get(r['Candidate_ID'],np.nan)})
            require(len(ranked)>0,f'{target}/fold{outer_fold}/{g}/{a}: 无完整有效候选；不得跳过结构')
            if a not in STOCHASTIC:
                best=dict(ranked[0]);best['Selection_Stage']='inner_initial';best['Seed_RMSE_SD']=np.nan
            else:
                shortlist=ranked[:SHORTLIST_N];extra_tasks=[]
                for i,r in enumerate(shortlist,1):
                    tables['shortlist'].append({**r,'Shortlist_Rank':i});c=cand_map[r['Candidate_ID']]
                    extra_tasks.extend((c,z) for z in SEEDS[1:])
                extra_results=(parallel(delayed(fit_predict_candidate)(c,z,arrays) for c,z in extra_tasks) if parallel is not None else [fit_predict_candidate(c,z,arrays) for c,z in extra_tasks])
                more={(c['Candidate_ID'],z):rr for (c,z),rr in zip(extra_tasks,extra_results)};review=[]
                for r in shortlist:
                    cid=r['Candidate_ID'];c=cand_map[cid];m=meta(target,outer_fold,g,c,n_features)
                    seed_results=[initial_map[cid]]+[more[(cid,z)] for z in SEEDS[1:]]
                    seed_summaries=[{**r,'Stage':'inner_seed_review','Seed':str(SEEDS[0]),'Reused_Initial_Seed':True}]
                    # 初筛种子不重复写预测、不重复训练；复核表仍保留其指标。
                    for j,(s,(p,info)) in enumerate(zip(splits,seed_results[0]),1):
                        tables['seed_review'].append({**m,'Stage':'inner_seed_review','Inner_Fold':j,'Seed':str(SEEDS[0]),'Reused_Initial_Seed':True,**calc_metrics(s['prep']['y_valid'],p),**info})
                    for z,rr in zip(SEEDS[1:],seed_results[1:]):
                        start=len(tables['seed_review'])
                        sr=_summarize_run(splits,m,rr,'inner_seed_review',str(z),tables,sink,'seed_review')
                        for row in tables['seed_review'][start:]:row['Reused_Initial_Seed']=False
                        seed_summaries.append({**sr,'Reused_Initial_Seed':False})
                    tables['seed_review'].extend(seed_summaries)
                    ens=_ensemble_results(seed_results)
                    er=_summarize_run(splits,m,ens,'inner_ensemble','ensemble',tables,sink,'ensemble_review')
                    er['Seed_N']=len(SEEDS);er['Initial_Rank']=ranks[cid]
                    for k in ['RMSE','MAE','R2']:
                        vals=[q[k] for q in seed_summaries]
                        er['Seed_'+k+'_Mean']=float(np.mean(vals)) if np.isfinite(vals).all() else np.nan
                        er['Seed_'+k+'_SD']=float(np.std(vals,ddof=1)) if np.isfinite(vals).all() else np.nan
                    require((er['Metric_Status']=='SUCCESS')==all(q['Metric_Status']=='SUCCESS' for q in seed_summaries),'种子集成覆盖错误')
                    tables['ensemble_review'].append(er);review.append(er)
                rr=rank_valid(review);require(len(rr)>0,f'{target}/fold{outer_fold}/{g}/{a}: 入围配置均未完成五种子评价')
                best=dict(rr[0]);best['Selection_Stage']='inner_ensemble'
            best['Params']=cand_map[best['Candidate_ID']]['Params'];selected.append(best)
            LOG.info('%s fold%02d %s %s: %d配置，有效%d，终选%s，内层RMSE %.6g',target,outer_fold,g,a,len(candidates),len(ranked),best['Candidate_ID'],best['RMSE'])
    require(len(selected)==30 and baseline_rows is not None,'结构选择不完整')
    roles=choose_roles(selected,baseline_rows)
    tables['selected'].extend([{k:v for k,v in r.items() if k!='Params'} for r in selected])
    emin=min(roles['Best_ML']['RMSE'],*(r['RMSE'] for r in baseline_rows))
    for role,r in roles.items():
        tables['roles'].append({**{k:v for k,v in r.items() if k!='Params'},'Model_Role':role,'Min_Predictor_RMSE':emin,
                                'Baseline_Tolerance_Upper':BASELINE_TOLERANCE*emin,'Selected_By':'inner_only'})
    return {'selected':selected,'roles':roles,'baseline_rows':baseline_rows,'tables':tables}

# ======================== 外层拟合、统一模型包 ========================
def fit_model_bundle(pre,train,selection,strategy='linear_median',fingerprints=None):
    """通用最终拟合接口（05/06/07可调用）。仅用train，返回普通字典。
    selection来自run_inner_search的selected/roles；baseline包不拟合Scaler。
    """
    target=selection['Target'];g=selection['Feature_Group'];a=selection['Algorithm']
    pre.validate_identity(train)
    bundle={'Interface_Version':INTERFACE_VERSION,'Model_ID':selection['Model_ID'],'Target':target,'Feature_Group':g,
            'Algorithm':a,'Candidate_ID':selection['Candidate_ID'],'Params':selection.get('Params',json.loads(selection['Params_JSON'])),
            'Train_Sample_IDs':[int(x) for x in train[ID]],'Train_Date_Range':[str(train[DATE].iloc[0].date()),str(train[DATE].iloc[-1].date())],
            'Train_End_Day':int(train[DAY].max()),'Fingerprints':dict(fingerprints or {}),'Preprocessor_State':None,
            'Feature_Columns':[],'Seeds':[],'Estimators':[],'Fit_Info':[]}
    if a in BASELINES:
        bundle['Feature_Columns']=[target+'_'+a];return bundle
    state=pre.fit_split_preprocessor(train,target,g,strategy=strategy)
    x=pre.transform_split_data(train,state,training=True)['X'].to_numpy(dtype=float);y=train[target].to_numpy(dtype=float)
    bundle['Preprocessor_State']=state;bundle['Feature_Columns']=list(state['feature_columns'])
    seeds=SEEDS if a in STOCHASTIC else [None]
    for z in seeds:
        # 使用训练期输入作拟合后数值核查，不以拟合指标选模型。
        _,info,est=_fit_one(a,bundle['Params'],z,x,y,x)
        require(info['Fit_Status']=='SUCCESS',f"{bundle['Model_ID']} 最终拟合失败：{info['Error']}")
        bundle['Estimators'].append(est);bundle['Seeds'].append(z);bundle['Fit_Info'].append(info)
    return bundle


def predict_model_bundle(pre,bundle,frame,return_members=False,training=False):
    """统一预测接口；推理/响应场景training=False，训练身份复现须明确training=True。"""
    require(bundle['Interface_Version']==INTERFACE_VERSION,'模型包接口不兼容')
    a=bundle['Algorithm'];t=bundle['Target']
    if a in BASELINES:
        p=frame[t+'_'+a].to_numpy(dtype=float);require(np.isfinite(p).all(),'基线预测缺失')
        return {'Predicted':p,'Members':{},'Imputation_Flag':np.zeros(len(frame),dtype=int)} if return_members else p
    require(bundle['Feature_Columns']==pre.get_feature_columns(t,bundle['Feature_Group']),'模型输入白名单不一致')
    require(bundle['Seeds']==(SEEDS if a in STOCHASTIC else [None]),'模型包种子规则不一致')
    require(len(bundle['Estimators'])==len(bundle['Seeds']),'模型包成员数量不一致')
    result=pre.transform_split_data(frame,bundle['Preprocessor_State'],training=training);x=result['X'].to_numpy(dtype=float)
    members={}
    with threadpool_limits(limits=1):
        for z,est in zip(bundle['Seeds'],bundle['Estimators']):
            p=np.asarray(est.predict(x),dtype=float).reshape(-1)
            require(len(p)==len(frame) and np.isfinite(p).all(),'模型包预测长度或有限性异常')
            members[str(z) if z is not None else 'deterministic']=p
    p=np.mean(np.stack(list(members.values())),axis=0)
    return {'Predicted':p,'Members':members,'Imputation_Flag':result['imputation_flags']['Imputation_Flag'].to_numpy(dtype=int)} if return_members else p


def evaluate_outer_fold(pre,frame,target,window,search,model_path,fingerprints,strategy='linear_median'):
    """先锁定search内层选择结果；随后才读取外层测试特征/目标进行固定模型评价。"""
    of=window['Fold'];tables=search['tables'];chosen=search['selected'];roles=search['roles']
    require(len(chosen)==30 and len({r['Model_ID'] for r in chosen})==30,'外层待拟合结构不完整')
    # 角色已由内层确定；记录指纹以验证外层测试没有修改选择。
    role_map={k:v['Model_ID'] for k,v in roles.items()};selection_hash=fingerprint(role_map)
    keep=set(role_map.values())|{r['Model_ID'] for r in chosen if r['Algorithm']==FIXED_ALGO[target]}
    package={'Interface_Version':INTERFACE_VERSION,'Script_Version':VERSION,'Target':target,'Outer_Fold':of,
             'Stream_ID':'outer_regression','Fingerprints':fingerprints,'Window':window,'Role_Mapping':role_map,
             'Selection_Fingerprint':selection_hash,'Models':{}}
    outer_frames=[];member_frames=[];baseline_frames=[]
    for gi,g in enumerate(GROUPS):
        s=_prepare_windows(pre,frame,target,g,[window],strategy)[0]
        record_preprocessing(tables,s,target,g,of,0,first_group=gi==0)
        p=s['prep'];x=p['X_train'].to_numpy(dtype=float);xv=p['X_valid'].to_numpy(dtype=float);y=p['y_train'];yv=p['y_valid']
        if gi==0:
            for name in BASELINES:
                r=next(r for r in search['baseline_rows'] if r['Algorithm']==name)
                pred=s['valid'][target+'_'+name].to_numpy(dtype=float)
                baseline_frames.append(prediction_frame(s,r,pred,'outer_baseline','rule',0,role='Historical_Baseline',baseline=True))
                package['Models'][r['Model_ID']]=fit_model_bundle(pre,s['train'],r,strategy,fingerprints)
        for r in [q for q in chosen if q['Feature_Group']==g]:
            a=r['Algorithm'];seeds=SEEDS if a in STOCHASTIC else [None];members=[];estimators=[];infos=[]
            for z in seeds:
                pr,info,est=_fit_one(a,r['Params'],z,x,y,xv)
                label=str(z) if z is not None else 'deterministic'
                m={k:r[k] for k in ['Target','Outer_Fold','Feature_Group','Algorithm','Candidate_ID','Model_ID','Feature_N','Params_JSON']}
                _log_warning(tables,m,'outer_fit',0,label,info)
                tables['outer_fit'].append({**m,'Inner_Fold':0,'Stage':'outer_fit','Seed':label,**calc_metrics(yv,pr),**info})
                require(info['Fit_Status']=='SUCCESS',f"外层模型拟合失败（不得依据测试结果改选）{r['Model_ID']} seed={label}: {info['Error']}")
                members.append(pr);estimators.append(est);infos.append(info)
                if a in STOCHASTIC: member_frames.append(prediction_frame(s,r,pr,'outer_member',label,0,role='Structure_Best'))
            pred=np.mean(np.stack(members),axis=0);label='ensemble' if a in STOCHASTIC else 'deterministic'
            outer_frames.append(prediction_frame(s,r,pred,'outer_main',label,0,role='Structure_Best'))
            if r['Model_ID'] in keep:
                package['Models'][r['Model_ID']]={'Interface_Version':INTERFACE_VERSION,'Model_ID':r['Model_ID'],'Target':target,
                    'Feature_Group':g,'Algorithm':a,'Candidate_ID':r['Candidate_ID'],'Params':r['Params'],
                    'Train_Sample_IDs':[int(i) for i in s['train'][ID]],'Train_Date_Range':[str(s['train'][DATE].iloc[0].date()),str(s['train'][DATE].iloc[-1].date())],
                    'Train_End_Day':int(s['train'][DAY].max()),'Fingerprints':fingerprints,'Preprocessor_State':p['state'],
                    'Feature_Columns':p['feature_columns'],'Seeds':list(seeds),'Estimators':estimators,'Fit_Info':infos}
        LOG.info('%s fold%02d %s 外层6结构拟合完成',target,of,g)
    outer=pd.concat(outer_frames,ignore_index=True);members=pd.concat(member_frames,ignore_index=True);baseline=pd.concat(baseline_frames,ignore_index=True)
    require(fingerprint(role_map)==selection_hash,'外层过程修改了内层选择')
    require(set(package['Models'])==keep|{r['Model_ID'] for r in search['baseline_rows']},'保存模型角色范围不正确')
    for key,bundle in package['Models'].items():
        bundle['Model_Roles']=[role for role,mid in role_map.items() if mid==key]
        if bundle['Algorithm']==FIXED_ALGO[target]:bundle['Model_Roles'].append('Fixed_Algorithm_Ablation')
    # 只保存必要的外层模型；初筛/复核模型不持久化。
    joblib.dump(package,model_path,compress=3)
    restored=joblib.load(model_path);test=pre.window_frames(frame,window)[1];all_pred=pd.concat([outer,baseline],ignore_index=True)
    max_diff=0.
    require(restored['Selection_Fingerprint']==selection_hash,'模型包选择指纹读回失败')
    for key,bundle in restored['Models'].items():
        q=all_pred.loc[all_pred.Model_ID==key].sort_values('Calendar_Day')
        require(q.Sample_ID.tolist()==test[ID].tolist(),'模型包测试身份不匹配')
        result=predict_model_bundle(pre,bundle,test,return_members=True);pr=result['Predicted']
        require(same(pr,q.Predicted),'模型包读回预测与外层结果不一致')
        max_diff=max(max_diff,float(np.max(np.abs(pr-q.Predicted.to_numpy()))))
        if bundle['Algorithm'] in STOCHASTIC:
            for z,p in result['Members'].items():
                qq=members.loc[(members.Model_ID==key)&(members.Seed==z)].sort_values('Calendar_Day')
                require(qq.Sample_ID.tolist()==test[ID].tolist() and same(p,qq.Predicted),'单种子模型包读回不一致')
    tables['outer_predictions']=outer.to_dict('records');tables['outer_members']=members.to_dict('records');tables['outer_baseline']=baseline.to_dict('records')
    tables['packages'].append({'Target':target,'Outer_Fold':of,'File':'models/'+Path(model_path).name,'SHA256':sha256_file(model_path),
        'Saved_Model_N':len(restored['Models']),'Selection_Fingerprint':selection_hash,'Role_Mapping_JSON':jsonstr(role_map),
        'Model_IDs_JSON':jsonstr(sorted(restored['Models'])),'Readback_MaxAbsDiff':max_diff,'Readback_Verified':True})
    return tables


# ======================== 输出、独立汇总及核查 ========================
def _metrics_from_df(d):return calc_metrics(d.Observed.to_numpy(dtype=float),d.Predicted.to_numpy(dtype=float))


def _role_predictions(outer,base,roles):
    full=pd.concat([outer,base],ignore_index=True)
    lookup={mid:d for mid,d in full.groupby('Model_ID',sort=False)}
    frames=[]
    for r in roles.itertuples(index=False):
        require(r.Model_ID in lookup,'角色指向不存在的外层预测')
        d=lookup[r.Model_ID].copy();d['Model_Role']=r.Model_Role;frames.append(d)
    return pd.concat(frames,ignore_index=True)


def aggregate_outer_predictions(outer,base,roles):
    rp=_role_predictions(outer,base,roles)
    allp=pd.concat([outer,base,rp],ignore_index=True)
    # 结构及基线保留各自算法；角色跨折可能使用不同算法/特征组，按角色汇总。
    allp['Comparison_ID']=np.where(allp.Model_Role.isin(['Structure_Best','Historical_Baseline']),
                                 allp.Feature_Group+'|'+allp.Algorithm,allp.Model_Role)
    fold=[];pooled=[]
    for keys,d in allp.groupby(['Target','Model_Role','Comparison_ID','Outer_Fold'],sort=False):
        t,r,c,f=keys;fold.append({'Target':t,'Model_Role':r,'Comparison_ID':c,'Outer_Fold':f,
             'Feature_Group':d.Feature_Group.iloc[0],'Algorithm':d.Algorithm.iloc[0],'Candidate_ID':d.Candidate_ID.iloc[0],
             **_metrics_from_df(d)})
    for keys,d in allp.groupby(['Target','Model_Role','Comparison_ID'],sort=False):
        t,r,c=keys;ff=[x for x in fold if (x['Target'],x['Model_Role'],x['Comparison_ID'])==keys]
        require(not d.Sample_ID.duplicated().any(),'合并外层评价样本重复')
        pooled.append({'Target':t,'Model_Role':r,'Comparison_ID':c,'Fold_N':len(ff),
             'Feature_Group':d.Feature_Group.iloc[0] if d.Feature_Group.nunique()==1 else 'Varies_by_fold',
             'Algorithm':d.Algorithm.iloc[0] if d.Algorithm.nunique()==1 else 'Varies_by_fold',
             **_metrics_from_df(d),'Fold_RMSE_Mean':float(np.mean([q['RMSE'] for q in ff])),
             'Fold_RMSE_SD':float(np.std([q['RMSE'] for q in ff],ddof=1)) if len(ff)>1 else np.nan})
    return pd.DataFrame(fold),pd.DataFrame(pooled),rp


def baseline_improvements(fold,pooled):
    rows=[]
    for label,tab in [('Outer_Fold',fold),('Pooled',pooled)]:
        for t in tab.Target.unique():
            d=tab.loc[tab.Target==t]
            scopes=list(d.Outer_Fold.unique()) if label=='Outer_Fold' else [0]
            for f in scopes:
                q=d.loc[d.Outer_Fold==f] if label=='Outer_Fold' else d
                for role in ['Best_ML','Best_Raw_ML','Best_H_only_ML','Selected_Predictor']:
                    a=q.loc[q.Model_Role==role].iloc[0]
                    for b in BASELINES+['Best_Historical_Baseline']:
                        z=q.loc[(q.Model_Role=='Historical_Baseline')&(q.Algorithm==b)] if b in BASELINES else q.loc[q.Model_Role==b]
                        require(len(z)==1,'基线汇总身份错误');z=z.iloc[0]
                        delta=z.RMSE-a.RMSE
                        rows.append({'Target':t,'Scope':label,'Outer_Fold':f,'Model_Role':role,'Baseline':b,'N':int(a.N),
                             'Model_RMSE':a.RMSE,'Baseline_RMSE':z.RMSE,'Delta_RMSE':delta,'Delta_MAE':z.MAE-a.MAE,
                             'Relative_RMSE_Improvement_pct':100*delta/z.RMSE if z.RMSE>0 else np.nan,'Better':int(delta>0),
                             'Note':'描述性比较；统计检验在04执行'})
    return pd.DataFrame(rows)


def verify_results(tables,data,windows,grid,targets,smoke,inner_n):
    """从模型选择明细、逐样本外层预测及固定时间边界复核；失败不发布SUCCESS。"""
    checks=[]
    def check(name,condition,detail=''):
        checks.append({'Check':name,'Status':'PASS' if bool(condition) else 'FAIL','Detail':str(detail)})
        require(condition,'结果核查失败: '+name+' '+str(detail))
    nfold=len(targets)*len(windows);ngrid=sum(len(grid[a]) for a in ALGORITHMS)
    init=tables['initial_summary'];initial_fold=tables['initial_fold'];selected=tables['selected'];short=tables['shortlist'];seeds=tables['seed_review'];ens=tables['ensemble_review'];roles=tables['roles']
    outer=tables['outer_predictions'];member=tables['outer_members'];base=tables['outer_baseline']
    check('结构级最优数量',len(selected)==nfold*30,len(selected))
    check('内层候选数量',len(init)==nfold*5*ngrid,len(init))
    check('初筛分折数量',len(initial_fold)==len(init)*3,len(initial_fold))
    check('结构唯一性',not selected.duplicated(['Target','Outer_Fold','Feature_Group','Algorithm']).any())
    check('候选唯一性',not init.duplicated(['Model_ID']).any())
    check('入围配置每种子四条评价（3折+pooled）',len(seeds)==len(short)*len(SEEDS)*4,len(seeds))
    check('集成评价每配置四条',len(ens)==len(short)*4,len(ens))
    check('内层逐样本记录含初筛、额外种子、集成及基线',inner_n==int(initial_fold.N.sum()+seeds.loc[(seeds.Inner_Fold>0)&(~seeds.Reused_Initial_Seed.astype(bool)), 'N'].sum()+ens.loc[ens.Inner_Fold>0,'N'].sum()+tables['baseline_inner'].loc[tables['baseline_inner'].Inner_Fold>0,'N'].sum()),inner_n)
    check('窗口清单数量',len(tables['windows'])==nfold*4)
    check('Scaler数量',len(tables['scaler'])==nfold*4*sum([9,18,12,21,3]))
    check('保存模型包数量及读回',len(tables['packages'])==nfold and tables['packages'].Readback_Verified.all())
    check('外层模型成员训练数',len(tables['outer_fit'])==nfold*5*(3+3*5))
    # 独立从内层分折误差和样本数复算pooled；排名及角色只读取内层表。
    fg=initial_fold.groupby('Model_ID',sort=False).agg(Fold_N=('Inner_Fold','size'),N=('N','sum'),Valid=('Valid_Prediction_N','sum'),SSE=('SSE','sum'),SAE=('SAE','sum'))
    z=init.set_index('Model_ID').join(fg,rsuffix='_check');ok=z.Metric_Status.eq('SUCCESS')
    check('初筛pooled误差复算',same(z.loc[ok,'RMSE'],np.sqrt(z.loc[ok,'SSE_check']/z.loc[ok,'N_check'])) and same(z.loc[ok,'MAE'],z.loc[ok,'SAE_check']/z.loc[ok,'N_check']) and (z.N==z.N_check).all() and (z.Valid_Prediction_N==z.Valid).all())
    count_outer=0
    for target in targets:
        for w in windows:
            f=w['Fold'];mask=lambda tab:tab.loc[(tab.Target==target)&(tab.Outer_Fold==f)]
            ss=mask(selected);ii=mask(init);sh=mask(short);ee=mask(ens);rr=mask(roles);bb=mask(tables['baseline_inner']);bb=bb.loc[bb.Inner_Fold==0]
            for (g,a),d in ii.groupby(['Feature_Group','Algorithm'],sort=False):
                ranks=rank_valid(d.to_dict('records'));r=ss.loc[(ss.Feature_Group==g)&(ss.Algorithm==a)].iloc[0]
                if a in STOCHASTIC:
                    shortlist=sh.loc[(sh.Feature_Group==g)&(sh.Algorithm==a)].sort_values('Shortlist_Rank')
                    check(f'{target}/{f}/{g}/{a} 入围排名',shortlist.Model_ID.tolist()==[q['Model_ID'] for q in ranks[:SHORTLIST_N]])
                    er=ee.loc[(ee.Feature_Group==g)&(ee.Algorithm==a)&(ee.Inner_Fold==0)]
                    ranks=rank_valid(er.to_dict('records'))
                check(f'{target}/{f}/{g}/{a} 结构内层终选',r.Model_ID==ranks[0]['Model_ID'])
            exp=choose_roles(ss.to_dict('records'),bb.to_dict('records'));actual=dict(zip(rr.Model_Role,rr.Model_ID))
            check(f'{target}/{f} 角色及1%选择复算',actual=={k:v['Model_ID'] for k,v in exp.items()})
            test=data[target].loc[data[target][DAY].between(w['Test_Start'],w['Test_End'])];ids=test[ID].tolist();n=len(ids);count_outer+=n
            o=mask(outer);b=mask(base);m=mask(member)
            check(f'{target}/{f} 外层行数',len(o)==30*n and len(b)==2*n and len(m)==15*5*n)
            for d in [o,b]:
                for _,q in d.groupby('Model_ID',sort=False):
                    q=q.sort_values('Calendar_Day')
                    require(q.Sample_ID.tolist()==ids and same(q.Observed,test[target]) and same(q.Lag1_Predicted,test[target+'_lag1']) and same(q.Roll3_Predicted,test[target+'_roll3']),'外层身份/实测/基线不一致')
                    require(np.isfinite(q.Predicted).all() and same(q.Residual,q.Predicted-q.Observed),'外层预测/残差异常')
                    require((q.Train_End_Day<q.Calendar_Day).all() and (q.History_Source_ID<q.Sample_ID).all(),'外层时间或历史来源错误')
            for mid,q in m.groupby('Model_ID',sort=False):
                p=q.pivot(index='Sample_ID',columns='Seed',values='Predicted');v=o.loc[o.Model_ID==mid].set_index('Sample_ID').loc[p.index,'Predicted']
                require(set(p.columns)==set(map(str,SEEDS)) and len(p)==n and same(p.mean(axis=1),v),'外层种子集成错误')
            check(f'{target}/{f} 全结构/基线同身份及五种子均值',True)
    check('外层总记录规模',len(outer)==count_outer*30 and len(base)==count_outer*2 and len(member)==count_outer*75)
    check('负预测不截断、标签与数值一致',np.array_equal(outer.Physical_Prediction_Flag.to_numpy(),np.where(outer.Predicted<0,'Negative','Valid')) and same(outer.Predicted_Exceedance,(outer.Predicted>outer.Target.map(LIMITS)).astype(float)))
    return pd.DataFrame(checks)


def _df_tables(all_rows):
    return {k:pd.DataFrame(v) for k,v in all_rows.items()}


def _write_workbook(path,tables):
    """流式Excel写出；大规模逐样本内层预测不进入Excel。"""
    import xlsxwriter
    with xlsxwriter.Workbook(str(path),{'constant_memory':True,'strings_to_formulas':False,'strings_to_urls':False}) as book:
        head=book.add_format({'bold':True,'bg_color':'#DCE7F1','font_color':'#20384F','text_wrap':True,'valign':'vcenter','border':1})
        num=book.add_format({'num_format':'0.000000'});datefmt=book.add_format({'num_format':'yyyy-mm-dd'})
        for name,d in tables:
            if not len(d.columns):d=pd.DataFrame(columns=['No_Records'])
            require(len(name)<=31 and len(d)<1048576,'Excel行数或sheet名超限: '+name)
            ws=book.add_worksheet(name);ws.freeze_panes(1,1);ws.set_row(0,30)
            for j,c in enumerate(d.columns):
                ws.write(0,j,str(c),head);width=min(48,max(13,len(str(c))+2,max([0]+[len(str(v))+2 for v in d[c].dropna().head(100)])))
                ws.set_column(j,j,width,num if pd.api.types.is_float_dtype(d[c]) else None)
            for i,row in enumerate(d.itertuples(index=False,name=None),1):
                for j,v in enumerate(row):
                    if pd.isna(v):continue
                    if isinstance(v,(bool,np.bool_)):ws.write_boolean(i,j,bool(v))
                    elif isinstance(v,(int,np.integer)):ws.write_number(i,j,int(v))
                    elif isinstance(v,(float,np.floating)):
                        require(np.isfinite(v),'Excel字段含无穷值');ws.write_number(i,j,float(v))
                    elif isinstance(v,(datetime,pd.Timestamp,np.datetime64)):ws.write_datetime(i,j,pd.Timestamp(v).to_pydatetime(),datefmt)
                    else:ws.write_string(i,j,str(v)[:32767])
            ws.autofilter(0,0,len(d),len(d.columns)-1);LOG.info('写出 %s（%d行）',name,len(d))


def _verify_excel(path,tables):
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        require(wb.sheetnames==[n for n,_ in tables],'Excel工作表读回不符')
        for name,d in tables:
            ws=wb[name];cols=list(d.columns) or ['No_Records']
            require(list(next(ws.iter_rows(min_row=1,max_row=1,values_only=True)))==cols and ws.max_row==len(d)+1 and ws.max_column==len(cols),'Excel读回表头/维度不符: '+name)
    finally:wb.close()
    # 对外层主要预测和汇总进行读回数值核查，不只依赖尺寸。
    for name,d in tables:
        if name not in ['16_外层预测明细','17_外层单种子预测','18_外层基线预测','20_外层分折指标','21_外层总体指标','27_外层角色预测']:continue
        r=pd.read_excel(path,sheet_name=name,engine='openpyxl')
        require(len(r)==len(d),'Excel数值读回行数错误')
        for c in ['Observed','Predicted','Residual','RMSE','MAE','R2','Bias','Sample_ID','Outer_Fold']:
            if c in d:require(same(r[c],d[c]),'Excel数值读回不一致: '+name+'/'+c)
        for c in ['Model_ID','Target','Model_Role','Comparison_ID','Seed']:
            if c in d:require(r[c].astype(str).tolist()==d[c].astype(str).tolist(),'Excel身份读回不一致: '+name+'/'+c)


def draw_figures(directory,tables,windows,calendar_days,targets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    names=[]
    def save(fig,name):
        path=directory/(name+'.png');fig.savefig(path,dpi=DPI,facecolor='white',bbox_inches='tight');plt.close(fig);names.append(path)
    n=len(targets);rp=tables['role_predictions'];pool=tables['pooled'];fold=tables['fold_metrics'];role_colors={'Best_ML':'#326a99','Selected_Predictor':'#26806e','Best_Historical_Baseline':'#bb8057'}
    fig,ax=plt.subplots(figsize=(8,3.4))
    for j,w in enumerate(windows):
        ax.barh(j,w['Train_End'],left=0,color='#7895B3');ax.barh(j,w['Test_End']-w['Train_End'],left=w['Train_End'],color='#388B7C')
    ax.set_yticks(range(len(windows)),[f"Outer {w['Fold']}" for w in windows]);ax.invert_yaxis();ax.set_xlim(0,calendar_days);ax.set_xlabel('Original calendar day');ax.set_title('Outer expanding windows (blue: train, green: test)');save(fig,'nested_validation_design')
    fig,axes=plt.subplots(n,1,figsize=(8,2.7*n),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=pool.loc[(pool.Target==t)&(pool.Model_Role=='Structure_Best')];mat=d.pivot(index='Feature_Group',columns='Algorithm',values='RMSE').reindex(index=GROUPS,columns=ALGORITHMS)
        im=ax.imshow(mat,cmap='viridis_r',aspect='auto');fig.colorbar(im,ax=ax,label='RMSE (mg/L)');ax.set_title(SHORT[t]);ax.set_yticks(range(5),GROUPS);ax.set_xticks(range(6),ALGORITHMS,rotation=20,ha='right')
        for i in range(5):
            for j in range(6):
                v=mat.iloc[i,j];ax.text(j,i,f'{v:.3g}',ha='center',va='center',color='white' if im.norm(v)>.53 else 'black',fontsize=8)
    fig.tight_layout();save(fig,'model_performance_heatmap')
    fig,axes=plt.subplots(1,n,figsize=(3.1*n,3.5),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=pool.loc[pool.Target==t].set_index('Comparison_ID');v=[d.loc['Best_'+g,'RMSE'] for g in GROUPS];ax.bar(GROUPS,v,color='#7895B3');ax.set_title(SHORT[t]);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('RMSE (mg/L)')
    fig.tight_layout();save(fig,'feature_group_comparison')
    fig,axes=plt.subplots(1,n,figsize=(3.2*n,3.5),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        for r,c in role_colors.items():
            d=fold.loc[(fold.Target==t)&(fold.Model_Role==r)].sort_values('Outer_Fold');ax.plot(d.Outer_Fold,d.RMSE,marker='o',label=r,color=c)
        ax.set_title(SHORT[t]);ax.set_xlabel('Outer fold');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_ylabel('RMSE (mg/L)')
    axes.ravel()[0].legend(fontsize=7);fig.tight_layout();save(fig,'outer_fold_performance')
    fig,axes=plt.subplots(1,n,figsize=(3.2*n,3.5),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=pool.loc[pool.Target==t].set_index('Comparison_ID');keys=['Best_ML','Historical_Baseline|lag1','Historical_Baseline|roll3','Selected_Predictor'];ax.bar(['ML','lag1','roll3','Selected'],[d.loc[k,'RMSE'] for k in keys],color=['#326a99','#bb8057','#bb8057','#26806e']);ax.set_title(SHORT[t]);ax.set_ylabel('RMSE (mg/L)');ax.tick_params(axis='x',rotation=25)
    fig.tight_layout();save(fig,'baseline_comparison')
    fig,axes=plt.subplots(1,n,figsize=(3.3*n,3.5),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=rp.loc[(rp.Target==t)&(rp.Model_Role=='Best_ML')];lo=min(d.Observed.min(),d.Predicted.min());hi=max(d.Observed.max(),d.Predicted.max());ax.scatter(d.Observed,d.Predicted,s=9,alpha=.55,color='#326a99');ax.plot([lo,hi],[lo,hi],'--',color='gray');ax.set_title(SHORT[t]);ax.set_xlabel('Observed (mg/L)');ax.set_ylabel('Predicted (mg/L)')
    fig.tight_layout();save(fig,'observed_predicted_scatter')
    fig,axes=plt.subplots(n,1,figsize=(10,2.4*n),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=rp.loc[(rp.Target==t)&(rp.Model_Role=='Best_ML')].sort_values('Calendar_Day');ax.plot(d.Calendar_Day,d.Observed,color='#333333',label='Observed',linewidth=.8);ax.plot(d.Calendar_Day,d.Predicted,color='#326a99',label='Best ML',linewidth=.8)
        for w in windows[1:]:ax.axvline(w['Train_End']+1,color='gray',linestyle=':',linewidth=.7)
        ax.set_title(SHORT[t]);ax.set_ylabel('mg/L');ax.set_xlabel('Calendar day')
    axes.ravel()[0].legend();fig.tight_layout();save(fig,'outer_prediction_timeseries')
    fig,axes=plt.subplots(1,n,figsize=(3.2*n,3.3),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=rp.loc[(rp.Target==t)&(rp.Model_Role=='Best_ML')];ax.hist(d.Residual,bins=20,color='#7895B3',edgecolor='white');ax.axvline(0,color='gray',linestyle='--');ax.set_title(SHORT[t]);ax.set_xlabel('Predicted - observed (mg/L)')
    fig.tight_layout();save(fig,'residual_distribution')
    fig,axes=plt.subplots(n,1,figsize=(7,2.2*n),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=tables['roles'];d=d.loc[(d.Target==t)&(d.Model_Role=='Selected_Predictor')];counts=(d.Feature_Group+' / '+d.Algorithm).value_counts();ax.barh(counts.index,counts.values,color='#388B7C');ax.set_title(SHORT[t]);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_xlabel('Selected outer folds')
    fig.tight_layout();save(fig,'predictor_selection_frequency')
    fig,axes=plt.subplots(1,n,figsize=(3.2*n,3.5),squeeze=False)
    for t,ax in zip(targets,axes.ravel()):
        d=tables['ensemble_review'];d=d.loc[(d.Target==t)&(d.Inner_Fold==0)&(d.Metric_Status=='SUCCESS')];vals=[d.loc[d.Algorithm==a,'Seed_RMSE_SD'].dropna().to_numpy() for a in STOCHASTIC];ax.boxplot(vals,labels=['RF','XGB','MLP']);ax.set_title(SHORT[t]);ax.set_ylabel('Inner seed RMSE SD (mg/L)')
    fig.tight_layout();save(fig,'seed_stability')
    return names

# ======================== 输入指纹、运行控制和发布 ========================
def _input_context(pre,args,versions):
    input_dir=Path(args.input_dir).resolve();mf=input_dir/pre.MANIFEST_NAME;wb=input_dir/pre.WORKBOOK_NAME
    mh=sha256_file(mf);wh=sha256_file(wb);data,m=pre.load_prepared_data(input_dir)
    require(sha256_file(mf)==mh and sha256_file(wb)==wh,'02文件在读取期间发生变化')
    n=int(m['Calendar_Days']);windows=pre.make_time_windows(n)
    require(windows==m['Outer_Windows']==m['Config']['Outer_Windows'],'03时间边界与02不一致')
    require(m['Feature_Groups']=={t:{g:pre.get_feature_columns(t,g) for g in GROUPS} for t in TARGETS},'特征白名单不一致')
    ad=Path(args.audit_dir).resolve() if args.audit_dir else input_dir.parent/'01_data_audit'
    audit_wb=ad/pre.INPUT_WORKBOOK;audit_mf=ad/pre.INPUT_MANIFEST
    require(sha256_file(audit_wb)==m['Audit_Workbook_SHA256'] and sha256_file(audit_mf)==m['Audit_Manifest_SHA256'],'01父结果与02指纹不一致')
    am=json.loads(audit_mf.read_text(encoding='utf-8'))
    require(am['Run_Status']=='SUCCESS' and am['Workbook_SHA256']==m['Audit_Workbook_SHA256'] and am['Raw_Data_SHA256']==m['Raw_Data_SHA256'],'01父清单不匹配')
    for t,frame in data.items():
        require((pd.to_datetime(frame.Lag1_Source_Date)<pd.to_datetime(frame[DATE])).all() and (pd.to_datetime(frame.Lag2_Source_Date)<pd.to_datetime(frame.Lag1_Source_Date)).all() and (pd.to_datetime(frame.Lag3_Source_Date)<pd.to_datetime(frame.Lag2_Source_Date)).all(),'历史出水来源时间异常')
        require(same(frame[t+'_roll3'],frame[['Lag1_Source_Value','Lag2_Source_Value','Lag3_Source_Value']].mean(axis=1)),'roll3历史值不一致')
        for w in windows:
            for wi in [w]+pre.make_time_windows(n,w['Train_End']):
                tr,va=pre.window_frames(frame,wi);require(len(tr)>=2 and len(va)>0,f'计划窗口样本不足：{t} {wi}')
    grid=build_parameter_grid(args.smoke_test);active_targets=TARGETS[:1] if args.smoke_test else TARGETS
    active_windows=windows[:1] if args.smoke_test else windows
    config={'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'SMOKE_TEST' if args.smoke_test else 'FORMAL',
            'Targets':active_targets,'Feature_Groups':m['Feature_Groups'],'Algorithms':ALGORITHMS,'Parameter_Grid':grid,
            'Calendar_Days':n,'Outer_Windows':active_windows,'Inner_Windows_Rule':m['Config']['Inner_Windows_Rule'],
            'Inner_Windows':{str(w['Fold']):pre.make_time_windows(n,w['Train_End']) for w in active_windows},
            'Random_Seeds':SEEDS,'Shortlist_N':SHORTLIST_N,'RMSE_Tie_Tolerance':TOL,'Baseline_Tolerance':BASELINE_TOLERANCE,
            'Selection':'inner pooled RMSE; ties MAE, feature count, candidate ID, algorithm, group',
            'Ensemble':'arithmetic mean of 5 member predictions before metrics; initial seed reused within current run',
            'Strategy':'linear_median','Validation_Imputation':'training medians only','Scaling':'02 train-only StandardScaler',
            'Reference_Limits_mg_L':LIMITS,'Fixed_Algorithm_Ablation':FIXED_ALGO,'Negative_Predictions':'retain raw; flag',
            'Residual':'Predicted - Observed','Evaluation':'rolling observed history; fixed model within each outer fold; not recursive',
            'Inner_Format':args.inner_format,'Figures_Enabled':not args.no_figures,'Figure_Format':'png','Figure_DPI':DPI,
            'Figure_Background':'white','Thread_Limit_Per_Fit':1,'XGBoost_Tree_Method':'hist','MLP_Early_Stopping':False,
            'Model_Package_Rules':'roles + each fixed-algorithm group + both baselines; deduplicate','Seed0_Review_Reused':True,
            'Fitting_Coverage_Policy':'all inner samples finite to rank; selected outer failure aborts formal publish',
            'Formal_Outer_Test_Used_For_Selection':False,'Full_Data_Model_Training':False,'Row_Bootstrap':False,
            'Resume_Unit':'complete target/outer fold; only explicit --resume and matching checksums'}
    sig={'Script_SHA256':sha256_file(Path(__file__)),'Preprocessing_Script_SHA256':sha256_file(Path(pre.__file__)),
         'Preprocessing_Workbook_SHA256':wh,'Preprocessing_Manifest_SHA256':mh,'Audit_Workbook_SHA256':m['Audit_Workbook_SHA256'],
         'Audit_Manifest_SHA256':m['Audit_Manifest_SHA256'],'Raw_Data_SHA256':m['Raw_Data_SHA256'],
         'Config_Fingerprint':fingerprint(config),'Time_Window_Fingerprint':fingerprint({'Outer':active_windows,'Inner':config['Inner_Windows']}),
         'Dependency_Versions':versions}
    return data,m,config,sig,grid,active_targets,active_windows


def _checkpoint_paths(directory,target,of,fmt):
    prefix=f'{SHORT[target]}_fold{of:02d}'
    return {'inner':directory/(prefix+'.'+fmt),'package':directory/(prefix+'.joblib'),
            'tables':directory/(prefix+'_tables.joblib'),'meta':directory/(prefix+'.json')}


def _try_checkpoint(paths,signature,target,fold):
    if not paths['meta'].is_file():return None
    try:
        m=json.loads(paths['meta'].read_text(encoding='utf-8'))
        require(m['Signature']==signature and m['Target']==target and m['Outer_Fold']==fold,'检查点运行指纹不匹配')
        require(all(sha256_file(paths[k])==m['Files'][k] for k in ['inner','package','tables']),'检查点文件指纹不匹配')
        d=joblib.load(paths['tables']);require(isinstance(d,dict) and 'outer_predictions' in d,'检查点内容不完整')
        return d,int(m['Inner_Row_N'])
    except Exception as exc:
        LOG.warning('%s fold%02d 检查点不可用，重新计算：%s',target,fold,exc);return None


def _save_checkpoint(paths,source_inner,source_package,tables,count,signature,target,fold):
    root=paths['meta'].parent;root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkpoint_',dir=root) as tmp:
        tmp=Path(tmp);dest={k:tmp/paths[k].name for k in paths}
        shutil.copy2(source_inner,dest['inner']);shutil.copy2(source_package,dest['package']);joblib.dump(dict(tables),dest['tables'],compress=3)
        manifest={'Signature':signature,'Target':target,'Outer_Fold':fold,'Inner_Row_N':count,
                  'Files':{k:sha256_file(dest[k]) for k in ['inner','package','tables']},'Created_UTC':utcnow()}
        dest['meta'].write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        for k in ['inner','package','tables','meta']:os.replace(dest[k],paths[k])


SHEET_KEYS=[('01_运行设置','settings'),('02_候选参数网格','grid'),('03_时间划分清单','windows'),('04_样本划分明细','samples'),
 ('05_插补统计','imputation'),('06_插补追踪明细','imputation_detail'),('07_标准化参数','scaler'),
 ('08_内层初筛分折指标','initial_fold'),('09_内层初筛汇总','initial_summary'),('10_随机复核入围清单','shortlist'),
 ('11_随机种子评价','seed_review'),('12_随机集成评价','ensemble_review'),('13_结构最优配置','selected'),
 ('14_历史基线内层评价','baseline_inner'),('15_预测器终选记录','roles'),('16_外层预测明细','outer_predictions'),
 ('17_外层单种子预测','outer_members'),('18_外层基线预测','outer_baseline'),('19_外层角色映射','role_mapping'),
 ('20_外层分折指标','fold_metrics'),('21_外层总体指标','pooled'),('22_模型选择频率','frequency'),
 ('23_基线改善汇总','improvement'),('24_模型包清单','packages'),('25_训练警告与失败','warnings'),
 ('26_方法与结果核查','checks'),('27_外层角色预测','role_predictions'),('28_外层成员拟合记录','outer_fit')]


def load_nested_results(output_dir=OUTPUT_DIR,load_predictions=True,verify_models=False):
    """04及以后只允许正式SUCCESS；可核查模型文件指纹。不会自动加载内层大表。"""
    d=Path(output_dir);mf=d/MANIFEST_NAME;m=json.loads(mf.read_text(encoding='utf-8'))
    require(m.get('Run_Status')=='SUCCESS' and m.get('Readback_Verified') is True and m['Interface_Version']==INTERFACE_VERSION,'03不是正式成功输出')
    require(fingerprint(m['Config'])==m['Config_Fingerprint'],'03配置指纹不符')
    require(sha256_file(d/WORKBOOK_NAME)==m['Workbook_SHA256'],'03 Excel指纹不符')
    require(sha256_file(d/m['Inner_Predictions_File'])==m['Inner_Predictions_SHA256'],'03内层预测文件指纹不符')
    require(sha256_file(Path(__file__))==m['Fingerprints']['Script_SHA256'],'03脚本版本已变化')
    if verify_models:
        for p in m['Model_Packages']:require(sha256_file(d/p['File'])==p['SHA256'],'03模型包指纹不符：'+p['File'])
    if not load_predictions:return m
    keys=['13_结构最优配置','14_历史基线内层评价','15_预测器终选记录','16_外层预测明细','17_外层单种子预测','18_外层基线预测','19_外层角色映射','20_外层分折指标','21_外层总体指标','27_外层角色预测']
    return pd.read_excel(d/WORKBOOK_NAME,sheet_name=keys,engine='openpyxl'),m


def load_fold_package(target,outer_fold,output_dir=OUTPUT_DIR,manifest=None):
    """仅加载本项目可信模型包。joblib不能用于不可信外部文件。"""
    d=Path(output_dir);m=manifest if manifest is not None else load_nested_results(d,load_predictions=False)
    require(m['Run_Status']=='SUCCESS','不能加载非正式模型包')
    rows=[r for r in m['Model_Packages'] if r['Target']==target and r['Outer_Fold']==outer_fold];require(len(rows)==1,'折级模型包缺失')
    r=rows[0];path=d/r['File'];require(sha256_file(path)==r['SHA256'],'折级模型包指纹不符')
    p=joblib.load(path);require(p['Target']==target and p['Outer_Fold']==outer_fold and p['Fingerprints']==m['Fingerprints'] and p['Selection_Fingerprint']==r['Selection_Fingerprint'],'折级模型包身份不符')
    return p


def run(args):
    started=time.perf_counter();versions=check_dependencies(args.inner_format)
    out=Path(args.output_dir).resolve();formal_default=OUTPUT_DIR.resolve()
    if args.smoke_test:require(out!=formal_default and out.name!='03_nested_validation','功能测试不得写入正式目录')
    out.mkdir(parents=True,exist_ok=True);pre=load_preprocessing_module(args.preprocessing_script)
    LOG.info('[1/6] 读取02并核对01/02血缘、时间窗口及白名单')
    data,m,config,sig,grid,targets,windows=_input_context(pre,args,versions)
    signature=fingerprint(sig);n=config['Calendar_Days'];all_rows=defaultdict(list);inner_total=0;resumed=0
    cpdir=out/'checkpoints'/signature
    with tempfile.TemporaryDirectory(prefix='.run_',dir=out) as tmp:
        stage=Path(tmp);(stage/'models').mkdir();shards=[]
        LOG.info('[2/6] 开始内层搜索及外层评价：目标%d、外层折%d、并行%d',len(targets),len(windows),args.jobs)
        with threadpool_limits(limits=1),parallel_backend('loky',inner_max_num_threads=1):
            with Parallel(n_jobs=args.jobs,verbose=0,batch_size='auto',pre_dispatch='2*n_jobs') as parallel:
                for target in targets:
                    for w in windows:
                        of=w['Fold'];prefix=f'{SHORT[target]}_fold{of:02d}';shard=stage/(prefix+'.'+args.inner_format);model_path=stage/'models'/(prefix+'.joblib')
                        cpaths=_checkpoint_paths(cpdir,target,of,args.inner_format)
                        cached=_try_checkpoint(cpaths,signature,target,of) if args.resume else None
                        if cached is not None:
                            tables,count=cached;shutil.copy2(cpaths['inner'],shard);shutil.copy2(cpaths['package'],model_path);resumed+=1
                            require(tables['packages'][0]['SHA256']==sha256_file(model_path),'检查点模型包与表清单不一致')
                            LOG.info('%s fold%02d 使用指纹一致的完整检查点',target,of)
                        else:
                            LOG.info('===== %s outer fold %02d：内层仅使用前%d日 =====',target,of,w['Train_End'])
                            with InnerSink(shard,args.inner_format) as sink:
                                search=run_inner_search(pre,data[target],target,n,w['Train_End'],outer_fold=of,grid=grid,parallel=parallel,sink=sink)
                                count=sink.count
                            tables=evaluate_outer_fold(pre,data[target],target,w,search,model_path,sig)
                            if args.resume:_save_checkpoint(cpaths,shard,model_path,tables,count,signature,target,of)
                        for k,v in tables.items():all_rows[k].extend(v)
                        inner_total+=count;shards.append(shard)
                        LOG.info('%s fold%02d 完成；内层预测明细累计 %d 行',target,of,inner_total)
        LOG.info('[3/6] 汇总与独立复算')
        tables=_df_tables(all_rows)
        for key in ['imputation_detail','warnings']:
            if key not in tables:tables[key]=pd.DataFrame()
        tables['role_mapping']=tables['roles'][['Target','Outer_Fold','Model_Role','Model_ID','Feature_Group','Algorithm','Candidate_ID','RMSE','MAE','R2','Selected_By']].rename(columns={'RMSE':'Inner_RMSE','MAE':'Inner_MAE','R2':'Inner_R2'})
        fold,pooled,rp=aggregate_outer_predictions(tables['outer_predictions'],tables['outer_baseline'],tables['roles'])
        tables['fold_metrics']=fold;tables['pooled']=pooled;tables['role_predictions']=rp;tables['improvement']=baseline_improvements(fold,pooled)
        tables['frequency']=tables['roles'].groupby(['Target','Model_Role','Feature_Group','Algorithm'],dropna=False).size().rename('Selected_Fold_N').reset_index()
        tables['checks']=verify_results(tables,data,windows,grid,targets,args.smoke_test,inner_total)
        tables['grid']=pd.DataFrame([{'Algorithm':a,'Candidate_ID':c['Candidate_ID'],'Params_JSON':jsonstr(c['Params'])} for a in ALGORITHMS for c in grid[a]])
        actual_fits=int(len(tables['initial_fold'])+len(tables['seed_review'].loc[(tables['seed_review'].Inner_Fold>0)&(~tables['seed_review'].Reused_Initial_Seed.astype(bool))])+len(tables['outer_fit']))
        # 参数网格另有专表；避免配置JSON超出Excel单元格字符上限。
        setting_config={k:v for k,v in config.items() if k!='Parameter_Grid'}
        tables['settings']=pd.DataFrame([{'Setting':k,'Value':jsonstr(v) if isinstance(v,(dict,list,tuple)) else str(v)} for k,v in setting_config.items()]+[
            {'Setting':'Parameter_Grid','Value':'详见02_候选参数网格及JSON清单'},{'Setting':'Fingerprints','Value':jsonstr(sig)},
            {'Setting':'Actual_Fit_Count','Value':str(actual_fits)},{'Setting':'Inner_Prediction_Rows','Value':str(inner_total)},
            {'Setting':'Parallel_Jobs','Value':str(args.jobs)},{'Setting':'Resume_Enabled','Value':str(args.resume)},{'Setting':'Resumed_Folds','Value':str(resumed)},
            {'Setting':'Planned_Full_Grid_Fits','Value':'97200'},{'Setting':'Mode_Notice','Value':'仅功能测试，不可用于论文' if args.smoke_test else '正式嵌套时间验证'}])
        LOG.info('[4/6] 合并内层预测、Excel写出及读回核查')
        inner_name='inner_predictions.'+args.inner_format;inner_file=stage/inner_name
        _merge_inner(shards,inner_file,args.inner_format,inner_total)
        sheet_tables=[(name,tables[key]) for name,key in SHEET_KEYS];book=stage/WORKBOOK_NAME
        _write_workbook(book,sheet_tables);_verify_excel(book,sheet_tables)
        LOG.info('[5/6] 生成图件及文件清单')
        figs=[] if args.no_figures else draw_figures(stage/'figures',tables,windows,n,targets)
        model_records=tables['packages'].to_dict('records')
        for r in model_records:require(sha256_file(stage/r['File'])==r['SHA256'],'模型包写出后指纹变化')
        require(sha256_file(Path(args.input_dir)/pre.WORKBOOK_NAME)==sig['Preprocessing_Workbook_SHA256'] and sha256_file(Path(args.input_dir)/pre.MANIFEST_NAME)==sig['Preprocessing_Manifest_SHA256'] and sha256_file(Path(pre.__file__))==sig['Preprocessing_Script_SHA256'] and sha256_file(Path(__file__))==sig['Script_SHA256'],'长运行期间输入或代码发生变化')
        manifest={'Run_Status':'SMOKE_TEST' if args.smoke_test else 'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':utcnow(),
             'Config':config,'Config_Fingerprint':sig['Config_Fingerprint'],'Fingerprints':sig,'Preprocessing_Directory':str(Path(args.input_dir).resolve()),
             'Output_Workbook':str(out/WORKBOOK_NAME),'Workbook_SHA256':sha256_file(book),'Inner_Predictions_File':inner_name,'Inner_Predictions_SHA256':sha256_file(inner_file),
             'Inner_Predictions_Rows':inner_total,'Actual_Fit_Count':actual_fits,'Planned_Full_Grid_Fit_Count':97200,
             'Initial_Candidate_Count':len(tables['initial_summary']),'Initial_Fit_Count':len(tables['initial_fold']),
             'Shortlisted_Count':len(tables['shortlist']),'Structure_Selection_Count':len(tables['selected']),
             'Outer_Main_Prediction_Count':len(tables['outer_predictions']),'Outer_Member_Prediction_Count':len(tables['outer_members']),
             'Outer_Baseline_Prediction_Count':len(tables['outer_baseline']),'Outer_Role_Prediction_Count':len(rp),
             'Outer_Test_Counts':{t:int(tables['outer_baseline'].loc[(tables['outer_baseline'].Target==t)&(tables['outer_baseline'].Algorithm=='lag1')].shape[0]) for t in targets},
             'Model_Packages':model_records,'Worksheet_Rows':{name:len(d) for name,d in sheet_tables},'Check_Count':len(tables['checks']),
             'Readback_Verified':True,'Dependency_Versions':versions,'Figures':[{'file':'figures/'+p.name,'SHA256':sha256_file(p)} for p in figs],
             'Elapsed_Seconds':time.perf_counter()-started,'Resume_Enabled':args.resume,'Resumed_Folds':resumed,'Parallel_Jobs':args.jobs,
             'History_Availability_Note':'较早日期的实测历史出水假定可获得；未证实实验室结果出具时间。'}
        (stage/MANIFEST_NAME).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        LOG.info('[6/6] 发布完整输出，SUCCESS清单最后发布')
        publish=[WORKBOOK_NAME,inner_name]+[r['File'] for r in model_records]+['figures/'+p.name for p in figs]+[MANIFEST_NAME]
        for rel in publish:
            dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,dest)
        LOG.info('完成：%s；结构级外层评价%d；实际拟合%d次；核查%d项全部通过',manifest['Run_Status'],len(tables['selected']),actual_fits,len(tables['checks']))
        for t in targets:
            q=pooled.loc[(pooled.Target==t)&pooled.Model_Role.isin(['Best_ML','Selected_Predictor','Best_Historical_Baseline'])]
            LOG.info('%s：\n%s',t,q[['Model_Role','RMSE','MAE','R2']].to_string(index=False))
        return manifest


def main():
    parser=argparse.ArgumentParser(description='A2O 03 嵌套扩展时间验证；默认全量正式重算')
    parser.add_argument('--input-dir',type=Path,default=INPUT_DIR)
    parser.add_argument('--audit-dir',type=Path,default=None,help='01父结果目录；默认02的同级01_data_audit')
    parser.add_argument('--preprocessing-script',type=Path,default=PREPROCESS_SCRIPT)
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--jobs',type=int,default=max(1,min(4,os.cpu_count() or 1)),help='候选级并行进程数，默认最多4；模型内部单线程')
    parser.add_argument('--inner-format',choices=['parquet','csv.gz'],default='parquet')
    parser.add_argument('--no-figures',action='store_true')
    parser.add_argument('--resume',action='store_true',help='显式启用完整目标/外层折的指纹检查点；默认关闭')
    parser.add_argument('--smoke-test',action='store_true',help='TP第一折、各算法首个候选；测试专用，不能发布正式SUCCESS')
    args=parser.parse_args();require(args.jobs>=1,'jobs必须为正整数')
    if args.output_dir is None:args.output_dir=OUTPUT_DIR.with_name('03_nested_validation_smoke') if args.smoke_test else OUTPUT_DIR
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S')
    try:run(args)
    except Exception as e:
        LOG.error('运行失败，未发布新的正式SUCCESS。不要将旧结果当成本次结果。\n%s',traceback.format_exc())
        try:
            out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
            p=out/'failure_manifest.json'
            p.write_text(json.dumps({'Run_Status':'FAILED','Script_Version':VERSION,'Run_UTC':utcnow(),'Error':str(e),'Traceback':traceback.format_exc()},ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception:pass
        return 1
    return 0


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
