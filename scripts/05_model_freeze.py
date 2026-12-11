# -*- coding: utf-8 -*-
"""A2O 05：全观测期重新调参、最终模型固化与复现。
正式：python 05_model_freeze.py
可选：--root PATH --jobs 4 --resume --inner-format csv.gz --no-figures
--smoke-test 仅TP、各算法首个参数；隔离目录及状态 SMOKE_TEST，不可用于论文。
直接复用已验收的02/03，不读取03内层预测文件/模型包，也不使用04统计结果调参。
导入本模块不执行训练。公开接口：load_final_package、predict_final、
get_training_reference、load_model_freeze_results、load_project_context。
训练复现与新观测推理明确分离。全量内层指标属于选择指标，拟合指标不是测试指标。
joblib仅限可信本项目文件。默认从头计算，不读取旧05，不删除旧文件。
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

VERSION = 'A2O_05_model_freeze_v1.0.0'
INTERFACE_VERSION = 'A2O_model_freeze_interface_v1'
PROJECT_ROOT = Path(r'D:\tools\pythonxiangmu\A2Ochushuiyuce')
OUTPUT_DIR = PROJECT_ROOT/'outputs'/'05_model_freeze'
WORKBOOK = 'A2O_最终模型固化与复现结果.xlsx'
MANIFEST = 'model_freeze_manifest.json'
TARGETS = ['eff.TP','eff.TN','eff.NH4+-N','eff.COD']
SHORT = dict(zip(TARGETS,['TP','TN','NH4','COD']))
GROUPS = ['F0','F1','F2','F3','H-only']
BASELINES = ['lag1','roll3']
PRIMARY_ROLES = ['Best_ML','Best_Raw_ML','Best_H_only_ML','Best_Historical_Baseline','Selected_Predictor']
RESPONSE = {'eff.TP':[('F0','SVR'),('F2','SVR')], 'eff.TN':[('F0','SVR'),('F2','SVR')],
            'eff.NH4+-N':[('F2','ElasticNet')], 'eff.COD':[('F2','ElasticNet')]}
INNER_SCOPE='Full_Data_Inner_Selection'
FIT_SCOPE='Full_Data_InSample_Fit'
OUTER_SCOPE='Outer_Nested_Evaluation'
ID, DATE, DAY = '样本序号','Date','Calendar_Day'
DPI=600
LOG=logging.getLogger('A2O.model_freeze')

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def jsonstr(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(v):return hashlib.sha256(jsonstr(v).encode('utf-8')).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def utcnow():return datetime.now(timezone.utc).isoformat()

def check_dependencies(fmt='parquet'):
    packages={'numpy':'numpy','pandas':'pandas','scikit-learn':'sklearn','xgboost':'xgboost','joblib':'joblib',
              'threadpoolctl':'threadpoolctl','openpyxl':'openpyxl','xlsxwriter':'xlsxwriter','matplotlib':'matplotlib','statsmodels':'statsmodels'}
    if fmt=='parquet':packages['pyarrow']='pyarrow'
    versions={'Python':platform.python_version()};errors=[]
    for p,m in packages.items():
        try:importlib.import_module(m);versions[p]=version(p)
        except Exception as exc:errors.append((p,str(exc)))
    require(not errors,'依赖缺失或导入失败：\n'+'\n'.join(f'{p}: {e}' for p,e in errors)+f'\n当前解释器: {sys.executable}\n安装: "{sys.executable}" -m pip install '+' '.join(p for p,_ in errors)+'\n如仅缺少pyarrow，可用 --inner-format csv.gz。')
    return versions

# 先检查依赖再导入第三方库，避免长时间训练后才发现不能写出。
if __name__=='__main__':
    _parser=argparse.ArgumentParser(add_help=False);_parser.add_argument('--inner-format',choices=['parquet','csv.gz'],default='parquet')
    _args,_rest=_parser.parse_known_args()
    if not any(x in sys.argv[1:] for x in ('-h','--help')):
        try:check_dependencies(_args.inner_format)
        except Exception as exc:print('ERROR | '+str(exc),file=sys.stderr);sys.exit(1)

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

def close(a,b,tol=1e-10):return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=tol,atol=tol,equal_nan=True))

def canonical_keys(frame):
    """核查正整数及日尺度日期，不依赖Windows整数位宽；不舍入、不截断。"""
    r=pd.DataFrame(index=range(len(frame)))
    for c in [ID,DAY]:
        a=pd.to_numeric(frame[c],errors='raise').to_numpy(dtype=float)
        require(np.isfinite(a).all() and (a>0).all() and (a==np.floor(a)).all() and (a<2**53).all(),'非法身份字段 '+c)
        r[c]=a.astype(np.int64)
    d=pd.to_datetime(frame[DATE],errors='raise');require(d.notna().all() and d.eq(d.dt.normalize()).all(),'非法日期')
    r[DATE]=d.to_numpy(dtype='datetime64[ns]')
    require(not r[ID].duplicated().any() and not r[DATE].duplicated().any() and not r[DAY].duplicated().any(),'重复身份')
    return r

def import_modules(root):
    """数字开头的文件通过importlib加载。03使用可导入模块名，兼容loky/Windows spawn。"""
    d=Path(root)/'scripts';sys.path.insert(0,str(d.resolve()))
    n=importlib.import_module('03_nested_validation')
    require(Path(n.__file__).resolve()==(d/'03_nested_validation.py').resolve(),'03模块路径错误')
    require(n.INTERFACE_VERSION=='A2O_nested_validation_interface_v1','03接口不兼容')
    pre=n.load_preprocessing_module(d/'02_preprocessing.py')
    require(list(n.TARGETS)==TARGETS and list(n.GROUPS)==GROUPS,'目标/特征组不匹配')
    return pre,n

def input_paths(root):
    root=Path(root);o=root/'outputs';s=root/'scripts'
    return {'Script_SHA256':s/'03_nested_validation.py','Preprocessing_Script_SHA256':s/'02_preprocessing.py',
        'Preprocessing_Workbook_SHA256':o/'02_preprocessing'/'A2O_动态数据与特征构建结果.xlsx',
        'Preprocessing_Manifest_SHA256':o/'02_preprocessing'/'preprocessing_manifest.json',
        'Audit_Workbook_SHA256':o/'01_data_audit'/'A2O_数据审计与工况分析结果.xlsx',
        'Audit_Manifest_SHA256':o/'01_data_audit'/'audit_manifest.json','Raw_Data_SHA256':root/'数据总表.xlsx',
        'Nested_Workbook_SHA256':o/'03_nested_validation'/'A2O_嵌套时间验证结果.xlsx',
        'Nested_Manifest_SHA256':o/'03_nested_validation'/'nested_validation_manifest.json','Audit_Script_SHA256':s/'01_data_audit.py',
        'Ablation_Script_SHA256':s/'04_ablation_baseline.py','Ablation_Workbook_SHA256':o/'04_ablation_baseline'/'A2O_特征消融与基线统计检验结果.xlsx',
        'Ablation_Manifest_SHA256':o/'04_ablation_baseline'/'ablation_baseline_manifest.json'}

def load_project_context(root,audit=None):
    """只读取已发布的01—04必要输入；03/04统计表只用于报告，不传入内层搜索。"""
    if audit is None:audit=Audit()
    paths=input_paths(root);hashes={k:sha256_file(v) for k,v in paths.items()}
    am,pm,nm,bm=[read_json(paths[k]) for k in ['Audit_Manifest_SHA256','Preprocessing_Manifest_SHA256','Nested_Manifest_SHA256','Ablation_Manifest_SHA256']]
    for i,m in enumerate([am,pm,nm,bm],1):
        audit.check(f'{i:02d} SUCCESS/读回',m['Run_Status']=='SUCCESS' and m['Readback_Verified'] is True)
        audit.check(f'{i:02d} 配置指纹',fingerprint(m['Config'])==m['Config_Fingerprint'])
    audit.check('01原始数据、代码、Excel',all(hashes[k]==am[v] for k,v in [('Raw_Data_SHA256','Raw_Data_SHA256'),('Audit_Script_SHA256','Script_SHA256'),('Audit_Workbook_SHA256','Workbook_SHA256')]))
    audit.check('02自身指纹',hashes['Preprocessing_Script_SHA256']==pm['Script_SHA256'] and hashes['Preprocessing_Workbook_SHA256']==pm['Workbook_SHA256'])
    for k in ['Audit_Workbook_SHA256','Audit_Manifest_SHA256','Audit_Script_SHA256','Raw_Data_SHA256']:audit.check('02血缘 '+k,hashes[k]==pm[k])
    for k,v in nm['Fingerprints'].items():
        if k in hashes:audit.check('03血缘 '+k,hashes[k]==v)
    audit.check('03正式完整输出',nm['Config']['Mode']=='FORMAL' and not nm['Config']['Formal_Outer_Test_Used_For_Selection'] and nm['Structure_Selection_Count']==600 and nm['Workbook_SHA256']==hashes['Nested_Workbook_SHA256'])
    audit.check('04自身指纹',bm['Script_SHA256']==hashes['Ablation_Script_SHA256'] and bm['Workbook_SHA256']==hashes['Ablation_Workbook_SHA256'])
    for k,v in bm['Input_Fingerprints'].items():audit.check('04血缘 '+k,k in hashes and hashes[k]==v)
    audit.check('04正式无重训',bm['Config']['Mode']=='FORMAL' and bm['Model_Refit_Count']==0 and bm['Main_Holm_Test_Count']==8 and bm['Nested_Config_Fingerprint']==nm['Config_Fingerprint'])
    pre,n=import_modules(root);data,pm2=pre.load_prepared_data(paths['Preprocessing_Workbook_SHA256'].parent)
    audit.check('02清单一致',pm2==pm)
    grid=n.build_parameter_grid();c=nm['Config'];days=int(pm['Calendar_Days'])
    audit.check('03完整网格/种子/选择规则',grid==c['Parameter_Grid'] and n.SEEDS==c['Random_Seeds'] and n.SHORTLIST_N==c['Shortlist_N'] and n.BASELINE_TOLERANCE==c['Baseline_Tolerance'] and n.TOL==c['RMSE_Tie_Tolerance'])
    audit.check('02/03白名单、时间边界一致',pm['Feature_Groups']==c['Feature_Groups'] and pm['Outer_Windows']==c['Outer_Windows'] and days==c['Calendar_Days']==696)
    windows=pre.make_time_windows(days,train_end=days)
    audit.check('05三内层固定边界',[(w['Train_End'],w['Test_End']) for w in windows]==[(348,464),(464,580),(580,696)])
    for t,d in data.items():
        canonical_keys(d);audit.check(t+' 动态身份',len(d)==pm['Dynamic_Counts'][t] and d[DAY].between(1,days).all())
        counts=[]
        for w in windows:
            tr,va=pre.window_frames(d,w);counts.append(len(va));audit.check(t+' 时间边界 '+str(w['Fold']),len(tr)>1 and len(va)>1 and tr[DAY].max()<va[DAY].min() and not set(tr[ID])&set(va[ID]))
        audit.check(t+' 内层有效样本',counts==[116,114,110],counts)
    with pd.ExcelFile(paths['Nested_Workbook_SHA256'],engine='openpyxl') as x:
        outer=pd.read_excel(x,sheet_name='15_预测器终选记录');outer_struct=pd.read_excel(x,sheet_name='13_结构最优配置');outer_perf=pd.read_excel(x,sheet_name='21_外层总体指标');checks=pd.read_excel(x,sheet_name='26_方法与结果核查')
    audit.check('03核查和模型身份',len(checks)==nm['Check_Count'] and checks.Status.eq('PASS').all() and len(outer_struct)==600 and len(outer)==200)
    with pd.ExcelFile(paths['Ablation_Workbook_SHA256'],engine='openpyxl') as x:
        holm=pd.read_excel(x,sheet_name='19_Holm校正结果');evidence=pd.read_excel(x,sheet_name='21_统计证据汇总');checks=pd.read_excel(x,sheet_name='22_方法与结果核查')
    audit.check('04核查及证据完整',len(checks)==bm['Check_Count'] and checks.Status.eq('PASS').all() and len(holm)==8 and len(evidence)==40)
    audit.check('全部输入读取期间未变',all(sha256_file(p)==hashes[k] for k,p in paths.items()))
    return dict(pre=pre,n=n,data=data,pm=pm,nm=nm,bm=bm,paths=paths,hashes=hashes,grid=grid,days=days,windows=windows,outer=outer,outer_struct=outer_struct,outer_perf=outer_perf,holm=holm,evidence=evidence)

# 03搜索的Outer_Fold=0表示全观测期；改写身份但不改候选、预测或排名。
def full_id(s):return str(s).replace('_fold00_','_full_')
class FullSink:
    """检查每个写出批次的样本、目标和随机集成逐样本均值。"""
    def __init__(self,sink,pre,n,train,target,windows):
        self.sink=sink;self.n=n;self.members={};self.n_checked=0;self.ensembles=0
        self.expected={w['Fold']:pre.window_frames(train,w)[1] for w in windows};self.target=target
    def add(self,d):
        first=d.iloc[0];i=int(first.Inner_Fold);q=self.expected[i]
        require(d.Target.eq(self.target).all() and d.Inner_Fold.eq(i).all() and canonical_keys(d.rename(columns={'Sample_ID':ID})).equals(canonical_keys(q)) and close(d.Observed,q[self.target]),'内层预测身份/实际值不匹配')
        key=(first.Feature_Group,first.Algorithm,first.Candidate_ID,i);stage=first.Stage
        if first.Algorithm in self.n.STOCHASTIC:
            if stage in ('inner_initial','inner_seed_review'):
                self.members.setdefault(key,{})[str(first.Seed)]=d.Predicted.to_numpy(dtype=float)
            elif stage=='inner_ensemble':
                members=self.members.pop(key);require(set(members)==set(map(str,self.n.SEEDS)),'集成成员缺失')
                p=np.stack([members[str(z)] for z in self.n.SEEDS]);expected=p.mean(axis=0) if np.isfinite(p).all() else np.full(len(d),np.nan)
                require(close(d.Predicted,expected),'内层集成预测与成员均值不一致');self.ensembles+=1
        self.n_checked+=1;d=d.copy();d['Model_ID']=d.Model_ID.map(full_id);self.sink.add(d)

def scope_search(search):
    # roles引用selected中的同一字典；重复改写幂等。
    for rows in [search['selected'],search['baseline_rows'],list(search['roles'].values()),*search['tables'].values()]:
        for r in rows:
            if 'Model_ID' in r:r['Model_ID']=full_id(r['Model_ID'])
            r['Evaluation_Scope']=INNER_SCOPE
    return search

def select_freeze_models(n,search,target):
    selected=search['selected'];roles={k:search['roles'][k] for k in PRIMARY_ROLES}
    for g,a in RESPONSE[target]:roles['Fixed_Response_'+g]=next(r for r in selected if r['Feature_Group']==g and r['Algorithm']==a)
    for r in search['baseline_rows']:roles['Baseline_'+r['Algorithm']]=r
    unique={r['Model_ID']:r for r in roles.values()}
    return roles,unique

def verify_search(n,pre,d,t,search,grid,windows,audit):
    tabs=search['tables'];selected=search['selected'];init=pd.DataFrame(tabs['initial_summary']);fold=pd.DataFrame(tabs['initial_fold']);ens=pd.DataFrame(tabs['ensemble_review']);short=pd.DataFrame(tabs['shortlist']);seeds=pd.DataFrame(tabs['seed_review']);
    count=5*sum(len(v) for v in grid.values());expect_n=sum(len(pre.window_frames(d,w)[1]) for w in windows)
    audit.check(t+' 初筛数量',len(init)==count and len(fold)==3*count)
    audit.check(t+' 结构数量',len(selected)==30 and len({(r['Feature_Group'],r['Algorithm']) for r in selected})==30)
    for g in GROUPS:
        for a in n.ALGORITHMS:
            z=init[(init.Feature_Group==g)&(init.Algorithm==a)];f=fold[(fold.Feature_Group==g)&(fold.Algorithm==a)]
            audit.check(t+' '+g+' '+a+' 候选身份/覆盖',set(z.Candidate_ID)=={r['Candidate_ID'] for r in grid[a]} and f.groupby('Candidate_ID').Inner_Fold.apply(lambda q:sorted(q)==[1,2,3]).all() and z.N.eq(expect_n).all())
            ok=z[z.Metric_Status=='SUCCESS'];q=f[f.Metric_Status=='SUCCESS'].groupby('Candidate_ID')[['N','SSE','SAE']].sum().reindex(ok.Candidate_ID)
            audit.check(t+' '+g+' '+a+' pooled复算',len(ok)>0 and close(np.sqrt(q.SSE/q.N),ok.RMSE) and close(q.SAE/q.N,ok.MAE))
            ranked=n.rank_valid(z.to_dict('records'));pool=ranked
            if a in n.STOCHASTIC:
                h=short[(short.Feature_Group==g)&(short.Algorithm==a)].sort_values('Shortlist_Rank');e=ens[(ens.Feature_Group==g)&(ens.Algorithm==a)&(ens.Inner_Fold==0)]
                audit.check(t+' '+g+' '+a+' 入围',[r['Candidate_ID'] for r in ranked[:n.SHORTLIST_N]]==h.Candidate_ID.tolist() and set(e.Candidate_ID)==set(h.Candidate_ID))
                for cid in h.Candidate_ID:
                    ss=seeds[(seeds.Feature_Group==g)&(seeds.Algorithm==a)&(seeds.Candidate_ID==cid)]
                    audit.check(t+' '+g+' '+cid+' 五种子记录',len(ss)==20 and set(ss.Seed.astype(str))==set(map(str,n.SEEDS)) and all(sorted(v.Inner_Fold.tolist())==[0,1,2,3] for _,v in ss.groupby('Seed')))
                pool=n.rank_valid(e.to_dict('records'))
            chosen=next(r for r in selected if r['Feature_Group']==g and r['Algorithm']==a)
            audit.check(t+' '+g+' '+a+' 终选',len(pool)>0 and chosen['Candidate_ID']==pool[0]['Candidate_ID'] and close(chosen['RMSE'],pool[0]['RMSE']))
    roles=n.choose_roles(selected,search['baseline_rows'])
    audit.check(t+' 角色及1%规则',all(roles[k]['Model_ID']==v['Model_ID'] for k,v in search['roles'].items()))
    for w in windows:
        ss=pd.DataFrame(tabs['samples']);ss=ss[ss.Inner_Fold==w['Fold']]
        tr,va=pre.window_frames(d,w)
        for role,frame in [('Train',tr),('Validation',va)]:
            actual=ss[ss.Role==role].rename(columns={'Sample_ID':ID})
            audit.check(t+' '+str(w['Fold'])+' '+role+' 身份',canonical_keys(actual).equals(canonical_keys(frame)))


def final_reference(pre,bundle,train,audit):
    state=bundle['Preprocessor_State'];t=bundle['Target'];g=bundle['Feature_Group'];mid=bundle['Model_ID']
    p=pre.transform_split_data(train,state,training=True);x=p['X_unscaled'];z=p['X'];sc=state['scaler']
    audit.check(mid+' scaler训练统计',close(sc.mean_,x.to_numpy().mean(axis=0)) and close(sc.var_,x.to_numpy().var(axis=0)) and close(z,(x.to_numpy()-sc.mean_)/sc.scale_))
    ref=train.copy().reset_index(drop=True)
    # 解释/响应的参考状态须用实际训练时填补的原始输入，而非推理中位数重新填补。
    for c in pre.RAW_INPUTS:
        if c in x:ref[c]=x[c].to_numpy(dtype=float)
    p2=pre.transform_split_data(ref,state,training=False)
    audit.check(mid+' 已插补参考状态复现',close(p2['X'],z) and close(p2['X_unscaled'],x))
    return dict(Target=t,Feature_Group=g,Feature_Columns=list(x.columns),Sample_IDs=[int(v) for v in train[ID]],
        Dates=[str(v.date()) for v in pd.to_datetime(train[DATE])],Unscaled=x.to_numpy(dtype=float),Scaled=z.to_numpy(dtype=float),
        Reference_Frame=ref,Imputation_Flags=p['imputation_flags'].Imputation_Flag.to_numpy(dtype=np.int64),Audit=p['audit'],Summary=p['imputation_summary'])


def fit_final_models(pre,n,train,t,search,signature,path,audit):
    roles,unique=select_freeze_models(n,search,t);bundles={};refs={};rows=defaultdict(list);preds={}
    rows['samples'].extend(pd.DataFrame({'Target':t,'Outer_Fold':0,'Inner_Fold':0,'Role':'Full_Train','Sample_ID':train[ID].to_numpy(dtype=np.int64),'Date':pd.to_datetime(train[DATE]).dt.strftime('%Y-%m-%d'),'Calendar_Day':train[DAY].to_numpy(dtype=np.int64),'Evaluation_Scope':FIT_SCOPE}).to_dict('records'))
    for mid,r in unique.items():
        bundle=n.fit_model_bundle(pre,train,r,fingerprints=signature);bundle['Evaluation_Scope']=FIT_SCOPE;bundle['Dependency_Versions']=signature['Dependency_Versions'];bundles[mid]=bundle
        audit.check(mid+' 训练身份/模型类型',bundle['Train_Sample_IDs']==[int(v) for v in train[ID]] and '_full_' in mid)
        result=n.predict_model_bundle(pre,bundle,train,return_members=True,training=True);p=result['Predicted'];preds[mid]=p
        a=bundle['Algorithm'];g=bundle['Feature_Group'];state=bundle['Preprocessor_State'];y=train[t].to_numpy(dtype=float)
        metric=n.calc_metrics(y,p);audit.check(mid+' 有限预测',metric['Metric_Status']=='SUCCESS' and metric['N']==len(train))
        common={'Target':t,'Model_ID':mid,'Feature_Group':g,'Algorithm':a,'Candidate_ID':r['Candidate_ID'],'Evaluation_Scope':FIT_SCOPE}
        rows['fit_metrics'].append({**common,'Model_Role':'Unique_Frozen_Model',**metric})
        def predrows(p,seed,role):
            return pd.DataFrame({**common,'Model_Role':role,'Seed':seed,'Sample_ID':train[ID].to_numpy(dtype=np.int64),'Date':pd.to_datetime(train[DATE]).dt.strftime('%Y-%m-%d').to_numpy(),'Calendar_Day':train[DAY].to_numpy(dtype=np.int64),'Observed':y,'Predicted':p,'Residual':p-y,'Negative_Flag':(p<0).astype(int),'Imputation_Flag':result['Imputation_Flag']}).to_dict('records')
        rows['fit_predictions'].extend(predrows(p,'ensemble' if a in n.STOCHASTIC else ('rule' if a in BASELINES else 'deterministic'),'Unique_Frozen_Model'))
        if a in BASELINES:
            audit.check(mid+' 基线无拟合',state is None and not bundle['Estimators'] and close(p,train[t+'_'+a]));continue
        audit.check(mid+' 成员均值',close(p,np.mean(np.stack(list(result['Members'].values())),axis=0)) and len(bundle['Seeds'])==(5 if a in n.STOCHASTIC else 1))
        for seed,info in zip(bundle['Seeds'],bundle['Fit_Info']):
            label=str(seed) if seed is not None else 'deterministic';mp=result['Members'][label]
            rows['member_fit'].append({**common,'Seed':label,**info,**n.calc_metrics(y,mp)})
            if info['Warning_N'] or info['Fit_Status']!='SUCCESS':rows['warnings'].append({**common,'Stage':'full_fit','Inner_Fold':0,'Seed':label,**info})
            rows['member_predictions'].extend(predrows(mp,label,'Member'))
        ref=final_reference(pre,bundle,train,audit)
        if g in refs:
            audit.check(mid+' 同组预处理一致',close(ref['Unscaled'],refs[g]['Unscaled']) and close(ref['Scaled'],refs[g]['Scaled']))
        else:
            refs[g]=ref;prefix={'Target':t,'Feature_Group':g,'Outer_Fold':0,'Inner_Fold':0,'Evaluation_Scope':FIT_SCOPE}
            rows['imputation'].extend(ref['Summary'].assign(**prefix).to_dict('records'));rows['imputation_detail'].extend(ref['Audit'].assign(**prefix).to_dict('records'))
            for j,c in enumerate(ref['Feature_Columns']):
                sc=state['scaler'];rows['scaler'].append({**prefix,'Feature_Index':j+1,'Feature':c,'Mean':float(sc.mean_[j]),'Variance':float(sc.var_[j]),'Scale':float(sc.scale_[j]),'Training_N':len(train),'Is_Constant':int(sc.var_[j]==0),'Near_Zero_Variance':int(sc.var_[j]<=1e-12),'Strategy':state['strategy'],'Train_ID_Fingerprint':fingerprint([int(v) for v in train[ID]])})
            for j,c in enumerate(ref['Feature_Columns']):
                rows['reference'].extend(pd.DataFrame({**prefix,'Sample_ID':ref['Sample_IDs'],'Date':ref['Dates'],'Calendar_Day':train[DAY].to_numpy(dtype=np.int64),'Feature_Index':j+1,'Feature':c,'Unscaled':ref['Unscaled'][:,j],'Scaled':ref['Scaled'][:,j],'Imputation_Flag':ref['Imputation_Flags']}).to_dict('records'))
            rr=ref['Reference_Frame'][[ID,DATE,DAY,*pre.RAW_INPUTS,*pre.history_columns(t),t]].copy();rr['Imputation_Flag']=ref['Imputation_Flags'];rr['Target']=t;rr['Feature_Group']=g;rows['reference_state'].extend(rr.to_dict('records'))
        if a=='ElasticNet':
            est=bundle['Estimators'][0];beta=np.asarray(est.coef_,dtype=float);sc=state['scaler'];raw=beta/sc.scale_;inter=float(est.intercept_);raw_inter=inter-float(np.dot(raw,sc.mean_))
            audit.check(mid+' EN原尺度复现',close(raw_inter+ref['Unscaled']@raw,p) and close(inter+ref['Scaled']@beta,p))
            for j,c in enumerate(bundle['Feature_Columns']):rows['coefficients'].append({**common,'Feature':c,'Feature_Index':j+1,'Standardized_Coefficient':float(beta[j]),'Raw_Coefficient':float(raw[j]),'Standardized_Intercept':inter,'Raw_Intercept':raw_inter,'Exact_Zero':bool(beta[j]==0),'Near_Zero':bool(abs(beta[j])<=1e-12),'Nonzero_N':int(np.count_nonzero(beta)),'Nonzero_Fraction':float(np.count_nonzero(beta)/len(beta))})
    mapping={k:r['Model_ID'] for k,r in roles.items()}
    for mid,b in bundles.items():b['Model_Roles']=[k for k,v in mapping.items() if v==mid]
    # 03同样的Models/Role_Mapping结构；训练参考另存于包内，保持普通字典。
    package={'Interface_Version':INTERFACE_VERSION,'Model_Bundle_Interface_Version':n.INTERFACE_VERSION,'Target':t,'Scope':'FULL_DATA','Outer_Fold':0,'Models':bundles,'Role_Mapping':mapping,'Training_Reference_By_Group':refs,'Fingerprints':signature,'Train_Sample_IDs':[int(v) for v in train[ID]],'Train_Date_Range':[str(train[DATE].iloc[0].date()),str(train[DATE].iloc[-1].date())]}
    package['Selection_Fingerprint']=fingerprint({'Role_Mapping':mapping,'Models':{m:dict(Params=b['Params'],Seeds=b['Seeds'],Feature_Columns=b['Feature_Columns']) for m,b in bundles.items()}})
    path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(package,path,compress=3);reloaded=joblib.load(path)
    audit.check(t+' 模型包身份',reloaded['Role_Mapping']==mapping and reloaded['Selection_Fingerprint']==package['Selection_Fingerprint'] and reloaded['Fingerprints']==signature)
    maxdiff=0.
    for mid,b in reloaded['Models'].items():
        pred=n.predict_model_bundle(pre,b,train,training=True);diff=float(np.max(np.abs(pred-preds[mid])));maxdiff=max(diff,maxdiff);audit.check(mid+' joblib训练读回预测',close(pred,preds[mid]),diff)
        if b['Preprocessor_State'] is not None:
            ref=reloaded['Training_Reference_By_Group'][b['Feature_Group']];p=n.predict_model_bundle(pre,b,ref['Reference_Frame'],training=False)
            audit.check(mid+' 参考状态推理复现',close(p,preds[mid]))
        roles_here=[k for k,v in mapping.items() if v==mid];rows['model_list'].append({'Target':t,'Model_ID':mid,'Feature_Group':b['Feature_Group'],'Algorithm':b['Algorithm'],'Candidate_ID':b['Candidate_ID'],'Params_JSON':jsonstr(b['Params']),'Roles_JSON':jsonstr(roles_here),'Seeds_JSON':jsonstr(b['Seeds']),'Feature_Columns_JSON':jsonstr(b['Feature_Columns']),'Training_N':len(train),'File':'models/'+path.name,'Reproduction_Max_Abs_Diff':diff,'Evaluation_Scope':FIT_SCOPE})
    for k,mid in mapping.items():
        r=roles[k];p=preds[mid];rows['fit_role_metrics'].append({'Target':t,'Model_Role':k,'Model_ID':mid,'Feature_Group':r['Feature_Group'],'Algorithm':r['Algorithm'],'Evaluation_Scope':FIT_SCOPE,**n.calc_metrics(train[t],p)})
    for k,r in roles.items():
        if k.startswith('Fixed_Response_'):rows['response'].append({**{x:v for x,v in r.items() if x!='Params'},'Model_Role':k,'Frozen':True,'Purpose':'TP primary response comparison' if t=='eff.TP' else 'Supplementary response/interpretation comparison'})
    rows['packages'].append({'Target':t,'File':'models/'+path.name,'SHA256':sha256_file(path),'Selection_Fingerprint':package['Selection_Fingerprint'],'Model_N':len(bundles),'Estimator_N':sum(len(b['Estimators']) for b in bundles.values()),'Train_N':len(train),'Reproduction_Max_Abs_Diff':maxdiff})
    rows['role_map'].extend({'Target':t,'Model_Role':k,'Model_ID':mid,'Frozen':True} for k,mid in mapping.items())
    return rows


def compare_outer_full_configs(ctx,tables):
    """仅报告配置差异，严禁从外层性能反选全量配置。"""
    active=set(tables['selected'].Target);rows=[];old=ctx['outer_struct'];new=tables['selected']
    for r in new.to_dict('records'):
        q=old[(old.Target==r['Target'])&(old.Feature_Group==r['Feature_Group'])&(old.Algorithm==r['Algorithm'])]
        require(len(q)==5,'03结构对照缺失')
        for v in q.to_dict('records'):
            rows.append({'Target':r['Target'],'Comparison_Type':'Structure','Model_Role':'Structure_Best','Outer_Fold':int(v['Outer_Fold']),'Outer_Model_ID':v['Model_ID'],'Outer_Feature_Group':v['Feature_Group'],'Outer_Algorithm':v['Algorithm'],'Outer_Candidate_ID':v['Candidate_ID'],'Outer_Params_JSON':v['Params_JSON'],'Full_Model_ID':r['Model_ID'],'Full_Feature_Group':r['Feature_Group'],'Full_Algorithm':r['Algorithm'],'Full_Candidate_ID':r['Candidate_ID'],'Full_Params_JSON':r['Params_JSON'],'Same_Structure':True,'Same_Configuration':v['Candidate_ID']==r['Candidate_ID'],'Outer_Inner_RMSE':v['RMSE'],'Full_Inner_RMSE':r['RMSE'],'Note':'different development windows; descriptive configuration comparison only'})
    for r in tables['roles'].to_dict('records'):
        q=ctx['outer'][(ctx['outer'].Target==r['Target'])&(ctx['outer'].Model_Role==r['Model_Role'])]
        require(len(q)==5,'03角色对照缺失')
        for v in q.to_dict('records'):
            same=v['Feature_Group']==r['Feature_Group'] and v['Algorithm']==r['Algorithm']
            rows.append({'Target':r['Target'],'Comparison_Type':'Role','Model_Role':r['Model_Role'],'Outer_Fold':int(v['Outer_Fold']),'Outer_Model_ID':v['Model_ID'],'Outer_Feature_Group':v['Feature_Group'],'Outer_Algorithm':v['Algorithm'],'Outer_Candidate_ID':v['Candidate_ID'],'Outer_Params_JSON':v['Params_JSON'],'Full_Model_ID':r['Model_ID'],'Full_Feature_Group':r['Feature_Group'],'Full_Algorithm':r['Algorithm'],'Full_Candidate_ID':r['Candidate_ID'],'Full_Params_JSON':r['Params_JSON'],'Same_Structure':same,'Same_Configuration':same and v['Candidate_ID']==r['Candidate_ID'],'Outer_Inner_RMSE':v['RMSE'],'Full_Inner_RMSE':r['RMSE'],'Note':'different development windows; descriptive configuration comparison only'})
    return pd.DataFrame(rows)


def evidence_table(ctx,tables):
    rows=[]
    for t in tables['selected'].Target.unique():
        q=ctx['holm'][ctx['holm'].Target==t];require(len(q)==2,'04 Holm结果缺失');ev=ctx['evidence'][ctx['evidence'].Target==t];sel=tables['roles'][(tables['roles'].Target==t)&(tables['roles'].Model_Role=='Selected_Predictor')].iloc[0]
        for v in q.to_dict('records'):
            e=ev[ev.Contrast_ID==v['Contrast_ID']].iloc[0]
            rows.append({'Target':t,'Baseline':v['Baseline'],'Evidence_Scope':OUTER_SCOPE,'Delta_RMSE':v['Delta_RMSE'],'Delta_MAE':v['Delta_MAE'],'Relative_RMSE_Gain_pct':v['Relative_RMSE_Gain_pct'],'RMSE_CI_Lower':v['RMSE_CI_Lower'],'RMSE_CI_Upper':v['RMSE_CI_Upper'],'P_Holm':v['P_Holm'],'Reject_H0':v['Reject_H0'],'Evidence_04':e['Evidence'],'CI_7d':e['RMSE_CI_7d'],'CI_14d':e['RMSE_CI_14d'],'CI_28d':e['RMSE_CI_28d'],'Selected_Full_Model_ID':sel.Model_ID,'Selected_Full_Algorithm':sel.Algorithm,'Selected_Full_Feature_Group':sel.Feature_Group,'Full_Selection_Scope':INNER_SCOPE,'Use_In_Selection':False,'Interpretation':'03/04 evidence applies to the evaluated selection procedure; not independent validation of 05 fitted model. Raw-input interpretation is associational, not causal.'})
    return pd.DataFrame(rows)


SHEETS=[('01_运行设置','settings'),('02_候选参数网格','grid'),('03_全量内层划分','windows'),('04_样本划分明细','samples'),('05_插补统计','imputation'),('06_插补追踪明细','imputation_detail'),('07_标准化参数','scaler'),('08_内层初筛分折指标','initial_fold'),('09_内层初筛汇总','initial_summary'),('10_随机复核入围清单','shortlist'),('11_随机种子评价','seed_review'),('12_随机集成评价','ensemble_review'),('13_结构最优配置','selected'),('14_历史基线评价','baseline_inner'),('15_最终模型角色','roles'),('16_固定响应模型','response'),('17_外层全量配置对照','compare'),('18_预测证据与用途','evidence'),('19_全量拟合指标','fit_metrics'),('20_全量拟合预测','fit_predictions'),('21_训练参考特征','reference'),('22_EN系数与截距','coefficients'),('23_模型固化清单','model_list'),('24_方法与结果核查','checks'),('25_训练警告与失败','warnings'),('26_最终成员拟合记录','member_fit'),('27_最终成员预测','member_predictions'),('28_训练参考状态','reference_state'),('29_全量角色拟合指标','fit_role_metrics'),('30_模型包文件清单','packages'),('31_冻结角色映射','role_map'),('32_03样本外指标参考','outer_perf')]


def verify_excel(path,tables):
    """全表头/维度；主要身份与拟合、参考矩阵逐值读回。空字符串与空单元格等价。"""
    wb=load_workbook(path,read_only=True,data_only=True)
    full={'13_结构最优配置','15_最终模型角色','16_固定响应模型','19_全量拟合指标','20_全量拟合预测','21_训练参考特征','22_EN系数与截距','23_模型固化清单','27_最终成员预测','28_训练参考状态','29_全量角色拟合指标','30_模型包文件清单','31_冻结角色映射','24_方法与结果核查'}
    def eq(a,b):
        if pd.isna(b) or (isinstance(b,str) and not b):return a is None or a==''
        if isinstance(b,(bool,np.bool_)):return a==bool(b)
        if isinstance(b,(int,float,np.integer,np.floating)):return isinstance(a,(int,float)) and math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-11)
        if isinstance(b,(datetime,pd.Timestamp,np.datetime64)):return pd.Timestamp(a)==pd.Timestamp(b)
        return str(a)==str(b)
    try:
        require(wb.sheetnames==[name for name,_ in tables],'Excel工作表读回失败')
        for name,d in tables:
            ws=wb[name];cols=list(d.columns) or ['No_Records'];head=next(ws.iter_rows(min_row=1,max_row=1,values_only=True));require(list(head)==cols and ws.max_row==len(d)+1 and ws.max_column==len(cols),'Excel结构读回失败 '+name)
            if not len(d):continue
            if len(d)<=5000 or name in full:
                for i,(a,b) in enumerate(zip(ws.iter_rows(min_row=2,values_only=True),d.itertuples(index=False,name=None)),2):require(all(eq(x,y) for x,y in zip(a,b)),f'Excel读回差异 {name} row {i}')
            else:
                a=next(ws.iter_rows(min_row=2,max_row=2,values_only=True));require(all(eq(x,y) for x,y in zip(a,d.iloc[0])),'Excel首行差异 '+name)
                count=0;last=None
                for a in ws.iter_rows(min_row=2,values_only=True):count+=1;last=a
                require(count==len(d) and all(eq(x,y) for x,y in zip(last,d.iloc[-1])),'Excel尾行/行数差异 '+name)
    finally:wb.close()


def draw_figures(out,tables,targets):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from PIL import Image
    out.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    records=[];colors=['#527DA9','#398477','#B87665'];n=len(targets);nr=(n+1)//2;nc=2 if n>1 else 1
    def panels():
        f,aa=plt.subplots(nr,nc,figsize=(10 if nc==2 else 6,3.8*nr),squeeze=False);axes=list(aa.ravel());
        for a in axes[n:]:a.set_visible(False)
        return f,axes[:n]
    def save(f,name):
        f.tight_layout();p=out/name;f.savefig(p,dpi=DPI,bbox_inches='tight',facecolor='white');plt.close(f)
        with Image.open(p) as img:
            require(img.format=='PNG' and all(abs(x-DPI)<.1 for x in img.info.get('dpi',(0,0))),'PNG格式/DPI核查失败')
            records.append({'file':'figures/'+name,'SHA256':sha256_file(p),'Pixel_Size':list(img.size),'DPI':list(img.info['dpi'])})
    f,aa=panels()
    for a,t in zip(aa,targets):
        q=tables['selected'][tables['selected'].Target==t].pivot(index='Feature_Group',columns='Algorithm',values='RMSE').reindex(GROUPS)
        im=a.imshow(q,cmap='viridis_r',aspect='auto');a.set_xticks(range(len(q.columns)));a.set_xticklabels(q.columns,rotation=35,ha='right');a.set_yticks(range(5));a.set_yticklabels(GROUPS);a.set_title(SHORT[t]+' | Inner selection RMSE');f.colorbar(im,ax=a,label='mg/L',shrink=.8)
    save(f,'full_inner_model_comparison.png')
    f,aa=panels()
    for a,t in zip(aa,targets):
        r=tables['roles'][tables['roles'].Target==t].set_index('Model_Role');b=tables['baseline_inner'];b=b[(b.Target==t)&(b.Inner_Fold==0)].set_index('Algorithm');vals=[r.loc['Best_ML','RMSE'],b.loc['lag1','RMSE'],b.loc['roll3','RMSE']];a.bar(['Best ML','lag1','roll3'],vals,color=colors);a.set_ylabel('Inner RMSE (mg/L)');a.set_title(SHORT[t]+' | Selected: '+str(r.loc['Selected_Predictor','Algorithm']))
    save(f,'final_predictor_comparison.png')
    f,aa=panels()
    for a,t in zip(aa,targets):
        r=tables['roles'];r=r[(r.Target==t)&r.Model_Role.isin(PRIMARY_ROLES)].set_index('Model_Role').reindex(PRIMARY_ROLES);a.axis('off');a.set_title(SHORT[t]+' | Full-data selection');tab=a.table(cellText=[[str(k).replace('Best_Historical_Baseline','Historical baseline').replace('Selected_Predictor','Selected predictor'),str(v.Feature_Group),str(v.Algorithm)] for k,v in r.iterrows()],colLabels=['Role','Group','Algorithm'],cellLoc='left',loc='center',colWidths=[.43,.29,.28]);tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.6)
    save(f,'final_model_selection.png')
    for scatter,name in [(False,'full_fit_timeseries.png'),(True,'full_fit_scatter.png')]:
        f,aa=panels()
        for a,t in zip(aa,targets):
            r=tables['role_map'];r=r[(r.Target==t)&(r.Model_Role=='Selected_Predictor')].iloc[0];q=tables['fit_predictions'];q=q[q.Model_ID==r.Model_ID].sort_values('Calendar_Day')
            if scatter:
                a.scatter(q.Observed,q.Predicted,s=7,alpha=.55,color=colors[0]);lo=min(q.Observed.min(),q.Predicted.min());hi=max(q.Observed.max(),q.Predicted.max());a.plot([lo,hi],[lo,hi],'--',color='0.5');a.set_xlabel('Observed (mg/L)');a.set_ylabel('Fitted (mg/L)')
            else:
                a.plot(pd.to_datetime(q.Date),q.Observed,label='Observed',lw=.8,color='0.35');a.plot(pd.to_datetime(q.Date),q.Predicted,label='Fitted',lw=.8,color=colors[0]);a.legend(frameon=False,fontsize=8);a.tick_params(axis='x',rotation=25);a.set_ylabel('mg/L')
            a.set_title(SHORT[t]+' | In-sample fit (not test)')
        save(f,name)
    f,aa=panels()
    for a,t in zip(aa,targets):
        q=tables['compare'];q=q[(q.Target==t)&(q.Comparison_Type=='Role')&q.Model_Role.isin(PRIMARY_ROLES)];z=q.pivot(index='Model_Role',columns='Outer_Fold',values='Same_Configuration').reindex(PRIMARY_ROLES);a.imshow(z.astype(int),vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#dddddd','#398477']),aspect='auto');a.set_xticks(range(5));a.set_xticklabels(['Fold '+str(i) for i in range(1,6)]);a.set_yticks(range(5));a.set_yticklabels([v.replace('Best_Historical_Baseline','Historical baseline') for v in PRIMARY_ROLES],fontsize=8);a.set_title(SHORT[t]+' | Green: same full configuration')
    save(f,'outer_full_config_comparison.png')
    f,aa=panels()
    for a,t in zip(aa,targets):
        q=tables['coefficients'];q=q[q.Target==t] if 'Target' in q else q
        if q.empty:a.text(.5,.5,'No Elastic Net model frozen',ha='center',va='center',transform=a.transAxes);a.set_title(SHORT[t]);continue
        z=q.pivot(index='Feature',columns='Model_ID',values='Standardized_Coefficient');z=z.reindex(z.abs().max(axis=1).sort_values().index);z.columns=[c.split('_full_')[-1] for c in z.columns];z.plot.barh(ax=a,width=.8,legend=True,fontsize=7);a.axvline(0,color='0.5',lw=.7);a.set_title(SHORT[t]+' | Standardized coefficients');a.legend(fontsize=6,frameon=False)
    save(f,'elastic_net_coefficients.png')
    return records


def checkpoint_paths(directory,t,fmt):
    prefix=SHORT[t]+'_full';return {'inner':directory/(prefix+'.'+fmt),'model':directory/(prefix+'.joblib'),'rows':directory/(prefix+'_rows.joblib'),'meta':directory/(prefix+'.json')}


def save_checkpoint(paths,signature,t,shard,model,rows,checks,count):
    root=paths['meta'].parent;root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkpoint_',dir=root) as tmp:
        d={k:Path(tmp)/v.name for k,v in paths.items()};shutil.copy2(shard,d['inner']);shutil.copy2(model,d['model']);joblib.dump({'rows':dict(rows),'checks':checks,'count':int(count)},d['rows'],compress=3)
        d['meta'].write_text(json.dumps({'Signature':signature,'Target':t,'SHA256':{k:sha256_file(d[k]) for k in ['inner','model','rows']}},ensure_ascii=False,allow_nan=False),encoding='utf-8')
        for k in ['inner','model','rows','meta']:os.replace(d[k],paths[k])


def restore_checkpoint(paths,signature,t,shard,model):
    if not paths['meta'].is_file():return None
    try:
        m=read_json(paths['meta']);require(m['Signature']==signature and m['Target']==t,'检查点身份不符');require(all(sha256_file(paths[k])==m['SHA256'][k] for k in ['inner','model','rows']),'检查点哈希不符');x=joblib.load(paths['rows']);require(len(x['rows']['selected'])==30 and all(r['Status']=='PASS' for r in x['checks']) and x['rows']['packages'][0]['SHA256']==sha256_file(paths['model']),'检查点未完整完成');shutil.copy2(paths['inner'],shard);shutil.copy2(paths['model'],model);return x
    except Exception as exc:LOG.warning('%s 检查点不可用，重新计算：%s',t,exc);return None


def verify_saved_inner(n,path,fmt,expected):
    """合并后的文件读回记录数、字段及所有批次可读性；03 _merge_inner 已核查CSV全行。"""
    if fmt=='parquet':
        import pyarrow.parquet as pq
        pf=pq.ParquetFile(str(path));require(pf.schema_arrow.names==n.PRED_COLUMNS,'Parquet列名错误');require(sum(b.num_rows for b in pf.iter_batches(batch_size=50000))==expected,'Parquet读回行数错误')


def load_model_freeze_results(output_dir=OUTPUT_DIR,load_tables=True,verify_models=False,verify_inner=False):
    d=Path(output_dir);m=read_json(d/MANIFEST);require(m['Run_Status']=='SUCCESS' and m['Readback_Verified'] is True and m['Interface_Version']==INTERFACE_VERSION,'05未正式发布');require(fingerprint(m['Config'])==m['Config_Fingerprint'] and sha256_file(d/WORKBOOK)==m['Workbook_SHA256'],'05配置/Excel指纹不匹配');require(sha256_file(Path(__file__))==m['Fingerprints']['Model_Freeze_Script_SHA256'],'05代码版本变化')
    if verify_models:
        for r in m['Model_Packages']:require(sha256_file(d/r['File'])==r['SHA256'],'05模型包哈希错误')
    if verify_inner:require(sha256_file(d/m['Inner_Predictions_File'])==m['Inner_Predictions_SHA256'],'05内层预测哈希错误')
    if not load_tables:return m
    names=['13_结构最优配置','15_最终模型角色','16_固定响应模型','18_预测证据与用途','19_全量拟合指标','23_模型固化清单','29_全量角色拟合指标','31_冻结角色映射']
    return pd.read_excel(d/WORKBOOK,sheet_name=names,engine='openpyxl'),m


def load_final_package(target,output_dir=OUTPUT_DIR,manifest=None):
    """仅加载可信本项目包，正式状态及文件指纹核查。"""
    d=Path(output_dir);m=manifest if manifest is not None else load_model_freeze_results(d,load_tables=False)
    require(m['Run_Status']=='SUCCESS' and m['Interface_Version']==INTERFACE_VERSION,'非正式05模型包');require(target in TARGETS,'目标未知')
    rows=[r for r in m['Model_Packages'] if r['Target']==target];require(len(rows)==1,'目标模型包缺失');r=rows[0];p=d/r['File'];require(sha256_file(p)==r['SHA256'],'模型包指纹不符');b=joblib.load(p);require(b['Target']==target and b['Scope']=='FULL_DATA' and b['Fingerprints']==m['Fingerprints'] and b['Selection_Fingerprint']==r['Selection_Fingerprint'],'全量模型包身份不符');return b


def get_training_reference(package,role_or_id):
    mid=package['Role_Mapping'].get(role_or_id,role_or_id);b=package['Models'][mid];require(b['Preprocessor_State'] is not None,'历史基线无训练Scaler/机理矩阵');return package['Training_Reference_By_Group'][b['Feature_Group']]


def predict_final(pre,n,package,role_or_id,frame,training=False,return_members=False):
    mid=package['Role_Mapping'].get(role_or_id,role_or_id);require(package['Scope']=='FULL_DATA' and mid in package['Models'],'模型角色不存在或不是全量包');return n.predict_model_bundle(pre,package['Models'][mid],frame,training=training,return_members=return_members)


def run(args):
    start=time.perf_counter();versions=check_dependencies(args.inner_format);audit=Audit();root=Path(args.root).resolve();out=root/'outputs'/('05_model_freeze_smoke' if args.smoke_test else '05_model_freeze');out.mkdir(parents=True,exist_ok=True)
    LOG.info('[1/6] 核查01—04正式数据、代码及结果血缘')
    ctx=load_project_context(root,audit);pre,n=ctx['pre'],ctx['n'];targets=TARGETS[:1] if args.smoke_test else TARGETS;grid=n.build_parameter_grid(args.smoke_test);windows=ctx['windows']
    config={'Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Mode':'SMOKE_TEST' if args.smoke_test else 'FORMAL','Targets':targets,'Calendar_Days':ctx['days'],'Inner_Windows':windows,'Feature_Groups':ctx['pm']['Feature_Groups'],'Parameter_Grid':grid,'Algorithms':n.ALGORITHMS,'Random_Seeds':n.SEEDS,'Shortlist_N':n.SHORTLIST_N,'RMSE_Tie_Tolerance':n.TOL,'Baseline_Tolerance':n.BASELINE_TOLERANCE,'Strategy':'linear_median','Validation_Imputation':'training medians only','Selection':'03 inner pooled RMSE, five-seed ensemble and 1% historical baseline preference','Fixed_Response':RESPONSE,'Primary_Roles':PRIMARY_ROLES,'Both_Baselines_Frozen':True,'Best_Group_Roles':'selection summary only unless separately frozen','03_04_Results_Used_For_Selection':False,'Independent_Test_Performance':False,'Evaluation_Scopes':[INNER_SCOPE,FIT_SCOPE,OUTER_SCOPE],'Full_Inner_Outer_Fold_Sentinel':0,'Inner_Format':args.inner_format,'Figures_Enabled':not args.no_figures,'Figure_Format':'png','Figure_DPI':DPI,'Figure_Background':'white','Thread_Limit_Per_Fit':1,'Resume_Unit':'complete target only with matching fingerprint and file hashes','History_Availability':'strict earlier date observations assumed available; actual laboratory release time unknown'}
    signature={**ctx['hashes'],'Model_Freeze_Script_SHA256':sha256_file(Path(__file__)),'Config_Fingerprint':fingerprint(config),'Dependency_Versions':versions};sig=fingerprint(signature);allrows=defaultdict(list);total=0;resumed=0
    with tempfile.TemporaryDirectory(prefix='.run_',dir=out) as tmp:
        stage=Path(tmp);(stage/'models').mkdir();shards=[]
        LOG.info('[2/6] 完整观测期内层搜索：%d目标，3内层折，%d进程',len(targets),args.jobs)
        with threadpool_limits(limits=1),parallel_backend('loky',inner_max_num_threads=1):
            with Parallel(n_jobs=args.jobs,verbose=0,batch_size='auto',pre_dispatch='2*n_jobs') as parallel:
                for t in targets:
                    shard=stage/(SHORT[t]+'_full.'+args.inner_format);model=stage/'models'/(SHORT[t]+'_full.joblib');cp=checkpoint_paths(out/'checkpoints'/sig,t,args.inner_format)
                    cached=restore_checkpoint(cp,signature,t,shard,model) if args.resume else None
                    if cached is not None:rows=cached['rows'];count=cached['count'];audit.rows.extend(cached['checks']);resumed+=1;LOG.info('%s 恢复完整检查点',t)
                    else:
                        before=len(audit.rows);train=ctx['data'][t].copy().reset_index(drop=True)
                        with n.InnerSink(shard,args.inner_format) as sink:
                            verified_sink=FullSink(sink,pre,n,train,t,windows)
                            search=n.run_inner_search(pre,train,t,ctx['days'],ctx['days'],outer_fold=0,grid=grid,parallel=parallel,sink=verified_sink);count=sink.count
                            audit.check(t+' 内层逐批样本及集成复算',verified_sink.n_checked>0 and verified_sink.ensembles==len(search['tables']['shortlist'])*3, f'batches={verified_sink.n_checked}, ensembles={verified_sink.ensembles}')
                        scope_search(search);verify_search(n,pre,train,t,search,grid,windows,audit);rows=search['tables'];LOG.info('%s 内层选择完成；拟合并固化指定模型',t)
                        frozen=fit_final_models(pre,n,train,t,search,signature,model,audit)
                        for k,v in frozen.items():rows[k].extend(v)
                        if args.resume:save_checkpoint(cp,signature,t,shard,model,rows,audit.rows[before:],count)
                    for k,v in rows.items():allrows[k].extend(v)
                    shards.append(shard);total+=count;LOG.info('%s 完成，累计内层预测 %d 行',t,total)
        LOG.info('[3/6] 汇总、模型配置对照及独立复算')
        tables={k:pd.DataFrame(v) for k,v in allrows.items()}
        for key in ['warnings','imputation_detail','coefficients']:tables.setdefault(key,pd.DataFrame(columns=['No_Records']))
        tables['roles']['Frozen']=tables['roles'].Model_ID.isin(tables['model_list'].Model_ID);tables['compare']=compare_outer_full_configs(ctx,tables);tables['evidence']=evidence_table(ctx,tables);tables['outer_perf']=ctx['outer_perf'][ctx['outer_perf'].Target.isin(targets)].assign(Evaluation_Scope=OUTER_SCOPE,Applies_To_Full_Model=False)
        tables['grid']=pd.DataFrame([{'Algorithm':a,'Candidate_ID':r['Candidate_ID'],'Params_JSON':jsonstr(r['Params'])} for a in n.ALGORITHMS for r in grid[a]])
        audit.check('结构数量',len(tables['selected'])==len(targets)*30);audit.check('全量包数量',len(tables['packages'])==len(targets));audit.check('指定响应模型',len(tables['response'])==sum(len(RESPONSE[t]) for t in targets));audit.check('模型标识独立',tables['model_list'].Model_ID.str.contains('_full_',regex=False).all() and not tables['model_list'].Model_ID.duplicated().any());audit.check('外层和全量指标标签隔离',tables['fit_metrics'].Evaluation_Scope.eq(FIT_SCOPE).all() and tables['outer_perf'].Evaluation_Scope.eq(OUTER_SCOPE).all() and tables['selected'].Evaluation_Scope.eq(INNER_SCOPE).all())
        for mid,q in tables['fit_predictions'].groupby('Model_ID',sort=False):
            t=q.Target.iloc[0];r=tables['fit_metrics'][tables['fit_metrics'].Model_ID==mid].iloc[0];d=ctx['data'][t];keys=q.rename(columns={'Sample_ID':ID});audit.check(mid+' 全量预测身份及误差',canonical_keys(keys).equals(canonical_keys(d)) and close(q.Observed,d[t]) and n._metric_equal(n.calc_metrics(q.Observed,q.Predicted),r))
        sr=tables['seed_review'];extra=int(((sr.Inner_Fold>0)&(~sr.Reused_Initial_Seed.astype(bool))).sum());initial=len(tables['initial_fold']);final=len(tables['member_fit']);fits=initial+extra+final
        if not args.smoke_test:audit.check('完整初筛拟合数',initial==16920 and len(tables['initial_summary'])==5640)
        audit.check('全量模型成员数',final==tables['packages'].Estimator_N.sum())
        audit.check('选择前未使用03/04指标',not config['03_04_Results_Used_For_Selection'] and tables['evidence'].Use_In_Selection.eq(False).all())
        setting={k:v for k,v in config.items() if k!='Parameter_Grid'};tables['settings']=pd.DataFrame([{'Setting':k,'Value':jsonstr(v) if isinstance(v,(dict,list,tuple)) else str(v)} for k,v in setting.items()]+[{'Setting':'Parameter_Grid','Value':'02_候选参数网格及JSON清单'},{'Setting':'Fingerprints','Value':jsonstr(signature)},{'Setting':'Actual_Initial_Fits','Value':str(initial)},{'Setting':'Actual_Extra_Seed_Fits','Value':str(extra)},{'Setting':'Actual_Final_Fits','Value':str(final)},{'Setting':'Inner_Prediction_Rows','Value':str(total)},{'Setting':'Parallel_Jobs','Value':str(args.jobs)},{'Setting':'Resume_Enabled','Value':str(args.resume)},{'Setting':'Resumed_Targets','Value':str(resumed)}]);tables['checks']=pd.DataFrame(audit.rows)
        LOG.info('[4/6] 合并内层预测、导出Excel并读回')
        inner_name='full_inner_predictions.'+args.inner_format;inner_path=stage/inner_name;n._merge_inner(shards,inner_path,args.inner_format,total);verify_saved_inner(n,inner_path,args.inner_format,total)
        sheet_tables=[(name,tables[key]) for name,key in SHEETS];book=stage/WORKBOOK;n._write_workbook(book,sheet_tables);verify_excel(book,sheet_tables)
        LOG.info('[5/6] 生成PNG和检查模型包文件')
        figs=[] if args.no_figures else draw_figures(stage/'figures',tables,targets)
        records=tables['packages'].to_dict('records')
        require(all(sha256_file(stage/r['File'])==r['SHA256'] for r in records),'模型包哈希变化');require(all(sha256_file(p)==signature[k] for k,p in ctx['paths'].items()) and sha256_file(Path(__file__))==signature['Model_Freeze_Script_SHA256'],'运行期间输入/脚本变化')
        manifest={'Run_Status':'SMOKE_TEST' if args.smoke_test else 'SUCCESS','Script_Version':VERSION,'Interface_Version':INTERFACE_VERSION,'Run_UTC':utcnow(),'Config':config,'Config_Fingerprint':signature['Config_Fingerprint'],'Fingerprints':signature,'Input_Paths':{k:str(v) for k,v in ctx['paths'].items()},'Output_Workbook':str(out/WORKBOOK),'Workbook_SHA256':sha256_file(book),'Inner_Predictions_File':inner_name,'Inner_Predictions_SHA256':sha256_file(inner_path),'Inner_Predictions_Rows':int(total),'Initial_Candidate_Count':len(tables['initial_summary']),'Initial_Fit_Count':initial,'Extra_Seed_Fit_Count':extra,'Final_Estimator_Fit_Count':final,'Actual_Fit_Count':fits,'Planned_Inner_Fit_Count':19080,'Structure_Selection_Count':len(tables['selected']),'Full_Train_Counts':{t:len(ctx['data'][t]) for t in targets},'Model_Packages':records,'Frozen_Model_Count':len(tables['model_list']),'Frozen_Role_Count':len(tables['role_map']),'Full_Fit_Prediction_Count':len(tables['fit_predictions']),'Training_Reference_Rows':len(tables['reference']),'Worksheet_Rows':{name:len(d) for name,d in sheet_tables},'Check_Count':len(audit.rows),'Readback_Verified':True,'Readback_Scope':'Excel all headers/dimensions; full small tables and key fit/reference/model tables; large candidate tables row counts and endpoints; inner file readback and model prediction reproduction','Dependency_Versions':versions,'Figures':figs,'Elapsed_Seconds':time.perf_counter()-start,'Resume_Enabled':args.resume,'Resumed_Targets':resumed,'Parallel_Jobs':args.jobs,'Independent_External_Validation':False,'Interpretation_Note':'03/04 evidence remains sample-out evaluation of the selection procedure, not evidence for a particular full-data model; full fit only for reproduction and description.'}
        (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        LOG.info('[6/6] 发布结果，运行清单最后发布')
        # Only overwrite the explicitly produced output files; do not remove unrelated files.
        for rel in [WORKBOOK,inner_name]+[r['File'] for r in records]+[r['file'] for r in figs]+[MANIFEST]:
            dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,dest)
    LOG.info('完成：%s；内层拟合 %d；最终成员拟合 %d；核查 %d 项',manifest['Run_Status'],initial+extra,final,len(audit.rows));return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=PROJECT_ROOT);parser.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1));parser.add_argument('--inner-format',choices=['parquet','csv.gz'],default='parquet');parser.add_argument('--resume',action='store_true');parser.add_argument('--no-figures',action='store_true');parser.add_argument('--smoke-test',action='store_true');args=parser.parse_args();require(args.jobs>=1,'--jobs必须为正整数')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',datefmt='%H:%M:%S',stream=sys.stdout)
    try:run(args)
    except Exception:LOG.exception('05运行失败，不发布新的SUCCESS清单');sys.exit(1)

if __name__=='__main__':main()
