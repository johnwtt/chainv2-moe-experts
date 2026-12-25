"""Frozen, restartable BERT-v4 EDR experiment; no test-based model selection.

Scenario head remains the existing backbone/head protocol. Family posterior is
sum of scenario posteriors. Fixed 3-seed probability mean is the deployment
candidate; every seed is reported. Calibration uses training provenance groups.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch

import bert_v2_eval as V
from attack_families import FAMILIES, SCENARIO_FAMILY, families_for
from edr_context import EDR_COLS
from eval_capture import wilson
from flow_context import add_context, _trailing_distinct

BASE=['archive_caps/capA','archive_caps/capA2']+[f'capR{i}' for i in range(1,7)]
AUG=[f'aug/capR{i}aug' for i in range(1,7)]
TESTS=['capR9','testmix/capR9aug','capR8mix']
ROOT=Path('edr_results')
TOKEN_CACHE=False


def gpu_guard():
    """Never start when any existing GPU process uses >8 GiB; don't touch it."""
    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    jobs=[]
    for line in out.strip().splitlines():
        pid,mem=[int(v.strip()) for v in line.split(',')]
        if pid!=os.getpid(): jobs.append((pid,mem))
    if any(mem>8192 for _,mem in jobs): raise RuntimeError('GPU busy (>8 GiB existing process): '+repr(jobs))
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
    if free<6500: raise RuntimeError('GPU free memory below 6500 MiB; retry later')
    print('GPU_CHECK',jobs,'free_MiB',free,flush=True)


def causal_context(df):
    """v4 counts, with dst-port cardinality corrected to past-only trailing window.

    Original add_context's dst_ports uses an entire bucket, including future
    flows. Use this same correction in ALL lanes, including non-EDR comparisons.
    """
    out=add_context(df)
    out['ctx_dst_ports']=_trailing_distinct(pd.factorize(df.IPV4_SRC_ADDR)[0],df.L4_DST_PORT.to_numpy(),df.FLOW_START.to_numpy(float),10.)
    return out


def read_capture(directory):
    df=pd.read_csv(f'{directory}/lab_flows.csv',low_memory=False)
    families_for(df.Scenario)
    ctx=causal_context(df)
    # Stable split shared by originals and their IP/time/port-remapped copies.
    # Raw statistical signatures group duplicates across all captures and AUG.
    keys=[c for c in V.E.FEATURES if c not in ('L4_SRC_PORT','L4_DST_PORT')]+['Scenario']
    h=pd.util.hash_pandas_object(df[keys],index=False).to_numpy(np.uint64)
    bucket=(h % 10).astype(int)
    df['_split']=np.where(bucket==0,'cal',np.where(bucket==1,'val','train'))
    df['_capture']=directory
    return df,ctx


def load_training(aug, held_capture=None, held_scenario=None):
    frames=[];contexts=[];held=[];heldctx=[]
    directories=BASE+(AUG if aug else [])
    for directory in directories:
        df,ctx=read_capture(directory)
        is_held=directory==held_capture or (held_capture and directory=='aug/'+held_capture+'aug')
        if is_held:
            if directory==held_capture:
                held.append(df);heldctx.append(ctx)
            continue
        if held_scenario:
            m=df.Scenario.eq(held_scenario)
            # Score original captures only; augmented replicas excluded from train.
            if not directory.startswith('aug/') and m.any():
                held.append(df[m]);heldctx.append(ctx[m])
            df=df[~m];ctx=causal_context(df)
        frames.append(df);contexts.append(ctx)
    df=pd.concat(frames,ignore_index=True)
    ctx=pd.concat(contexts,ignore_index=True)
    # Restrict benign calibration to originals. Synthetic mixtures reuse slices
    # of the same background, which must not inflate its apparent sample size.
    masks={s:df._split.eq(s) for s in ('train','cal','val')}
    masks['cal'] &= ~df._capture.str.startswith('aug/')
    # Bound calibration/validation cost by deterministic provenance order,
    # selected without any model outputs. Keep every attack, <=50k benign.
    output={}
    for split,m in masks.items():
        ids=np.flatnonzero(m.to_numpy())
        if split!='train':
            ben=ids[df.Scenario.iloc[ids].eq('benign').to_numpy()]
            att=ids[df.Scenario.iloc[ids].ne('benign').to_numpy()]
            rng=np.random.default_rng(20261118)
            if len(ben)>50000: ben=np.sort(rng.choice(ben,50000,replace=False))
            ids=np.sort(np.r_[ben,att])
        output[split]=(df.iloc[ids].reset_index(drop=True),ctx.iloc[ids].reset_index(drop=True))
    if held: output['held']=(pd.concat(held,ignore_index=True),pd.concat(heldctx,ignore_index=True))
    return output


def family_probs(p, classes):
    out=np.zeros((len(p),len(FAMILIES)),dtype=np.float32)
    for i,s in enumerate(classes): out[:,FAMILIES.index(SCENARIO_FAMILY[s])]+=p[:,i]
    return out


def predict(model,tok,variant,df,ctx,device):
    if TOKEN_CACHE:
        return cached_predict(model,tok,variant,df,ctx,device)
    # Smaller inference chunks protect the shared T4; do not change default API.
    out=[]
    for start in range(0,len(df),1024):
        p=V.predict_proba(model,tok,variant,df.iloc[start:start+1024],ctx.iloc[start:start+1024],device)
        out.append(p)
    return np.concatenate(out)


def calibrated_threshold(df,p):
    scores=1-p[df.Scenario.eq('benign').to_numpy(),0]
    if len(scores)<100: raise ValueError('Too few training-only benign calibration flows')
    return float(np.quantile(scores,.99,method='higher'))


def metrics(df,p,threshold):
    fam=np.array(families_for(df.Scenario));scen=df.Scenario.to_numpy()
    score=1-p[:,0];alert=score>threshold
    # Conditional attack-family decision, gated by the calibrated attack score.
    label=np.array(FAMILIES)[1+np.argmax(p[:,1:],axis=1)]
    label=np.where(alert,label,'benign')
    rows=[]
    def add(group,key,m):
        n=int(m.sum());k=int((alert&m).sum());lo,hi=wilson(k,n)
        correct=int(((label==fam)&m).sum())
        rows.append(dict(group=group,key=key,n=n,k=k,rate=k/n if n else None,ci_lo=lo/100,ci_hi=hi/100,classified_correct=correct,classification_recall=correct/n if n else None))
    add('all','attack',fam!='benign');add('all','benign_FAR',fam=='benign')
    add('all','CALDERA',np.char.startswith(scen.astype(str),'CALDERA_'))
    add('all','lateral_push_Worm',np.isin(scen,['CALDERA_Worm','T1105-3_scp_push','T1105-5_sftp_push']))
    for family in FAMILIES: add('family',family,fam==family)
    for scenario in sorted(set(scen)): add('scenario',scenario,scen==scenario)
    if 'L4_DST_PORT' in df:
        m=df.L4_DST_PORT.eq(1878).to_numpy()|df.L4_SRC_PORT.eq(1878).to_numpy()
        add('port_shift','benign_1878',m&(fam=='benign'))
        add('port_shift','C2_1878',m&(fam=='c2_tasking_beacon'))
        add('port_shift','attack_1878',m&(fam!='benign'))
        add('port_shift','CALDERA_1878',m&np.char.startswith(scen.astype(str),'CALDERA_'))
    cm=pd.crosstab(pd.Categorical(fam,categories=FAMILIES),pd.Categorical(label,categories=FAMILIES),dropna=False)
    return rows,cm


def write_scores(out,name,df,p,threshold):
    rows,cm=metrics(df,p,threshold)
    pd.DataFrame(rows).to_csv(out/(name+'.metrics.csv'),index=False)
    cm.to_csv(out/(name+'.confusion.csv'))
    np.save(out/(name+'.family.npy'),p)


def run(args):
    global TOKEN_CACHE
    TOKEN_CACHE=not args.held_capture and not args.held_scenario and not args.drop
    ROOT.mkdir(exist_ok=True)
    out=ROOT/args.name;out.mkdir(exist_ok=True)
    done=out/'done.json'
    if done.exists(): print('ALREADY_DONE',args.name,flush=True);return
    V.EDR=args.edr;V.SEED=args.seed;V.DROP=tuple(args.drop.split(',')) if args.drop else ();V.PERTURB=args.perturb
    split=load_training(args.aug,args.held_capture,args.held_scenario)
    tr,ctx=split['train'];cal,cc=split['cal'];val,vc=split['val']
    if tr.Scenario.eq('benign').sum()==0: raise ValueError('No benign training rows')
    metadata=dict(vars(args),backbone=V.MODEL,epochs=V.EPOCHS,lr=V.LR,maxlen=V.MAXLEN,per_class=V.PER_CLASS,split_sizes={k:len(v[0]) for k,v in split.items()},calibration='training statistical-signature hash bucket 0 only, benign, originals only',context='causal trailing dst_ports in every lane',test_tuning=False)
    (out/'protocol.json').write_text(json.dumps(metadata,indent=2))
    print('TRAIN_START',args.name,metadata['split_sizes'],flush=True)
    gpu_guard();device=torch.device('cuda')
    torch.set_num_threads(4)
    start=time.time()
    model,tok,classes=V.train_variant(args.variant,tr,ctx,device)
    model.save_pretrained(out/'model');tok.save_pretrained(out/'model')
    (out/'classes.json').write_text(json.dumps(classes))
    # Threshold is frozen before any test data is loaded.
    cp=family_probs(predict(model,tok,args.variant,cal,cc,device),classes)
    threshold=calibrated_threshold(cal,cp)
    (out/'threshold.json').write_text(json.dumps({'threshold':threshold,'target_calibration_FAR':.01,'n_benign':int(cal.Scenario.eq('benign').sum())},indent=2))
    write_scores(out,'cal',cal,cp,threshold)
    vp=family_probs(predict(model,tok,args.variant,val,vc,device),classes)
    write_scores(out,'val',val,vp,threshold)
    for name in (['held'] if 'held' in split else TESTS):
        if name=='held': df,c=split['held']
        else: df,c=read_capture(name)
        p=family_probs(predict(model,tok,args.variant,df,c,device),classes)
        write_scores(out,name.replace('/','_'),df,p,threshold)
        print('SCORED',args.name,name,len(df),flush=True)
        del df,c,p;gc.collect()
    done.write_text(json.dumps(dict(seconds=time.time()-start,threshold=threshold),indent=2))
    print('EXPERIMENT_DONE',args.name,'seconds',time.time()-start,flush=True)


@torch.no_grad()
def cached_predict(model,tok,variant,df,ctx,device):
    """Cache input IDs only; preserve original 512-row dynamic padding exactly."""
    import shutil
    root=ROOT/'token_cache';root.mkdir(parents=True,exist_ok=True)
    cols=list(V.E.FEATURES)+(EDR_COLS if V.EDR else [])
    numeric=df.reindex(columns=cols).fillna(-1).astype(np.int64)
    inputs=pd.concat([numeric.reset_index(drop=True),ctx.reset_index(drop=True).astype(np.int64)],axis=1)
    h=hashlib.sha256(pd.util.hash_pandas_object(inputs,index=False).to_numpy(np.uint64).tobytes())
    for path in ('bert_v2_eval.py','edr_experiment.py','flow_context.py'):
        h.update(Path(path).read_bytes())
    h.update(json.dumps([variant,V.EDR,V.DROP,V.MAXLEN,tok.name_or_path,tok.get_vocab()],sort_keys=True).encode())
    path=root/(h.hexdigest()+'.npy')
    assert tok.padding_side=='right' and len(tok)<65536
    if not path.exists():
        need=len(df)*V.MAXLEN*2
        if shutil.disk_usage(root).free<need+20*1024**3:
            print('TOKEN_CACHE_SKIPPED_DISK_MARGIN',flush=True)
            return np.concatenate([V.predict_proba(model,tok,variant,df.iloc[i:i+1024],ctx.iloc[i:i+1024],device) for i in range(0,len(df),1024)])
        print('TOKEN_CACHE_BUILD',path.name,len(df),flush=True)
        tmp=Path(str(path)+'.tmp')
        ids=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint16,shape=(len(df),V.MAXLEN))
        for start in range(0,len(df),2048):
            part=df.iloc[start:start+2048]
            texts=V.to_text(part,variant,ctx.iloc[start:start+2048],V.DROP)
            encoded=tok(texts,padding='max_length',truncation=True,max_length=V.MAXLEN,return_tensors='np')
            assert np.all(encoded.get('token_type_ids',np.array([0]))==0)
            ids[start:start+len(part)]=encoded['input_ids'].astype(np.uint16)
        ids.flush();del ids
        os.replace(tmp,path)
    else:
        print('TOKEN_CACHE_HIT',path.name,len(df),flush=True)
    ids=np.load(path,mmap_mode='r',allow_pickle=False)
    assert ids.shape==(len(df),V.MAXLEN)
    out=[]
    for start in range(0,len(df),512):
        batch=ids[start:start+512]
        length=int((batch!=tok.pad_token_id).sum(axis=1).max())
        values=np.array(batch[:,:length],dtype=np.int64,copy=True)
        input_ids=torch.from_numpy(values).to(device)
        enc={'input_ids':input_ids,'attention_mask':(input_ids!=tok.pad_token_id).long(),'token_type_ids':torch.zeros_like(input_ids)}
        out.append(torch.softmax(model(**enc).logits,1).cpu().numpy())
    return np.concatenate(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--variant',choices=['v4','v4np'],default='v4np')
    parser.add_argument('--edr',action='store_true');parser.add_argument('--aug',action='store_true')
    parser.add_argument('--drop',default='');parser.add_argument('--perturb',type=float,default=0)
    parser.add_argument('--held-capture');parser.add_argument('--held-scenario')
    run(parser.parse_args())
