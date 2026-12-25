"""NAT-aware causal socket ownership and behavioural flow context.

Endpoint identities are join keys only, never model features. A unique-PID three-tuple fallback may recover source ports within five seconds;
raw sockets/ICMP without evidence and uncertain ownership remain missing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from edr_context import EDR_COLS, ANC_S, TREE_S, SPAWN_S, _last_exec, _recent_conn, _spawn_counts


def port_map_for(path):
    root = Path(path).parent
    campaign = root / 'campaign.json'
    benign = root / 'benign_run.json'
    if campaign.exists():
        return json.loads(campaign.read_text()).get('ports', {})
    if benign.exists():
        info = json.loads(benign.read_text())
        if 'ports' in info:
            return info['ports']
        return json.loads((Path(info['campaign']) / 'campaign.json').read_text())['ports']
    return {}


def tuple_key(df, reverse=False):
    a,b = ('IPV4_DST_ADDR','IPV4_SRC_ADDR') if reverse else ('IPV4_SRC_ADDR','IPV4_DST_ADDR')
    ap,bp = ('L4_DST_PORT','L4_SRC_PORT') if reverse else ('L4_SRC_PORT','L4_DST_PORT')
    return df[a].astype(str)+':'+df[ap].astype(np.int64).astype(str)+'>'+df[b].astype(str)+':'+df[bp].astype(np.int64).astype(str)


def match_owners(flows, conn, ex, exits, ports):
    """Past-only exact tuples, original and saved NAT alias; reject competing PIDs.

    TCP flow segments without SYN may reuse a prior connect while its process
    remains alive. New SYNs and UDP require a connect in the previous 5 seconds.
    """
    c = conn.reset_index(drop=True).copy()
    c['owner'] = np.arange(len(c))
    aliases = [c]
    if ports:
        mapped = c.copy()
        # Compute every mapping against original ports: mapping must not cascade.
        for key, rnd in ports.items():
            ip, real = key.split('/')[0].rsplit(':',1)
            m = c.dip.eq(ip) & c.dport.eq(int(real))
            mapped.loc[m,'dport'] = int(rnd)
        aliases.append(mapped)
    right = pd.concat(aliases,ignore_index=True)
    right['key'] = right.sip+':'+right.sport.astype(str)+'>'+right.dip+':'+right.dport.astype(str)
    right['ambiguous'] = right.groupby(['t','key']).pid.transform('nunique').gt(1)
    right = right.rename(columns={'t':'tc'}).sort_values('tc',kind='stable')
    result = pd.DataFrame({'owner':-1,'tc':np.nan,'pid':-1,'ambiguous':False}, index=flows.index)
    for rev in (False,True):
        left = pd.DataFrame({'t':flows.FLOW_START.astype(float),'key':tuple_key(flows,rev)}).reset_index(names='row')
        m = pd.merge_asof(left.sort_values('t'),right[['tc','key','owner','pid','ambiguous']],left_on='t',right_on='tc',by='key',direction='backward').set_index('row').reindex(flows.index)
        newer = m.tc.notna() & (result.tc.isna() | m.tc.gt(result.tc))
        result.loc[newer] = m.loc[newer,result.columns]
    age = flows.FLOW_START-result.tc
    strict = age.between(0,5)
    continuation = flows.PROTOCOL.eq(6) & (flows.CLIENT_TCP_FLAGS.astype(np.int64) & 2).eq(0)
    # An observed process exit or a new exec invalidates historical ownership.
    alive = pd.Series(True,index=flows.index)
    known = result.pid.ge(0)
    if known.any():
        obs = pd.DataFrame({'t':flows.loc[known,'FLOW_START'].astype(float),'pid':result.loc[known,'pid'].astype(np.int64)})
        te,_ = _last_exec(obs,'pid',ex)
        alive.loc[known] &= np.isnan(te) | (te <= result.loc[known,'tc'].to_numpy())
        if len(exits):
            q = obs.reset_index(names='row')
            z = pd.merge_asof(q.sort_values('t'),exits.rename(columns={'t':'tx'}).sort_values('tx'),left_on='t',right_on='tx',by='pid',direction='backward').set_index('row').reindex(obs.index)
            alive.loc[known] &= z.tx.isna() | z.tx.lt(result.loc[known,'tc'])
    hit = known & ~result.ambiguous.fillna(True).astype(bool) & (strict | (continuation & alive))
    result.loc[~hit,'owner'] = -1
    result['method'] = np.where(hit,np.where(strict,'exact_recent','exact_live_tcp'),'unmatched')
    return result


def distinct_at_queries(event_keys, event_vals, event_t, query_keys, query_t, window):
    """Trailing distinct count at query times, excluding every future event."""
    from collections import defaultdict, deque
    counts, queues = defaultdict(dict), defaultdict(deque)
    out = np.zeros(len(query_t),dtype=np.int64)
    ei = np.argsort(event_t,kind='stable')
    pos = 0
    for qi in np.argsort(query_t,kind='stable'):
        t = query_t[qi]
        while pos < len(ei) and event_t[ei[pos]] <= t:
            j=ei[pos]; k=event_keys[j]; v=event_vals[j]
            queues[k].append((event_t[j],v)); counts[k][v]=counts[k].get(v,0)+1
            pos+=1
        k=query_keys[qi]; q=queues[k]; d=counts[k]
        while q and q[0][0] < t-window:
            _,v=q.popleft(); d[v]-=1
            if not d[v]: del d[v]
        out[qi]=len(d)
    return out


def features_for_flows(flows, conn, ex, exits, ports):
    res = pd.DataFrame(-1,index=flows.index,columns=EDR_COLS,dtype=np.int64)
    res.edr_seen=0
    owners = match_owners(flows,conn,ex,exits,ports) if len(conn) else pd.DataFrame({'owner':-1,'method':'unmatched'},index=flows.index)
    if len(conn): owners = fallback_unique_pid(flows, conn, owners, ports)
    hit=owners.owner.ge(0)
    if not hit.any(): return res,owners
    c=conn.reset_index(drop=True)
    obs=pd.DataFrame({'t':flows.loc[hit,'FLOW_START'].to_numpy(float),'pid':owners.loc[hit,'pid'].to_numpy(np.int64)})
    t=obs.t.to_numpy(); pid=obs.pid.to_numpy()
    te,ppid=_last_exec(obs,'pid',ex)
    _,gp=_last_exec(obs.assign(ppid=ppid),'ppid',ex)
    _,cp=_last_exec(c,'pid',ex)
    # Missing parents never form one artificial shared tree.
    cp=np.where(cp>=0,cp,-1-np.arange(len(c)))
    tree=distinct_at_queries(cp,pd.factorize(c.dip)[0],c.t.to_numpy(float),ppid,t,TREE_S)
    vals=pd.DataFrame(index=flows.index[hit])
    vals['edr_seen']=1
    vals['edr_anc_out']=(_recent_conn(t,ppid,c,ANC_S)|_recent_conn(t,gp,c,ANC_S)).astype(np.int64)
    vals['edr_tree_hosts']=np.where(ppid>=0,tree,-1)
    vals['edr_par_spawn']=np.where(ppid>=0,_spawn_counts(ex.ppid.to_numpy(np.int64),ex.t.to_numpy(float),ppid,t,SPAWN_S),-1)
    vals['edr_self_conns']=_spawn_counts(c.pid.to_numpy(np.int64),c.t.to_numpy(float),pid,t,TREE_S)
    vals['edr_age']=np.where(np.isnan(te),-1,np.floor(t-np.nan_to_num(te))).astype(np.int64)
    res.loc[hit]=vals[EDR_COLS].to_numpy()
    return res,owners


def coverage_report(df, owners):
    rows=[]
    for scenario,g in df.groupby('Scenario',sort=True):
        seen=g.edr_seen.eq(1); tcp=g.PROTOCOL.eq(6)
        row={'Scenario':scenario,'class':'benign' if scenario=='benign' else 'attack','n':len(g),'matched':int(seen.sum()),'match_rate':float(seen.mean()),'tcp_n':int(tcp.sum()),'tcp_matched':int((seen&tcp).sum()),'ambiguous':int(owners.loc[g.index].get('ambiguous',pd.Series(False,index=g.index)).fillna(False).sum())}
        for col in ('edr_anc_out','edr_tree_hosts'):
            s=g.loc[seen,col]
            for stat,value in s.describe(percentiles=[.5,.9,.99]).items(): row[col+'_'+stat]=float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def fallback_unique_pid(flows, conn, owners, ports, window=5.0):
    """Recover an unlogged source port only with one observed PID in the window.

    Every candidate shares source IP, destination IP and destination port and
    precedes the flow by <=window. Concurrent PIDs, conflicting orientations,
    ICMP and absent evidence remain unmatched. No identity becomes a feature.
    """
    result=owners.copy()
    todo=result.index[result.owner.lt(0) & flows.PROTOCOL.isin([6,17])]
    if not len(todo): return result
    c=conn.reset_index(drop=True).copy();c['owner']=np.arange(len(c))
    mapped=c.copy()
    for key,rnd in ports.items():
        ip,real=key.split('/')[0].rsplit(':',1)
        mapped.loc[c.dip.eq(ip)&c.dport.eq(int(real)),'dport']=int(rnd)
    right=pd.concat([c,mapped],ignore_index=True)
    right['key']=right.sip+'>'+right.dip+':'+right.dport.astype(str)
    right=right.rename(columns={'t':'tc'}).sort_values('tc',kind='stable')
    candidates=[];counts=[]
    for reverse in (False,True):
        src,dst,port=('IPV4_DST_ADDR','IPV4_SRC_ADDR','L4_SRC_PORT') if reverse else ('IPV4_SRC_ADDR','IPV4_DST_ADDR','L4_DST_PORT')
        q=flows.loc[todo]
        key=q[src].astype(str)+'>'+q[dst].astype(str)+':'+q[port].astype(np.int64).astype(str)
        codes=pd.factorize(pd.concat([right.key,key],ignore_index=True))[0]
        count=distinct_at_queries(codes[:len(right)],right.pid.to_numpy(np.int64),right.tc.to_numpy(float),codes[len(right):],q.FLOW_START.to_numpy(float),window)
        left=pd.DataFrame({'t':q.FLOW_START.astype(float),'key':key}).reset_index(names='row')
        m=pd.merge_asof(left.sort_values('t'),right[['tc','key','owner','pid']],left_on='t',right_on='tc',by='key',direction='backward',tolerance=window).set_index('row').reindex(todo)
        candidates.append(m);counts.append(pd.Series(count,index=todo))
    a,b=candidates;ca,cb=counts
    conflict=ca.gt(1)|cb.gt(1)|(ca.eq(1)&cb.eq(1)&a.pid.ne(b.pid))
    result.loc[todo[conflict],'ambiguous']=True
    pick_b=cb.eq(1)&(ca.eq(0)|b.tc.gt(a.tc))
    chosen=a.copy();chosen.loc[pick_b]=b.loc[pick_b]
    accept=(ca.eq(1)|cb.eq(1))&~conflict
    ids=todo[accept]
    result.loc[ids,['owner','tc','pid']]=chosen.loc[ids,['owner','tc','pid']].to_numpy()
    result.loc[ids,'method']='unique_pid_3tuple_5s'
    return result
