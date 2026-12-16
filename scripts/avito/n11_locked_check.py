"""Secondary conservative policy, defined after risk sampling, before the main test."""
from pathlib import Path
import os
from run_text2filter_n11 import RUN,read_rows,write_json,fingerprint
from run_text2filter_n10 import read_json,read,values,weights,quality,filter_key,paired

def register():
    if (RUN/'metrics.json').exists() or (RUN/'secondary.json').exists():
        raise ValueError('Too late')
    write_json(RUN/'secondary.json',dict(primary_hash=fingerprint(RUN/'seal.json'),evaluation_hash=fingerprint(Path(__file__)),
        policy='retain empty base outputs, else use N11 unchanged',precision_lower=-.01,recall_lower=0,
        exact_lower=-.01,alpha=.025,latency_threads=1))

def check():
    import numpy as np
    registration=read_json(RUN/'secondary.json')
    if registration['primary_hash']!=fingerprint(RUN/'seal.json') or registration['evaluation_hash']!=fingerprint(Path(__file__)):
        raise ValueError('Policy changed')
    design=read_json(RUN/'design.json')
    rows=[r for r in read_rows(RUN/'test_labels.jsonl') if r['intent']!='parts']
    for r in rows:
        k=r['study']['stratum']
        s=design['test'][k]
        r['study']['probability']=s['test']/(s['families']-design['dev'][k]['test'])
    out={r['query']:r for r in read(RUN/'predictions.jsonl')}
    y=list(map(values,rows))
    a=[set(map(filter_key,out[r['query']]['current'])) for r in rows]
    b=[values(out[r['query']]) if old else set() for r,old in zip(rows,a)]
    assert not any(not old and new for old,new in zip(a,b))
    w=weights(rows)
    strata=[r['study']['stratum'] for r in rows]
    diff=paired(y,a,b,w,strata)
    from avito_text2filter.n10.metrics import counts,ratios,NAMES
    rng=np.random.default_rng(261216)
    pair=np.column_stack([counts(y,a),counts(y,b)])*np.asarray(w)[:,None]
    totals=np.zeros((10000,20))
    for k in sorted(set(strata)):
        indices=[i for i,j in enumerate(strata) if j==k]
        n=len(indices)
        totals+=rng.multinomial(n,[1/n]*n,size=10000)@pair[indices]
    delta=ratios(totals[:,10:])-ratios(totals[:,:10])
    ci={k:np.quantile(delta[:,i],[.0125,.9875]).tolist() for i,k in enumerate(NAMES)}
    latency=read_json(RUN/'single_thread.json')['locked']
    passed=(ci['recall'][0]>0 and min(ci['precision'][0],ci['exact'][0])>=-.01 and latency['p95']<=40 and
            all(diff[k]['reliable'] for k in ['precision','recall','exact']))
    report=dict(baseline=quality(y,a,w),candidate=quality(y,b,w),paired=diff,adjusted_intervals=ci,
                structural_no_new_false=True,latency=latency,passes=passed,
                traffic=quality(y,b,weights(rows,True)),texts=sum(bool(r['filters'] and r['current']) for r in out.values()))
    write_json(RUN/'secondary_metrics.json',report)
    print(report['candidate'],ci,passed)

if __name__=='__main__':
    import sys
    os.umask(0o077)
    {'register':register,'check':check}[sys.argv[1]]()
