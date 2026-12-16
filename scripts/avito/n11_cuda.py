"""Fit reproducible candidate classifiers on a single H100, with grouped OOF scores."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

def fit(x,y,train,hidden,steps,seed):
    torch.manual_seed(seed)
    n=x.shape[1]
    layers=[nn.Linear(n,hidden),nn.SiLU(),nn.Dropout(.15),nn.Linear(hidden,1)] if hidden else [nn.Linear(n,1)]
    net=nn.Sequential(*layers).to('cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=.025 if hidden else .075,weight_decay=.03)
    a=x[train]
    b=y[train]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(net(a).flatten(),b)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        scores=net(x).flatten().sigmoid()
    return scores,{str(k):v.detach().cpu().numpy() for k,v in net.state_dict().items()}


def run(folder):
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name()
    torch.use_deterministic_algorithms(True)
    begin=time.monotonic()
    path=folder/'features.npz'
    data=np.load(path,allow_pickle=False)
    x,y,f,s=[torch.as_tensor(data[k],device='cuda') for k in ('x','y','family','split')]
    assert (y[s!=0]==-1).all() and (y[s==0]>=0).all() and x.isfinite().all()
    results={}
    for name,h,steps in [('linear',0,65),('mlp',24,45),('deep',64,95)]:
        predictions=[]
        for seed in [11,23,37]:
            acc=torch.empty(len(y),device='cuda')
            for fold in range(6):
                mask=(s==0)&(f%5==fold) if fold<5 else s!=0
                train=(s==0)&~mask
                scores,state=fit(x,y.float(),train,h,steps,seed)
                acc[mask]=scores[mask]
                if fold==5:
                    np.savez(folder/f'{name}_{seed}.npz',**state)
            predictions.append(acc)
        results[name]=torch.stack(predictions).mean(dim=0).cpu().numpy()
    torch.cuda.synchronize()
    np.savez(folder/'scores.npz',**results)
    info=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
              memory_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-begin,
              input_sha=sha256(path.read_bytes()).hexdigest(),code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
              shape=list(x.shape),training=int((s==0).sum()))
    print(info,flush=True)
    (folder/'cuda.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    run(cli.parse_args().folder)
