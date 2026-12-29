"""Offline prediction using three independently trained model checkpoints."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .events import grid, decode
from . import models

WEIGHTS=Path(__file__).resolve().parent.parent/'checkpoints'
LABELS=('A','B','C')
def as_tensor(value,n,d):
    x=torch.as_tensor(value,dtype=torch.float32,device='cpu')
    if x.shape!=(n,d) or not torch.isfinite(x).all():
        raise ValueError(f'Invalid aligned sensor; expected [{n},{d}]')
    return x

def motion(models,pose,indices):
    p=models.features(None,pose,'motion')[indices]
    rel=p-p[:,:1]
    rate=torch.diff(p,dim=1,prepend=p[:,:1])*10
    acc=torch.diff(rate[:,:,:3],dim=1,prepend=rate[:,:1,:3])*10
    speed=rate[:,:,:3].norm(dim=2,keepdim=True)
    mean=nn.functional.avg_pool1d(speed.transpose(1,2),5,1,2,count_include_pad=False).transpose(1,2)
    return torch.cat([rel,rate,acc,speed,mean,p[:,:,:3]],dim=2)

def load_bundle(weights: Path):
    m = models
    result={}
    for label,make in [('A',lambda:m.Net(0,'vision')),('B',lambda:m.Detector('motion','GRU')),('C',lambda:m.Net(26,'gate'))]:
        ck=torch.load(Path(weights)/(label+'.pt'),map_location='cpu',weights_only=True)
        net=make()
        net.load_state_dict(ck['weights'],strict=True)
        result[label]=net.eval(),ck['mean'],ck['std']
    return m,result

@torch.inference_mode()
def predict_arrays(times,pose,rgb,weights=WEIGHTS):
    torch.set_num_threads(2)
    starts,centers=grid(times)
    n=len(times)
    pose=as_tensor(pose,n,6)
    rgb=as_tensor(rgb,n,512)

    m,nets=load_bundle(weights)
    lines={a:[] for a in LABELS}
    for j in range(0,len(starts),128):
        indices=torch.as_tensor(starts[j:j+128])[:,None]+torch.arange(20)
        state=motion(m,pose,indices)
        images=rgb[indices]
        inputs=dict(A=images,B=state,C=torch.cat([state,images],2))
        for label,(model,mean,std) in nets.items():
            logits=model(((inputs[label]-mean)/std).clamp(-8,8))
            if not torch.isfinite(logits).all():raise ValueError('Failed model numeric checks')
            lines[label].extend([[float(t),p] for t,p in zip(centers[j:j+128],logits.sigmoid().tolist(),strict=True)])
    return {k:dict(line=line,pred=decode(line),cutoff=.95,gap=4.) for k,line in lines.items()}

def predict(source: Path, weights: Path = WEIGHTS):
    return predict_arrays(*(np.load(Path(source)/(key+'.npy'),allow_pickle=False) for key in ('time','pose','rgb')), weights=weights)
