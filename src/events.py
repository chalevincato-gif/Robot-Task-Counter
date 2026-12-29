"""Temporal windows and event decoding; no neural-network dependency."""
import numpy as np

def grid(times):
    t=np.asarray(times,dtype=np.float64)
    if t.ndim!=1 or len(t)<20 or np.any(t<0) or not np.isfinite(t).all() or (np.diff(t)<.09999).any():
        raise ValueError('Require strictly ordered 10 Hz times from recording origin')
    starts=np.arange(0,len(t)-19,5)
    starts=starts[np.all(np.abs(t[starts[:,None]+np.arange(20)]-t[starts,None]-np.arange(20)*.1)<=1e-5,axis=1)]
    if not len(starts):raise ValueError('No contiguous eligible two-second window')
    return starts,np.round((t[starts]+t[starts+19])/2,5)

def decode(line,refine=False,cutoff=.95,gap=4.):
    blocks=[]
    for i,(s,v) in enumerate(line):
        if v<cutoff:continue
        if not blocks or blocks[-1][-1]!=i-1 or s-line[i-1][0]>.50001:blocks.append([])
        blocks[-1].append(i)
    peaks=[max(b,key=lambda j:line[j][1]) for b in blocks]
    kept=[]
    for j in sorted(peaks,key=lambda j:-line[j][1]):
        if all(abs(line[j][0]-line[i][0])>=gap-.000001 for i in kept):kept.append(j)
    calls=[]
    for i in sorted(kept):
        t=line[i][0]
        close=[(u,p) for u,p in line[max(0,i-1):i+2] if abs(u-t)<=.501]
        if refine:t=sum(u*p for u,p in close)/sum(p for u,p in close)
        calls.append(round(t,6))
    return calls
