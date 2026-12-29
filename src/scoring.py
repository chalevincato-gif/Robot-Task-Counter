"""One-to-one event matching and recording-level count metrics."""
TOLERANCE = 0.5
def matching(actual,predicted):
    """Ordered DP. Absolute distances have a noncrossing optimum. Ties keep earlier choices."""
    a,p=sorted(actual),sorted(predicted)
    m=len(p)
    rows=[bytearray(m+1)]
    prev=[(0,0.)]*(m+1)
    for h in a:
        row=bytearray(m+1)
        cur=[(0,0.)]*(m+1)
        for j,t in enumerate(p,1):
            cur[j],row[j]=max([(prev[j],1),(cur[j-1],2)],key=lambda z:z[0])
            if abs(h-t)<=TOLERANCE+1e-12:
                cand=(prev[j-1][0]+1,prev[j-1][1]-abs(h-t))
                if cand>cur[j]:
                    cur[j],row[j]=cand,3
        rows.append(row)
        prev=cur
    i,j=len(a),m
    paired=[]
    while i and j:
        op=rows[i][j]
        if op==3:
            paired.append((a[i-1],p[j-1]))
            i-=1
            j-=1
        elif op==1:i-=1
        else:j-=1
    return paired[::-1]


def metrics(ds):
    tp=sum(len(x['pairs']) for x in ds)
    fp=sum(len(x['extras']) for x in ds)
    fn=sum(len(x['misses']) for x in ds)
    errors=[abs(len(x['truth'])-len(x['pred'])) for x in ds]
    return dict(recordings=len(ds),TP=tp,FP=fp,FN=fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                F1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                count_MAE=sum(errors)/len(ds),exact_count=errors.count(0)/len(ds))
