import numpy as np
from scipy.stats import rankdata

def evaluate(score,y):
    assert score.shape==y.shape and np.isfinite(score).all()
    n,q=y.shape
    rank=np.argsort(-score,axis=1,kind='stable')
    hits=np.take_along_axis(y,rank,axis=1)
    vals=np.take_along_axis(score,rank,axis=1)
    ties=vals[:,1:]==vals[:,:-1]
    cum=hits.cumsum(1)
    r=np.arange(1,q+1)
    if np.any(ties):
        end=np.minimum.accumulate(np.where(np.column_stack([ties,np.zeros(n,bool)]),q,r)[:,::-1],axis=1)[:,::-1]
        pos=np.take_along_axis(cum,end-1,axis=1)
    else:
        end=r;pos=cum
    k=cum[:,-1]
    good=(k>0)&(k<q)
    ap=(hits*pos/end).sum(1)/np.maximum(k,1)
    rl=(hits*(end-pos)).sum(1)/np.maximum(k*(q-k),1)
    oe=(pos[:,0]==0)
    cov=((hits*r).max(axis=1)-1)/q
    m=y.sum(0)
    valid=(m>0)&(m<n)
    rr=rankdata(score,axis=0,method='average')
    auc=((y*rr).sum(0)-m*(m+1)/2)/np.maximum(m*(n-m),1)
    return [ap[good].mean(),rl[good].mean(),oe[good].mean(),cov.mean(),auc[valid].mean()]
