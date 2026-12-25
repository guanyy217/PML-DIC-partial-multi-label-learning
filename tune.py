"""Kernel and exponent search for a training fold. The interface excludes identifiers and held-out data."""
import numpy as np
import torch
from learner import GATE,RIDGE,EXP,device,signal,center,distance

def utility(scores,H):
    ind=torch.argsort(scores,dim=-1,descending=True,stable=True)
    f=torch.arange(1,H.shape[1]+1,dtype=torch.float64,device=H.device)
    return ((H.expand_as(scores).gather(-1,ind))@f.reciprocal()).sum(1).cpu().numpy()

def operators(D,E,fac):
    A=(D/fac).exp_();A.fill_diagonal_(1.)
    B=(E/fac).exp_()
    return A,B

def eigen(D,E,fac):
    A,B=operators(D,E,fac)
    mu=A.mean(0)
    A-=mu;A-=mu[:,None];A+=mu.mean()
    B-=B.mean(1,keepdim=True);B-=mu;B+=mu.mean()
    e,U=torch.linalg.eigh(A)
    return e.clamp_min_(0.),U,B@U

def projected(op,O,r):
    e,U,H=op
    mu=O.mean(0)
    F=U.T@(O-mu)
    return (H@(F[None,:,:]/(e[None,:,None]+r[:,None,None])))+mu

def linear_map(D,E,fac,r):
    if np.isinf(r):
        return torch.full_like(E,1./len(D))
    A,B=operators(D,E,fac); A.fill_diagonal_(1.+r)
    L=torch.linalg.cholesky(A)
    h=torch.cholesky_solve(B.T,L).T
    nu=torch.cholesky_solve(torch.ones_like(D[:,:1]),L).ravel()
    return h+(1-h.sum(1,keepdims=True))*(nu/nu.sum())

def batches(parts):
    assert len(parts)==4 and len(np.unique(np.concatenate(parts)))==sum(map(len,parts))
    for i,v in enumerate(parts):
        yield i,np.concatenate([a for k,a in enumerate(parts) if k!=i]).astype('int64'),v
def search(X,subjects,parts):
    # Only the feature eigensystem is shared across fits. All validation scores are separate.
    a=np.zeros((len(subjects),4,len(GATE),len(RIDGE)))
    b=np.zeros((len(subjects),4,len(EXP)))
    for i,t,v in batches(parts):
        t=np.sort(t)
        fit=[]
        for S in subjects:
            O,r,_=signal(S[t])
            fit.append((device(O),device(r),device(center(S[v])[0])))
        prev=None
        for j,(kind,fac) in enumerate(GATE):
            if prev!=kind:
                D,E=distance(X[t],X[v],kind);prev=kind
            op=eigen(D,E,fac)
            for k,(Y,R,V) in enumerate(fit):
                y=projected(op,Y,R)
                a[k,i,j]=utility(y,V)
                del y
            del op
    assert np.isfinite(a).all()
    choices=[divmod(int(z.sum(0).argmax()),len(RIDGE)) for z in a]
    for i,t,v in batches(parts):
        t=np.sort(t)
        for k,(j,h) in enumerate(choices):
            S=subjects[k]
            O,r,w=signal(S[t]);V=device(center(S[v])[0])
            kind,fac=GATE[j]
            D,E=distance(X[t],X[v],kind)
            op=linear_map(D,E,fac,r[h])
            y=op@(device(w)[:,:,None]*device(O))
            b[k,i]=utility(y,V)
            del y,op
    assert np.isfinite(b).all()
    winners=[(j,h,int(b[k].sum(0).argmax())) for k,(j,h) in enumerate(choices)]
    return [(a[k],b[k],winners[k]) for k in range(len(winners))]
