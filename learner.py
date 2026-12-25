"""Blind training. Only arrays enter this module. No access to data files or metadata."""
import numpy as np
import torch
GATE=(('G',1.),('G',.25),('G',4.),('G',.0625),('G',16.),('N',1.),('N',.25),('N',4.))
RIDGE=(None,1.,.25,4.,.0625,16.,.015625,64.)
EXP=(0.,.25,-.25,.5,-.5,.75,-.75,1.,-1.)
def center(S):
    assert S.ndim==2 and S.dtype==np.bool_
    q=S.shape[1]; m=S.sum(1)
    assert q>=4
    a=1./np.maximum(m,1)
    a[m==1]=.5
    a[m==0]=0.
    u=np.where(m==1,(q-1)/(4.*q),1.-1./np.maximum(m,1))
    O=(S-m[:,None]/q)*a[:,None]
    return O,u

def signal(S):
    O,u=center(S)
    v=O.var(0,ddof=1).sum()
    lam=u.mean()/(v-u.mean()) if v>u.mean() else np.inf
    weight=np.ones((len(EXP),len(u)))
    pos=u>0
    if np.any(pos):
        path=-np.array(EXP)[:,None]*np.log(u[pos])
        weight[:,pos]=np.exp(path-path.max(1,keepdims=True))
    return O,np.array([lam,*RIDGE[1:]]),weight

def device(a):
    return torch.as_tensor(a,dtype=torch.float64,device='cpu')

def distance(X,V,kind):
    lo=X.min(0);span=X.max(0)-lo
    scale=np.divide(2.,span,out=np.ones_like(span,dtype=np.float64),where=span>0)
    def transform(y):
        h=(y-lo)*scale-1
        if kind=='N':
            h+=1.
            h/=np.maximum(1.e-14,np.linalg.norm(h,axis=1,keepdims=True))
        return h
    x=transform(X);z=transform(V)
    tr=max(x.var(0).sum(),1.e-12)
    a=device(x);v=device(z);aa=(a*a).sum(1)
    def sq(b):
        r=(b@a.T).mul_(-2.).add_(aa).add_((b*b).sum(1)[:,None])
        return r.clamp_(min=0.).mul_(-.5/tr)
    D=sq(a);D.fill_diagonal_(0.)
    return D,sq(v)

def solve(D,E,fac,lam,Z):
    if np.isinf(lam):
        return np.tile(Z.mean(0),(len(E),1)),0.,0.
    A=(D/fac).exp_()
    A.fill_diagonal_(1.+lam)
    L=torch.linalg.cholesky(A)
    C=torch.cholesky_solve(device(np.column_stack([Z,np.ones(len(Z))])),L)
    beta=C[:,:-1].sum(0)/C[:,-1].sum()
    W=C[:,:-1]-C[:,[-1]]*beta
    resid=(A@W+beta-device(Z)).abs().max().item()/max(1.,np.abs(Z).max())
    orth=W.sum(0).abs().max().item()/max(1.,W.abs().sum(0).max().item())
    return ((E/fac).exp_()@W+beta).cpu().numpy(),resid,orth

def rank_value(values,O):
    order=np.argsort(-values,axis=-1,kind='stable')
    return (np.take_along_axis(O,order,axis=-1)@(1./np.arange(1,values.shape[-1]+1))).sum()

def validate_sample(X,S,V,R):
    O,u=center(S)
    H,_=center(R)
    D,E=distance(X,V,'G')
    pred,res,orth=solve(D,E,1.,1.,O)
    m=np.tile(O.mean(0),(len(V),1))
    return [float(rank_value(pred,H)/len(V)),float(rank_value(m,H)/len(V)),res,orth]

def fit(X,S,V,choice,geometry=None):
    j,h,i=choice
    kind,fac=GATE[j]
    O,r,w=signal(S)
    if geometry is None:geometry=distance(X,V,kind)
    Z=O*w[i,:,None]
    y,res,orth=solve(*geometry,fac,r[h],Z)
    return y,dict(resid=res,orth=orth,spread=float(y.std(axis=0).max()),
                  contrast=float(np.ptp(y,axis=1).mean()),kernel=kind,factor=fac,
                  ridge=float(r[h]) if np.isfinite(r[h]) else 'inf',eta=EXP[i],
                  penalty_index=h,config=[int(a) for a in choice])
