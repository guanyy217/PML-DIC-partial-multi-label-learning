import numpy as np,torch
from learner import center,signal,distance,solve,device,GATE,EXP
from bounded import geometry
from path_model import complete,feasible
from tune import utility,batches

class Kernel:
    def __init__(self):self.saved=None
    def operator(self,X,V,kind,fac,r):
        if self.saved is not None:
            x,v,k,l,t,y=self.saved
            if (kind,fac,r)==(k,l,t) and np.array_equal(X,x) and np.array_equal(V,v):
                return y
            self.saved=None
            del x,v,y
        D,E=distance(X,V,kind)
        if np.isinf(r):
            R=torch.full_like(D,1./(len(D)-1));R.fill_diagonal_(0.)
            B=torch.full_like(E,1./len(D))
        else:
            R,B=geometry(D,E,fac,r)
            den=R.diagonal().clone()
            assert float(den.min())>0.
            R.div_(-den[:,None]);R.fill_diagonal_(0.)
        self.saved=(X,V,kind,fac,r,(R,B))
        return R,B

def inputs(X,S,V,j,h,cache):
    O,p,w=signal(S);kind,fac=GATE[j];r=p[h]
    R,B=cache.operator(X,V,kind,fac,r)
    return R,B,device(S.astype(float)),device(O),device(w),r

def run(X,S,V,j,h,e,cache,fixed=False,check=False):
    R,B,s,O,w,r=inputs(X,S,V,j,h,cache)
    z=O*w[e,:,None]
    d,g,ret,_,_=complete(R,s,z)
    delta=feasible(z,d+g)
    y=z+delta
    labels={'full':y}
    if not fixed:
        for key,diff in [('direct',d),('indirect',g),('double',2*d),('with_return',d+ret)]:
            labels[key]=z+feasible(z,diff)
    scores={k:(B@v).cpu().numpy() for k,v in labels.items()}
    info=dict(kernel=GATE[j][0],factor=GATE[j][1],ridge=float(r) if np.isfinite(r) else 'inf',eta=EXP[e],
              movement=float(delta.norm()),row=float(delta.sum(1).abs().max()),
              support=float((delta*(1-s)).abs().max()),margin=float((y.amin(1)-z.amin(1)).abs().max()),
              spread=float(scores['full'].std(0).max()),different=int(((z+d).argmax(1)!=y.argmax(1)).sum().item()),
              contrast=float(np.ptp(scores['full'],axis=1).mean()),linear=float(g.norm()),n=len(X))
    target=y.cpu().numpy()
    if check:
        D,E=distance(X,V,GATE[j][0])
        other,res,orth=solve(D,E,GATE[j][1],r,target)
        info.update(resid=res,orth=orth,gap=float(abs(other-scores['full']).max()))
        assert max(info['gap'],res,orth)<1.e-7
    assert max(info['row'],info['support'],info['margin'])<1.e-7
    assert min(info['movement'],info['spread'],info['contrast'])>0
    for p in scores.values():assert np.isfinite(p).all() and p.std(0).max()>0
    return scores,info,target

def search(X,S,parts,j,h):
    a=np.zeros((4,len(EXP)))
    b=np.zeros_like(a)
    for i,tr,v in batches(parts):
        tr=np.sort(tr)
        R,B,s,O,w,_=inputs(X[tr],S[tr],X[v],j,h,Kernel())
        H=device(center(S[v])[0])
        z=O*w[:,:,None]
        b[i]=utility(B@z,H)
        rows=[]
        for x in z:
            d,g,_,_,_=complete(R,s,x)
            rows.append(x+feasible(x,d+g))
        a[i]=utility(B@torch.stack(rows),H)
        del R,B,s,O,w,z,rows
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a,b
