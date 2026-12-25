"""Compute the same Cholesky inverse by solving column panels, in float64."""
import torch
def geometry(D,E,fac,lam):

    K=(D/fac).exp_()
    K.fill_diagonal_(1.+lam)
    L=torch.linalg.cholesky(K)
    del K
    n=len(L)
    C=torch.empty_like(L)
    for start in range(0,n,1024):
        end=min(start+1024,n)
        rhs=torch.zeros((n,end-start),device=D.device,dtype=D.dtype)
        rhs[start:end].fill_diagonal_(1.)
        C[:,start:end]=torch.cholesky_solve(rhs,L)
        del rhs
    del L
    u=C.sum(1,keepdim=True);v=u/u.sum()
    C.addmm_(v,u.T,alpha=-1.)
    B=(E/fac).exp_()@C
    B+=v.T
    return C,B
