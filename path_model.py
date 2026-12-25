import torch
from calibration import zero_return
def internal(s,u):
    m=s.sum(1,keepdim=True)
    b=s*(u-(u*s).sum(1,keepdim=True)/m.clamp_min(1))
    return b*((m>1)&(m<s.shape[1]))
def feasible(z,b):
    a=z.amax(1,keepdim=True)-z.amin(1,keepdim=True)
    return b*(a/torch.maximum(a,-b.amin(1,keepdim=True)).masked_fill(a==0,1.))
def complete(R,s,z):
    h=R@z
    d=internal(s,h)
    g=R@d
    leak=zero_return(R,R,s,z)
    e=internal(s,g-leak)
    return d,e,internal(s,g),h,g-leak
