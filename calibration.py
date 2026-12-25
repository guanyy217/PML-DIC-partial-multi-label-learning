"""Calibration on scores excluding single and double returns."""
import torch,numpy as np
def zero_return(A,R,s,z):
    m=s.sum(1)
    w=s*((m>1)&(m<s.shape[1]))[:,None]
    L=A*R.T
    return (L@w)*z-((L*(z@w.T))/m.clamp_min(1)[None,:])@w
