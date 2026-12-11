import numpy as np, sys
M=4; LOGM=np.log(M)
def H(q): 
    with np.errstate(divide='ignore',invalid='ignore'):
        t=np.where(q>0,q*np.log(q),0.0)
    return -t.sum(1)
def k_topp(q,tau):
    s=-np.sort(-q,1); S=np.cumsum(s,1)
    return 1+(S<tau[:,None]-1e-12).sum(1).clip(max=M-1)
def k_A(q): return np.clip(np.floor(np.exp(H(q))+.5),1,M).astype(int)
win={'coco':(.6,.95),'nus':(.4,.8)}
rng=np.random.default_rng(0)
for a in (.3,1.0):
    q=rng.dirichlet([a]*M,size=400000); h=H(q)
    i=rng.integers(0,len(q),200000); j=rng.integers(0,len(q),200000)
    def viol(k):
        m=h[i]!=h[j]; lo=np.where(h[i]<h[j],i,j); hi=np.where(h[i]<h[j],j,i)
        return ((k[lo]>k[hi])&m).sum(), m.sum()
    out={'A':k_A(q)}
    for d,(t0,t1) in win.items():
        out[f'cur_{d}']=k_topp(q,t0+(1-q.max(1))*(t1-t0))
        out[f'BH_{d}']=k_topp(q,t0+(h/LOGM)*(t1-t0))
    for n,k in out.items():
        v,N=viol(k); print(f'alpha {a} {n:8s} mean k {k.mean():.2f}  reversed {v}/{N} = {v/N:.4f}')
