import pickle,sys,numpy as np
from collections import Counter
OURS=('2.00','2.25','2.50','3.15','4.00')
def ans(P,b,soft=1.):
    l=P.copy()*soft; l[:,10]-=b; s=np.exp(l-l.max(-1,keepdims=True)); s/=s.sum(-1,keepdims=True); a=s.argmax(-1); return (None if 10 in a else f'{a[0]}.{a[1]}{a[2]}'),float(s.max(-1).min())
def play(x,npic,cert,soft,ncon,ccon,agree=4,share=0.):
    """GREEN rating or None. Votes and looks run in step; the last votes belong to the last looks."""
    looks,votes=x[3],x[4] or []; P=np.zeros((3,11)); off=max(0,len(votes)-len(looks)); normal=Counter(); single=Counter()
    for k,q in enumerate(looks):
        P+=np.log(np.clip(q,1e-6,1)); a=q[:,:10].argmax(-1); single[f'{a[0]}.{a[1]}{a[2]}']+=1
        v=votes[off+k][0] if off+k<len(votes) else None
        if v: normal[v]+=1
        a0,c0=ans(P,.5*(k+1),soft)
        if normal:
            r,n=normal.most_common(1)[0]
            if n>=agree and n>=.8*sum(normal.values()) and not(a0 in OURS and a0!=r and c0>=.99): return (r if r in OURS else 'RED '+r),'a'
            a1,c1=ans(P,3.*(k+1),soft)
            if k+1>=ncon and a1 in normal and a1 in OURS and c1>=ccon: return a1,'c'
        elif k+1>=npic and a0 in OURS and c0>=cert and single[a0]>=share*(k+1): return a0,'b'
    return None,None
if __name__=='__main__':
    H=[x for f in sys.argv[1].split(',') for x in pickle.load(open(f,'rb'))]; O=[x for f in sys.argv[2].split(',') for x in pickle.load(open(f,'rb'))] if len(sys.argv)>2 else []
    print(len(H),'ours',len(O),'not ours')
    for npic in(10,12,15):
        for soft in(1.,.5,.3):
            for cert in(.9999,):
                for share in(0.,.5,.7):
                    R=[play(x,npic,cert,soft,6,.995,share=share) for x in H]; w=Counter((x[2],r,t) for x,(r,t) in zip(H,R) if r and r!=x[2]); q=[play(x,npic,cert,soft,6,.995,share=share) for x in O]; wo=Counter((x[2],r,t) for x,(r,t) in zip(O,q) if r in OURS)
                    print(f'b: {npic} pictures, weight {soft}, share {share} | right {sum(r==x[2] for x,(r,t) in zip(H,R))}/{len(H)} wrong {sum(w.values())} {list(w)[:3]} | not ours as ours {sum(wo.values())}/{len(O)} {list(wo)[:3]}')
