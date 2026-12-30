import sys,pickle,numpy as np; from collections import Counter
import rules; from rules import OURS
def play(x,pale,least,soft=.3,npic=10,cert=.9999,ncon=6,ccon=.995):
    looks,votes=x[3],x[4] or []; P=np.zeros((3,11)); off=max(0,len(votes)-len(looks)); normal=Counter(); single=Counter()
    for k,q in enumerate(looks):
        P+=np.log(np.clip(q,1e-6,1)); a=q.argmax(-1); single[''.join(map(str,a))]+=1
        v=votes[off+k][0] if off+k<len(votes) else None
        if v: normal[v]+=1
        a0,c0=rules.ans(P,pale*(k+1),soft)
        if normal:
            r,n=normal.most_common(1)[0]
            if n>=4 and n>=.8*sum(normal.values()) and not(a0 in OURS and a0!=r and c0>=.99): return r if r in OURS else 'RED '+r
            a1,c1=rules.ans(P,3.*(k+1),soft)
            if k+1>=ncon and a1 in normal and a1 in OURS and c1>=ccon: return a1
        elif k+1>=npic and a0 in OURS and c0>=cert and single[a0.replace('.','')]>=least*(k+1): return a0
    return None
if __name__=='__main__':
    H=[x for f in sys.argv[1].split(',') for x in pickle.load(open(f,'rb'))]; O=[x for f in sys.argv[2].split(',') for x in pickle.load(open(f,'rb'))]
    for pale in(.5,.25,0.):
        for least in(0.,.3,.5):
            R=[play(x,pale,least) for x in H]; Q=[play(x,pale,least) for x in O]; print(f'pale {pale} clean pictures at least {least}: right {sum(r==x[2] for x,r in zip(H,R))}/{len(H)} wrong {sum(bool(r) and r!=x[2] for x,r in zip(H,R))} | not ours as ours {sum(r in OURS for r in Q)}/{len(O)}')
