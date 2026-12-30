"""fuse.py <net> <capacitors per cell> <seed> <pictures>: the evidence of many pictures of one moving capacitor, added up. Held-back labels only."""
import sys,pickle,time; NET,N,SEED,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); sys.argv=['x',NET,'0',str(SEED)]
exec(open('agree.py').read().split("rows=[]; t0")[0]); rows=[]; t0=time.time(); torch=net._torch
for MODE in('ours','not ours','damaged'):
    for L in(290,490):
        for sh in(0,.006,.012,.018,.024,.030):
            for i in range(N):
                r=OURS[i%5]
                if MODE=='not ours':
                    while r in OURS: r=f'{g.integers(1,6)}.{g.integers(0,6)}{g.choice([0,5])}'
                im,_=pics.capacitor(g,r,False); way=g.uniform(0,np.pi); Q=[]
                for k in range(K):
                    seen,_=pics.seen(im,g,L,sh*L,False,way+g.normal(0,.05)); up,p=net.look(seen[:510]); Q.append(np.log(np.clip(p,1e-6,1)))
                rows.append((MODE,L,sh,r,np.stack(Q)))
pickle.dump(rows,open(f'fuse_{SEED}.pkl','wb')); print(len(rows),'capacitors',round(time.time()-t0),'s')
def decide(q,k,soft,least):
    """Mean of the evidence, weighted as if only `soft` of the pictures were independent."""
    s=q[:k].sum(0)*soft; s-=s.max(-1,keepdims=True); p=np.exp(s); p/=p.sum(-1,keepdims=True); b=p.argmax(-1); return f'{b[0]}.{b[1]}{b[2]}' if (b<10).all() and p.max(-1).min()>=least else None
for k in(1,5,10,K):
    for soft in((1.,2.) if k==1 else (.5,1.)):
        for least in(.99,.999):
            print(f'{k} pictures, weight {soft}, certainty {least}')
            for MODE in('ours','not ours','damaged'):
                out=[]
                for L in(290,490):
                    for sh in(0,.006,.012,.018,.024,.030):
                        R=[x for x in rows if x[0]==MODE and x[1]==L and x[2]==sh]; v=[decide(x[4],k,soft,least) for x in R]; right=np.mean([a==x[3] for a,x in zip(v,R)]); green=sum(a in OURS and a!=x[3] for a,x in zip(v,R)); out.append(f'{100*right:.0f}%'+(f'({green} WRONG)' if green else ''))
                print('  ',f'{MODE:9} 290px:',' '.join(out[:6]),'| 490px:',' '.join(out[6:]))
