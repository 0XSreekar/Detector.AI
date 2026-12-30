"""Shine or a plain white cap painted on ONE empty hole of the full box: must never be Green."""
import sys; sys.argv=['x','both.pt','960','0','0']; exec(open('compare2.py').read().split('C={k:')[0])
P=TRUTH['box_full_50.jpg']; c={m:collections.defaultdict(collections.Counter) for m in D}; yy,xx=np.mgrid[:full.shape[0],:full.shape[1]] if 'full' in globals() else (0,0)
full=cv2.imread(R+'box_full_50.jpg'); yy,xx=np.mgrid[:full.shape[0],:full.shape[1]]
for k in range(150):
    rng=np.random.default_rng(7000+k); i=int(rng.integers(50)); x,y,r=P[i]; e=remove(full,P,[i],rng,k%3); kind=('shine','small shine','plain cap')[k//3%3]
    if kind=='plain cap': cv2.circle(e,(round(x),round(y)),round(r*rng.uniform(.6,1)),(rng.uniform(190,235),)*3,-1,cv2.LINE_AA)
    else:
        s=rng.uniform(25,45) if kind=='shine' else rng.uniform(8,20); u,v=x+rng.uniform(-15,15),y+rng.uniform(-15,15)
        e=np.clip(e+(rng.uniform(150,255)*np.exp(-((xx-u)**2+(yy-v)**2)/(2*s*s)))[...,None],0,255).astype(np.uint8)
    im=view(e,None,rng.choice([90,270,rng.uniform(0,360)]),rng.uniform(.6,1),rng.uniform(.7,1.2),rng.uniform(0,2),rng.uniform(0,6),rng)
    for m,d in D.items(): c[m][kind][go(d,im)[0]]+=1
for m in D: print(m,{a:dict(b) for a,b in c[m].items()})
