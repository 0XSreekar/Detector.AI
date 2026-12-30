"""Labelled training copies of the real box photos. python realset.py <out> <full|five|both> <count> <seed>"""
import sys,cv2,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).parent.parent/'real'))
from truth import TRUTH,R
SIZES=[(1280,720)]*5+[(720,1280)]*2+[(1280,960)]
FULL,FIVE=TRUTH['box_full_50.jpg'],TRUTH['box_open_5.jpg']
NEG=['belt_2.00.jpg','belt_2.25.jpg','belt_2.50.jpg','belt_3.15.jpg','belt_4.00.jpg','box_qr_end.jpg','box_long_side_a.jpg','box_long_side_b.jpg','sticker_2.50_qty50.jpg']
_c={}
def img(n):
    if n not in _c: _c[n]=cv2.imread(R+n)
    return _c[n]
def disc(shape,x,y,r):
    m=np.zeros(shape[:2],np.uint8); cv2.circle(m,(round(x),round(y)),max(1,round(r)),255,-1); return m
def floor(rng,h,w,own):
    """A real piece of cardboard floor (or a dark gap), darkened as at the bottom of a full box."""
    if rng.random()<.3 or own is None: p=np.full((h,w,3),rng.uniform([15,20,28],[70,95,125]),np.float32)
    else:
        y0,y1,x0,x1=own['floor']; s=own['im'][y0:y1,x0:x1]; k=rng.uniform(.5,1)
        a,b=int(s.shape[0]*k*.5),int(s.shape[1]*k*.5); y,x=rng.integers(0,s.shape[0]-a),rng.integers(0,s.shape[1]-b)
        p=cv2.resize(s[y:y+a,x:x+b],(w,h)).astype(np.float32)*rng.uniform(.2,.95)
    g=np.linspace(rng.uniform(.6,1),rng.uniform(.6,1),h)[:,None,None] if rng.random()<.5 else np.linspace(rng.uniform(.6,1),1,w)[None,:,None]
    p=p*g
    if rng.random()<.25: # shine on the floor
        q=np.zeros((h,w),np.float32); cv2.ellipse(q,(int(rng.uniform(.2,.8)*w),int(rng.uniform(.2,.8)*h)),(int(rng.uniform(.1,.4)*w),int(rng.uniform(.05,.35)*h)),rng.uniform(0,180),0,360,float(rng.uniform(40,190)),-1)
        p+=cv2.GaussianBlur(q,(0,0),max(1,w*.06))[...,None]
    return p+rng.normal(0,rng.uniform(1,6),p.shape)
def full_copy(rng,own):
    im=img('box_full_50.jpg').copy(); n=int(rng.choice([0,1,2,3,5,8,15,30,45],p=[.22,.2,.14,.1,.1,.08,.07,.05,.04]))
    gone=set(rng.choice(50,n,replace=False).tolist()); src=im.copy()
    hsv=cv2.cvtColor(src,cv2.COLOR_BGR2HSV); wire=((hsv[...,1]>110)&(hsv[...,2]>90))|(hsv[...,2]<60); wire=cv2.dilate(wire.astype(np.uint8),np.ones((2,2)))>0
    keep=np.zeros(im.shape[:2],np.uint8)
    for j,(x,y,r) in enumerate(FULL):
        if j not in gone: keep|=disc(im.shape,x,y,r)
    for i in gone:
        x,y,r=FULL[i]; m=disc(im.shape,x,y,r*rng.uniform(.98,1.08)); a=int(r*1.15); y0,y1,x0,x1=int(y)-a,int(y)+a,int(x)-a,int(x)+a
        k=(m>0)&(keep==0)
        if rng.random()<.6: k&=~wire
        k=k[y0:y1,x0:x1].astype(np.float32); k=cv2.GaussianBlur(k,(0,0),rng.uniform(.5,1.5))[...,None]
        im[y0:y1,x0:x1]=np.clip(im[y0:y1,x0:x1]*(1-k)+floor(rng,2*a,2*a,own)*k,0,255)
    if rng.random()<.5: # single lids brighter or darker
        for j in rng.choice(50,int(rng.integers(1,8)),replace=False):
            if j in gone: continue
            x,y,r=FULL[j]; m=cv2.GaussianBlur((disc(im.shape,x,y,r)>0).astype(np.float32),(0,0),1.5)[...,None]
            im=np.clip(im*(1+m*(rng.uniform(.45,1.25)-1)),0,255).astype(np.uint8)
    pts=[(1 if j in gone else 0,*p) for j,p in enumerate(FULL)]
    return im,pts
def five_copy(rng):
    """The box with five: lids removed and copies of the standing one put on the floor."""
    im=img('box_open_5.jpg').copy(); own=OWN5; pts=[(0,*p) for p in FIVE]
    x,y,r=FIVE[4]; s=int(r*1.12); cap=im[int(y)-s:int(y)+s,int(x)-s:int(x)+s].copy()
    if rng.random()<.3:
        k=cv2.GaussianBlur(disc(im.shape,x,y,r*1.25).astype(np.float32)/255,(0,0),3)[...,None]; w=int(r*3.4); X,Y=int(x)-w//2,int(y)-w//2
        im[Y:Y+w,X:X+w]=np.clip(im[Y:Y+w,X:X+w]*(1-k[Y:Y+w,X:X+w])+floor(rng,w,w,own)*k[Y:Y+w,X:X+w],0,255); pts.pop()
    y0,y1,x0,x1=own['floor']; done=[p[1:] for p in pts]
    for _ in range(int(rng.choice([0,0,1,3,6,12]))):
        u,v=rng.uniform(x0+s,x1-s),rng.uniform(y0+s,y1-s)
        if any(np.hypot(u-a,v-b)<2.02*r for a,b,_ in done): continue
        t=cv2.warpAffine(cap,cv2.getRotationMatrix2D((s,s),rng.uniform(0,360),1),(2*s,2*s),borderMode=cv2.BORDER_REPLICATE)*rng.uniform(.8,1.1)
        k=cv2.GaussianBlur((disc((2*s,2*s),s,s,r)>0).astype(np.float32),(0,0),1.2)[...,None]; U,V=int(u)-s,int(v)-s
        im[V:V+2*s,U:U+2*s]=np.clip(im[V:V+2*s,U:U+2*s]*(1-k)+t*k,0,255); done.append((U+s,V+s,r)); pts.append((0,U+s,V+s,r))
    return im,pts
OWN5=None
def init():
    global OWN5; OWN5=dict(im=img('box_open_5.jpg'),floor=(1000,1540,275,770))
def back(rng,w,h):
    t=rng.random()
    if t<.5: b=np.full((h,w,3),rng.uniform(15,110)*rng.uniform(.85,1.15,3),np.float32)
    else:
        s=img(str(rng.choice(['belt_2.25.jpg','belt_3.15.jpg','box_open_5.jpg']))); a=int(min(s.shape[:2])*.22); s=s[:a,:a] if t<.75 else s[-a:,-a:]
        b=cv2.GaussianBlur(cv2.resize(s,(w,h)),(0,0),3).astype(np.float32)*rng.uniform(.4,1.1)
    return b
def one(a):
    out,mode,i,seed,split=a; init(); rng=np.random.default_rng([seed,i]); w,h=SIZES[rng.integers(len(SIZES))]
    t=rng.random(); kind='neg' if t<.08 else {'full':'full','five':'five','both':'full' if t<.72 else 'five'}[mode]
    if kind=='neg': im,pts=img(str(rng.choice(NEG))),[]
    elif kind=='full': im,pts=full_copy(rng,OWN5 if mode!='full' else None)
    else: im,pts=five_copy(rng)
    H,W=im.shape[:2]; ang=float(rng.choice([0,90,180,270])+rng.normal(0,10)) if rng.random()<.75 else rng.uniform(0,360)
    c,s=abs(np.cos(np.radians(ang))),abs(np.sin(np.radians(ang))); z=rng.uniform(.5,1.15)*min(w/(W*c+H*s),h/(W*s+H*c))
    if kind=='five': z*=rng.uniform(1,1.6)
    M=np.vstack([cv2.getRotationMatrix2D((W/2,H/2),ang,z),[0,0,1]]); f=1-min(1,z*max(W*c+H*s,0)/w)
    M[0,2]+=w/2-W/2+rng.uniform(-.5,.5)*w*max(.06,f); M[1,2]+=h/2-H/2+rng.uniform(-.04,.04)*h
    q=np.float32([[0,0],[w,0],[w,h],[0,h]]); M=cv2.getPerspectiveTransform(q,(q+rng.uniform(-.035,.035,(4,2))*np.array([w,h])).astype(np.float32))@M
    if z<.6: im=cv2.GaussianBlur(im,(0,0),.35/z)
    o=cv2.warpPerspective(im,M,(w,h)).astype(np.float32); mk=cv2.warpPerspective(np.ones((H,W),np.float32),M,(w,h))[...,None]
    o=o*mk+back(rng,w,h)*(1-mk)
    o=o*rng.uniform(.5,1.35)*rng.uniform(.9,1.1,3)
    if rng.random()<.5: o*=np.linspace(rng.uniform(.6,1),rng.uniform(.8,1.15),w)[None,:,None]
    o=255*np.clip(o/255,0,1)**rng.uniform(.8,1.25); bl=rng.uniform(0,1.4)
    if bl>.3: o=cv2.GaussianBlur(o,(0,0),bl)
    if rng.random()<.2: n=int(rng.integers(3,8)); K=np.zeros((n,n),np.float32); K[n//2]=1/n; o=cv2.filter2D(o,-1,K)
    o=np.clip(o+rng.normal(0,rng.uniform(0,7),o.shape),0,255).astype(np.uint8); L=[]
    for k,x,y,r in pts:
        th=np.linspace(0,2*np.pi,24); p=M@np.stack([x+r*np.cos(th),y+r*np.sin(th),np.ones(24)]); p=p[:2]/p[2]
        x0,y0=p.min(1); x1,y1=p.max(1); A=(x1-x0)*(y1-y0); x0,x1=np.clip([x0,x1],0,w); y0,y1=np.clip([y0,y1],0,h)
        if (x1-x0)*(y1-y0)<.5*A: continue
        L.append(f'{k} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}')
    cv2.imwrite(f'{out}/images/{split}/real_{i:05d}.jpg',o,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(75,96))]); Path(f'{out}/labels/{split}/real_{i:05d}.txt').write_text('\n'.join(L)); return len(L)
if __name__=='__main__':
    out,mode,n,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
    for a in('images','labels'):
        for b in('train','val'): Path(out,a,b).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as ex: r=list(ex.map(one,[(out,mode,i,seed,'val' if i%10==0 else 'train') for i in range(n)],chunksize=8))
    print(mode,n,'pictures',sum(r),'labels')
