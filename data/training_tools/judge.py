"""A judgement of a detector. python judge.py <folder with circle_lids.py> real|drawn first last"""
import sys,os,collections,random,time
sys.path[:0]=[sys.argv[1],'./real','backend','./scripts']
import cv2,numpy as np
from circle_lids import CircleLidDetector
from truth import TRUTH,R
from capqc.config import load_config; from capqc.contracts import Frame; from capqc.lid_counter import LidCounter
cfg=load_config(); a,b=int(sys.argv[3]),int(sys.argv[4])
def run(im,sample=None):
    c=LidCounter(cfg,CircleLidDetector(),sample=sample); r=None
    for f in range(5): r=c.update(Frame(im,f,f/30)) or r
    return (r.status.value,r.count,r.reason) if r else ('NONE',0,'')
def remove(im,pts,gone,rng,style):
    """Take capacitors out. 0: flat dark disc, 1: dark floor with wires of neighbours kept, 2: brown floor, wires kept"""
    o=im.copy(); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    wire=((hsv[...,1]>110)&(hsv[...,2]>90))|(hsv[...,2]<60); wire=cv2.dilate(wire.astype(np.uint8),np.ones((2,2)))>0
    for i in gone:
        x,y,r=pts[i]; m=np.zeros(im.shape[:2],np.uint8); cv2.circle(m,(round(x),round(y)),round(r*1.03),255,-1)
        cx,cy=im.shape[1]/2,im.shape[0]/2; d=np.array([cx-x,cy-y])/max(im.shape)*.55
        cv2.circle(m,(round(x+d[0]*r/12),round(y+d[1]*r/12)),round(r*.95),255,-1)
        for j,(u,v,q) in enumerate(pts):
            if j!=i and j not in gone: cv2.circle(m,(round(u),round(v)),round(q),0,-1)
        k=(m>0)&(~wire if style else True); col=np.array([(22,30,42),(18,22,30),(60,85,115)][style])
        o[k]=np.clip(col+rng.normal(0,5,(int(k.sum()),3)),0,255)
    return o
def view(im,pts,ang,frac,gain,blur,noise,rng,wh=(3840,2160)):
    h,w=im.shape[:2]; c,s_=abs(np.cos(np.radians(ang))),abs(np.sin(np.radians(ang))); s=frac*min(wh[0]/(w*c+h*s_),wh[1]/(w*s_+h*c))
    M=cv2.getRotationMatrix2D((w/2,h/2),ang,s); M[:,2]+=np.array(wh)/2-[w/2,h/2]
    o=cv2.warpAffine(im,M,wh,flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC,borderValue=(35,35,38)).astype(np.float32)*gain
    if blur: o=cv2.GaussianBlur(o,(0,0),blur)
    return np.clip(o+rng.normal(0,noise,o.shape).astype(np.float32),0,255).astype(np.uint8)
C=collections.defaultdict(collections.Counter); bad=[]; T=[]
if sys.argv[2]=='real':
    full,five=cv2.imread(R+'box_full_50.jpg'),cv2.imread(R+'box_open_5.jpg')
    for k in range(a,b):
        rng=np.random.default_rng(90000+k); random.seed(90000+k); ang=rng.choice([90,270,rng.uniform(75,105),rng.uniform(0,360)]); q=dict(frac=rng.uniform(.6,1),gain=rng.uniform(.6,1.2),blur=rng.uniform(0,3),noise=rng.uniform(0,8),rng=rng)
        n=[0,1,0,2,1,4,5][k%7]
        if n==5:
            s=run(view(five,None,ang,**q),5); key='5 loose, sample mode'; ok=s[0]=='GREEN'; C[key]['right' if ok else s[0]]+=1
            t=run(view(five,None,ang,**q)); C['5 loose, full app'][t[0]]+=1
            if t[0]=='GREEN' or s[0]=='RED': bad.append((k,key,s,t))
            continue
        gone=random.sample(range(50),n); st=int(rng.integers(3)); e=remove(full,TRUTH['box_full_50.jpg'],gone,rng,st); s=run(view(e,None,ang,**q))
        want=('GREEN',50) if n==0 else ('RED',50-n); v='right' if s[:2]==want else 'FALSE GREEN' if s[0]=='GREEN' else 'FALSE RED' if s[0]=='RED' and n==0 else 'red, wrong number' if s[0]=='RED' else s[0]
        C[f'{n} missing'][v]+=1
        if v.startswith(('FALSE','red')): bad.append((k,n,'style',st,'gone',gone,s[:2],round(q['blur'],1),round(q['gain'],2)))
else:
    from draw_boxes import draw_box
    for i in range(a,b):
        k=['full','missing','missing','sparse','empty','negative'][i%6]; im,l=draw_box(np.random.default_rng(700000+i),k)
        n=sum(p[0]=='lid' for p in l); h=sum(p[0]=='empty_slot' for p in l); s=run(im)
        if s[0]=='GREEN': v='green' if k=='full' else 'FALSE GREEN'
        elif s[0]=='RED': v='FALSE RED' if k!='missing' else 'red'
        else: v=s[0]
        C[k][v]+=1
        if v.startswith('FALSE'): bad.append((i,k,'lids',n,'holes',h,s))
for k,c in sorted(C.items()): print(k,dict(c))
print(len(bad),bad[:12])
