"""Training boxes of all wire colours and tonight's phone pictures, finished like the first set. python realset2.py <out> <count> <seed>"""
import sys,cv2,numpy as np
S='./'
sys.path[:0]=[S+'train',S+'real',S+'night']
import realset as r; from boxes import bare,draw,KINDS,P
from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
HELD=('red and black','cream')  # never trained, only tested
PHONE={'put_z1.0_74.png':[(1173,476,82),(1146,1510,78),(1146,1354,80),(1157,1663,79)],'put_z1.0_75.png':[(1173,476,82),(1146,1510,78),(1146,1354,80),(1157,1663,79)],'lay/z1.0.png':[(966,1691,76)],'clean.jpg':[(1356,1893,82),(912,1908,82),(1392,1680,82),(1173,1905,82)]}
_p={}
def phone(n):
    if n not in _p:
        im=cv2.imread(S+n); im=im if im.shape[1]>3000 else cv2.resize(im,(3840,2160),interpolation=2); _p[n]=cv2.resize(im[:,:2300],None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA)
    return _p[n]
B=None; TRICKS='tricks' in sys.argv
def box(g,kind,gone,own=None):
    """The bare box, some capacitors taken out, new wires. Tops without a capacitor show the dark floor."""
    global B
    if B is None: B=bare()
    im=B.copy(); keep=np.zeros(im.shape[:2],'B')
    for j,(x,y,q) in enumerate(P):
        if j not in gone: keep|=r.disc(im.shape,x,y,q)
    for i in gone:
        x,y,q=P[i]; m=r.disc(im.shape,x,y,q*g.uniform(.98,1.1)); a=int(q*1.2); y0,x0=int(y)-a,int(x)-a; k=((m>0)&(keep==0))[y0:y0+2*a,x0:x0+2*a].astype(np.float32); k=cv2.GaussianBlur(k,(0,0),g.uniform(.5,1.6))[...,None]; im[y0:y0+2*a,x0:x0+2*a]=np.clip(im[y0:y0+2*a,x0:x0+2*a]*(1-k)+r.floor(g,2*a,2*a,own)*k,0,255)
        if TRICKS and g.random()<.45:  # shine, or a plain disc without holes and wires, in the empty place
            if g.random()<.5:
                yy,xx=np.mgrid[y0:y0+2*a,x0:x0+2*a]; w=q*g.uniform(.3,.85); o=q*g.uniform(-.35,.35,2); im[y0:y0+2*a,x0:x0+2*a]=np.clip(im[y0:y0+2*a,x0:x0+2*a]+(np.exp(-((xx-x-o[0])**2+(yy-y-o[1])**2)/(2*w*w))*g.uniform(90,260))[...,None],0,255)
            else:
                v=g.uniform(150,240)*g.uniform(.95,1.05,3); d=np.zeros(im.shape[:2],np.float32); cv2.circle(d,(round(x+g.uniform(-4,4)),round(y+g.uniform(-4,4))),round(q*g.uniform(.6,1.02)),1,-1,cv2.LINE_AA); d=cv2.GaussianBlur(d,(0,0),g.uniform(.5,1.5))[...,None]; ramp=np.linspace(g.uniform(.75,1),g.uniform(.75,1.05),im.shape[1])[None,:,None]; im=np.clip(im*(1-d)+d*v*ramp,0,255).astype('B')
                if g.random()<.4:
                    t=g.uniform(0,6.28); c=list(KINDS.values())[g.integers(len(KINDS))][0]; cv2.line(im,(int(x-q*np.cos(t)*1.4),int(y-q*np.sin(t)*1.4)),(int(x+q*np.cos(t)*1.4),int(y+q*np.sin(t)*1.4)),tuple(float(z) for z in c),int(g.integers(6,10)),cv2.LINE_AA)
    if g.random()<.5:
        for j in g.choice(50,int(g.integers(1,9)),replace=False):
            if j not in gone: x,y,q=P[j]; m=cv2.GaussianBlur((r.disc(im.shape,x,y,q)>0).astype(np.float32),(0,0),1.5)[...,None]; im=np.clip(im*(1+m*(g.uniform(.5,1.25)-1)),0,255).astype('B')
    return draw(im,g,kind,gone)
old_full,old_five=r.full_copy,r.five_copy
def full(g,own):
    if g.random()<.3: return old_full(g,own)
    n=int(g.choice([0,1,2,3,5,8,15,30,45],p=[.24,.22,.14,.1,.1,.07,.06,.04,.03])); gone=set(g.choice(50,n,replace=False).tolist()); kind=[k for k in KINDS if k not in HELD][g.integers(len(KINDS)-len(HELD))]
    return box(g,kind,gone,own),[(1 if j in gone else 0,*p) for j,p in enumerate(P)]
def few(g):
    if g.random()<.45: return old_five(g)
    n=list(PHONE)[g.integers(len(PHONE))]; im=phone(n); return im.copy(),[(0,x*.55,y*.55,q*.55) for x,y,q in PHONE[n]]
r.full_copy,r.five_copy=full,few
def one(a): return r.one(a)
if __name__=='__main__':
    out,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); bare()
    for a in('images','labels'):
        for b in('train','val'): Path(out,a,b).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as ex: q=list(ex.map(one,[(out,'both',i,seed,'val' if i%12==0 else 'train') for i in range(n)],chunksize=8))
    print(n,'pictures',sum(q),'labels')
