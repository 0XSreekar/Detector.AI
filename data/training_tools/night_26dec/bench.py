"""Moving capacitors through the real CapacitorReader in 4K pictures. Only labels that no training has seen.
bench.py <src folder> <net or -> <give up frames or 0> <trials per cell> <seed> [other]"""
import sys,cv2,time,json,numpy as np
src,netfile,patience,trials,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); other='other' in sys.argv
sys.path.insert(0,src); sys.path.insert(0,'./tests/integration'); cv2.setNumThreads(2)
from capqc.capacitor_reader import CapacitorReader; from capqc.config import load_config; from capqc.contracts import Frame; from capqc.ocr_engine import PrimaryReader,BackupReader
from synth import Synth,ratio,OURS,TEST; import synth,pickle
from glyphs import K
RECT={'2.00_cap_2.00_a':(112,66,908,446),'2.50_cap_2.50_b':(118,42,918,428),'3.15_cap_3.15_a':(86,92,952,498),'4.00_cap_4.00_a':(116,32,926,416),'2.00_zoom_put':(82,18,924,488),'2.50_cmp_1.0':(66,58,922,484)}
raw={n:cv2.imread(f'cut_{n}.png') for n in RECT}
def ink225():
    im=cv2.imread('ins/f_04.png'); M=cv2.getRotationMatrix2D((130,180),-1.6,1); g=cv2.cvtColor(cv2.warpAffine(im,M,(358,356),flags=3,borderMode=1),6); r,_=ratio(cv2.resize(g,None,fx=2,fy=2,interpolation=3),61); z=np.clip(1-r[325:398,318:368+0],0,1); z=1-r[322:400,150:372]; z=z/np.percentile(z,99.3); m=(z>.45); ys,xs=np.nonzero(m); return np.clip(cv2.resize(z[ys.min()-2:ys.max()+3,xs.min()-2:xs.max()+3],(600,140)),0,1)
I225=ink225(); cv2.imwrite('ink225.png',np.uint8(255-I225*255)); S=Synth(everything=True)
def write(name,ink,g):
    """Another rating on a test body: its own print is taken off, the new ink is put on."""
    im=raw[name].astype(np.float32).copy(); gray=cv2.cvtColor(raw[name],6); r,p=ratio(gray); hole=np.zeros(gray.shape,'B'); hole[142:199,503:686]=(r[142:199,503:686]<.965)*255; hole=cv2.dilate(hole,np.ones((7,7),'B')); im=cv2.inpaint(raw[name],hole,5,cv2.INPAINT_TELEA).astype(np.float32); h=38; y,x=170-h//2,511; im[y:y+h,x:x+164]*=(1-.55*np.clip(cv2.resize(ink,(164,h),interpolation=cv2.INTER_AREA),0,1))[...,None]; return im.astype('B')
def item(rating,g):
    if other: r=f'{g.integers(1,6)}.{g.integers(0,6)}{g.choice([0,5])}'; 
    if other:
        while r in OURS: r=f'{g.integers(1,6)}.{g.integers(0,6)}{g.choice([0,5])}'
        n=list(RECT)[g.integers(len(RECT))]; return r,write(n,S.line(r,g),g),RECT[n]
    if rating=='2.25': n=list(RECT)[g.integers(len(RECT))]; return rating,write(n,I225,g),RECT[n]
    n=[k for k in RECT if k.startswith(rating)]; n=n[g.integers(len(n))]; return rating,raw[n],RECT[n]
yy=np.random.default_rng(5).normal(0,1,(540,960,3)); belt=np.clip(cv2.resize(cv2.GaussianBlur(yy,(0,0),2)*14,(3840,2160))+[52,38,32],0,255).astype('B')
primary,backup=PrimaryReader('small'),BackupReader(); backup.read_line(np.full((48,320,3),255,'B')); cfg=load_config(); net=None
if patience: cfg['capacitor']['give_up_frames']=patience
if netfile!='-':
    from capqc.rating_net import RatingNet; net=RatingNet(netfile,.95)
def run(rating,L,blur,g):
    """blur in pixels of the 4K picture, along the way it moves. 20 pictures a second reach the reader."""
    rating,im,(x0,y0,x1,y1)=item(rating,g); m=np.zeros(im.shape[:2],'B'); q=46; cv2.rectangle(m,(x0+q,y0),(x1-q,y1),255,-1); cv2.rectangle(m,(x0,y0+q),(x1,y1-q),255,-1)
    for a in(x0+q,x1-q):
        for b in(y0+q,y1-q): cv2.circle(m,(a,b),q,255,-1)
    k=L/(x1-x0); ang=g.uniform(0,360); R=int(L*.62)+24; M=cv2.getRotationMatrix2D(((x0+x1)/2,(y0+y1)/2),ang,k); M[:,2]+=[R-(x0+x1)/2,R-(y0+y1)/2]
    fl=cv2.INTER_AREA; body=cv2.warpAffine(cv2.GaussianBlur(im,(0,0),max(.01,.35/k)),M,(2*R,2*R),flags=cv2.INTER_LINEAR).astype(np.float32); al=cv2.warpAffine(cv2.GaussianBlur(m,(0,0),max(.01,.35/k)),M,(2*R,2*R),flags=cv2.INTER_LINEAR).astype(np.float32)/255
    body*=al[...,None]
    if blur>1:
        n=int(np.ceil(blur)); ker=np.ones((1,n),np.float32); ker[0,-1]=blur-n+1; ker/=ker.sum(); body=cv2.filter2D(body,-1,ker); al=cv2.filter2D(al,-1,ker)
    light=g.uniform(.6,1.05); defocus=g.uniform(.2,.8); noise=g.uniform(1.5,5.5); speed=max(30,blur*g.uniform(18,34)); X=-R*1.; Y=int(g.uniform(R,2160-R)); args=(cfg,primary,backup) ; rd=CapacitorReader(*args,**({'rating_net':net} if net else {})); t=0.; got=None; seen=0; took=[]
    X=float(g.uniform(R,R+speed))  # starts just inside
    while True:
        xi=int(round(X)); f=belt.copy()
        if xi-R<3840-0 and xi+R<=3840:
            spot=f[Y-R:Y+R,xi-R:xi+R].astype(np.float32)*(1-al[...,None])+body; seen+=1
            spot=cv2.GaussianBlur(spot,(0,0),defocus)*light+cv2.GaussianBlur(g.normal(0,1,spot.shape).astype(np.float32),(0,0),.5)*noise*1.7
            f[Y-R:Y+R,xi-R:xi+R]=cv2.imdecode(cv2.imencode('.jpg',np.clip(spot,0,255).astype('B'),[1,82])[1],1)
        elif seen and t>9e8: break
        else: gone=True; seen+=1
        a=time.time(); out=rd.update(Frame(f,seen,t)); took.append(time.time()-a); t+=.05; X+=speed
        if out: got=out[0]; break
        if seen>75: break
    v='nothing' if got is None else got.status.value if got.rating is None or got.status.value=='AMBER' else ('right' if got.rating==rating and got.status.value=='GREEN' else 'WRONG' if got.status.value=='GREEN' or not other else 'red')
    return v,rating,got and got.rating,seen,np.median(took)
if __name__=='__main__':
    from collections import Counter,defaultdict
    g=np.random.default_rng(seed); T=defaultdict(Counter); bad=[]; ms=[]; res=[]
    for L in(290,490):
        for share in((0,.006,.012,.018,.024,.030) if not other else (0,.012,.024)):
            for i in range(trials):
                for r in OURS:
                    v,rr,gr,n,tk=run(r,L,share*L,g); T[(L,share)][v]+=1; ms.append(tk); res.append((L,share,rr,v,gr,n))
                    if v=='WRONG': bad.append((L,share,rr,gr,n))
    json.dump(res,open(f'bench_{sys.argv[6] if len(sys.argv)>6 else "x"}_{seed}.json','w'))
    for (L,s),c in T.items(): print(L,'blur %.1f px'%(s*L),dict(c))
    print('WRONG',bad,'| ms a picture',round(np.median(ms)*1000))
