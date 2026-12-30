"""Full boxes through the app's counter. cnt2.py <model> <boxes per line> <seed>. New seeds, so no training picture is used; the box itself is the one real photo."""
import sys,cv2,numpy as np; from collections import Counter,defaultdict
model,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); import os; HERE=os.getcwd()
sys.path[:0]=['backend']; import realset2 as R2
from capqc.config import load_config; from capqc.trained_lids import TrainedLids; from capqc.lid_counter import LidCounter; from capqc.contracts import Frame
from boxes import KINDS; C=load_config(); C['lids']['model']=model if model.startswith('/') else f'{HERE}/{model}'; T=TrainedLids(C); cv2.setNumThreads(3)
def view(im,g):
    h,w=im.shape[:2]; k=g.uniform(1450,2050)/h; a=g.choice([0,90,180,270])+g.uniform(-7,7); M=np.vstack([cv2.getRotationMatrix2D((w/2,h/2),a,k),[0,0,1]]); M[0,2]+=1920-w/2+g.uniform(-250,250); M[1,2]+=1080-h/2
    q=np.float32([[0,0],[3840,0],[3840,2160],[0,2160]]); M=cv2.getPerspectiveTransform(q,(q+g.uniform(-.02,.02,(4,2))*[3840,2160]).astype(np.float32))@M
    f=cv2.warpPerspective(im,M,(3840,2160),flags=cv2.INTER_CUBIC,borderValue=(38,35,35)); f=cv2.GaussianBlur(f,(0,0),g.uniform(.4,2.4)); return np.clip(f*g.uniform(.55,1.12)+cv2.resize(g.normal(0,g.uniform(1,6),(540,960,3)).astype(np.float32),(3840,2160)),0,255).astype('B')
bad=[]
for kind in KINDS:
    g=np.random.default_rng([seed,list(KINDS).index(kind)]); full,miss=Counter(),Counter()
    for i in range(n):
        m=int(g.choice([0,0,1,2,4])) if i%5 else 0; gone=set(g.choice(50,m,replace=False).tolist()); im=R2.box(g,kind,gone); base=view(im,g); c=LidCounter(C,T); r=None
        for k in range(5): r=c.update(Frame(np.clip(base.astype(np.int16)+g.integers(-3,4),0,255).astype('B') if k else base,k,k/30)) or r
        v=r.status.value; ok=(v=='GREEN' and r.count==50) if m==0 else (v=='RED' and r.count==50-m)
        (full if m==0 else miss)['exact' if ok else ('GREEN WRONG' if v=='GREEN' else 'red, other number' if v=='RED' else 'amber')]+=1
        if v=='GREEN' and m: bad.append((kind,i,m))
    print(f"{kind:17}{'(never trained) ' if kind in R2.HELD else '':16} full box:",dict(full),'| some missing:',dict(miss),flush=True)
print('WRONG GREEN',bad)
