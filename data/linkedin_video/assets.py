"""Pictures for the film: the real app on real photos, and the real reader on a simulated belt."""
import sys,json,cv2,os,pathlib,numpy as np
F=pathlib.Path(__file__).resolve().parent/'a'; R=F.parents[2]; F=str(F)+'/'
sys.path[:0]=[str(R/'backend'),str(R/'tests/verify'),str(R/'scripts')]; os.chdir(R)
import vbelt
from capqc.config import load_config
from capqc.contracts import Frame
from capqc.trained_lids import TrainedLids
from capqc.lid_counter import LidCounter
from capqc.sticker_reader import StickerReader
from capqc.ocr_engine import PrimaryReader,BackupReader
from capqc.capacitor_reader import CapacitorReader
from capqc import rating_net
cfg=load_config(); L=TrainedLids(cfg); out={}
im=cv2.imread('samples/box_full_50.jpg'); c=LidCounter(cfg,L); r=None
for k in range(8): r=c.update(Frame(im,k,k/30)) or r
print('count',r.count,r.status); out['lids']=[(l.x,l.y,l.r) for l in r.lids]; out['box']=im.shape[:2]
cv2.imwrite(F+'box.jpg',im,[1,95])
p,b=PrimaryReader(cfg["capacitor"]["reader"]),BackupReader()
table=cv2.imread('samples/box_closed_on_wood.jpg'); 
im=table[:, :1500]; s=StickerReader(cfg,p,b); a=None
for k in range(20):
    a=s.update(Frame(im,k,k/30))
    if a: break
print('sticker',a.rating_value,a.quantity,a.status); h,w=im.shape[:2]
out['sticker']=[[[h-int(y),int(x)] for x,y in o.points] for o in s.overlays()]; out['stickerSize']=[h,w]
# the film hides the maker's phone number and email
show=table.copy(); show[830:1300,395:490]=cv2.GaussianBlur(show[830:1300,395:490],(0,0),14)
cv2.imwrite(F+'table.jpg',show,[1,94]); cv2.imwrite(F+'sticker.jpg',cv2.rotate(show[:, :1500],cv2.ROTATE_90_CLOCKWISE),[1,95])
N=PrimaryReader(cfg["capacitor"]["finder"])
rd=CapacitorReader(cfg,p,b,N,rating_net.load(cfg)); wood=table[:,900:]; one=[]
for k in range(30):
    one+=rd.update(Frame(wood,k,k/30)) or []
    if one: break
print('table capacitor',[(o.rating,o.status.name) for o in one]); out['one']=[[[int(x)+900,int(y)] for x,y in o.points] for o in rd.overlays() if o.kind=='polygon']
for n in ('2.00','2.25','2.50','3.15','4.00'): cv2.imwrite(F+n+'.jpg',cv2.imread(f'samples/labels/{n}_belt.jpg'),[1,95])
rd=CapacitorReader(cfg,p,b,N,rating_net.load(cfg))
rng=np.random.default_rng(3); y,x=np.mgrid[0:1080,0:1920]; caps=[]
for i,n in enumerate(('2.50','2.00','4.00','2.25','3.15')):
    col=cv2.imread(f'samples/labels/{n}_belt.jpg'); _,mask,hull=vbelt.body(cv2.cvtColor(col,6)); bx,by,w,h=cv2.boundingRect(hull)
    caps.append((col*mask[...,None],mask.astype(np.float32),(bx+w/2,by+h/2),470/w,[-3,4,-6,2,5][i],[-60,70,-20,50,-40][i]))
V,B=15,7; ker=np.ones((1,B),np.float32)/B; out['belt']=[]; out['done']=[]
for k in range(300):
    t=k*V; g=30+3*np.sin((x-t)*.35)+2*np.sin(y*.5); base=np.dstack([g*1.35,g*1.1,g*.95]).astype(np.float32)
    for i,(col,mask,cen,sc,ang,dy) in enumerate(caps):
        cx=-300-i*800+t
        if not -400<cx<2320: continue
        M=cv2.getRotationMatrix2D(cen,ang,sc); M[:,2]+=np.array([cx,540+dy])-cen
        a=cv2.warpAffine(mask,M,(1920,1080))[...,None]; q=cv2.warpAffine(col,M,(1920,1080),flags=cv2.INTER_AREA)
        base=base*(1-.45*np.roll(cv2.GaussianBlur(a,(0,0),14)[...,None],14,0)); base=base*(1-a)+q
    fr=np.clip(cv2.filter2D(base,-1,ker)+rng.normal(0,2.5,base.shape),0,255).astype(np.uint8)
    for z in rd.update(Frame(fr,k,k/30)): out['done'].append((k,z.rating,z.status.name,z.reason))
    out['belt'].append([([[int(u) for u in q] for q in o.points],o.status.name,o.text) for o in rd.overlays()])
    cv2.imwrite(F+f'belt/{k:03d}.jpg',fr,[1,92])
print(out['done']); json.dump(out,open(F+'data.json','w')); open(F+'data.js','w').write('window.D='+json.dumps(out))
