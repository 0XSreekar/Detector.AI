"""Training pictures: a real capacitor body, any rating written with real ink, then movement blur, light, glare, noise as a phone sees it."""
import cv2,glob,numpy as np,pickle,os
from PIL import Image,ImageDraw,ImageFont
HERE=os.path.dirname(os.path.abspath(__file__)); W,H=960,512
OURS=('2.00','2.25','2.50','3.15','4.00'); CELLS=((4,86),(124,202),(202,282)); BAND=(600,140)
TEST=('2.00_cap_2.00_a','2.00_zoom_put','2.50_cap_2.50_b','2.50_cmp_1.0','2.50_z1.6','3.15_cap_3.15_a','4.00_cap_4.00_a')  # never used for training while measuring
ZONE=(592.,169.); SPAN=(200.,64.)  # middle and size of the cut that the reading network sees, in the 960 picture
def ratio(g,k=41):
    g=g.astype(np.float32); p=cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((k,k),'B')),(0,0),12); return np.clip(g/np.maximum(p,1),0,1),p
def fonts():
    out=[]
    for f,i in (('/System/Library/Fonts/HelveticaNeue.ttc',1),('/System/Library/Fonts/Supplemental/Arial Bold.ttf',0),('/System/Library/Fonts/Avenir Next.ttc',0),('/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf',0),('/System/Library/Fonts/Supplemental/Verdana Bold.ttf',0)):
        if os.path.exists(f): out.append(ImageFont.truetype(f,146,index=i))
    return out
FONTS=fonts()
class Synth:
    def __init__(self,everything=False):
        lines=pickle.load(open(f'{HERE}/lines.pkl','rb')); names=[os.path.basename(p)[4:-4] for p in sorted(glob.glob(f'{HERE}/cut_*.png'))]
        use=[n for n in names if everything or n not in TEST]; self.bodies=[]
        for n in use:
            g=cv2.cvtColor(cv2.imread(f'{HERE}/cut_{n}.png'),6); r,p=ratio(g); y0,y1,x0,x1=142,199,503,686
            hole=np.zeros(g.shape,'B'); hole[y0:y1,x0:x1]=(r[y0:y1,x0:x1]<.965)*255; hole=cv2.dilate(hole,np.ones((7,7),'B')); hole[y1+2:]=0
            clean=cv2.inpaint(g,hole,5,cv2.INPAINT_TELEA); self.bodies.append((n,cv2.copyMakeBorder(clean,0,H-g.shape[0],0,0,cv2.BORDER_REPLICATE)))
        self.lines={n:b for n,b in lines.items() if everything or n not in TEST}
        self.digits={}; self.tails=[]
        for n,b in self.lines.items():
            self.tails.append((b[:,86:124],b[:,284:]))
            for ch,(a,z) in zip(n[0]+n[2:4],CELLS): self.digits.setdefault(ch,[]).append(cv2.resize(b[:,a:z],(80,140)))
        for f in FONTS:
            for ch in '0123456789':
                im=Image.new('L',(120,180),0); d=ImageDraw.Draw(im); box=d.textbbox((0,0),ch,font=f); d.text((60-(box[0]+box[2])/2,90-(box[1]+box[3])/2),ch,font=f,fill=255)
                a=np.asarray(im,np.float32)/255; ys,xs=np.nonzero(a>.3); a=cv2.resize(a[ys.min():ys.max()+1,xs.min():xs.max()+1],(66,112)); self.digits.setdefault(ch,[]).append(cv2.copyMakeBorder(a,14,14,7,7,cv2.BORDER_CONSTANT))
    def line(self,rating,g):
        """The ink of 'd.dd MFD' as a 600 x 140 picture."""
        own=[b for n,b in self.lines.items() if n.startswith(rating)]
        if own and g.random()<.6: return self.vary(own[g.integers(len(own))].copy(),g)
        dot,tail=self.tails[g.integers(len(self.tails))]; b=np.zeros((140,600),np.float32); b[:,86:124]=dot; b[:,284:]=tail
        for ch,(a,z) in zip(rating[0]+rating[2:4],CELLS):
            k=self.digits[ch]; k=k[:-len(FONTS)] if len(k)>len(FONTS) and g.random()<.8 else k; q=k[g.integers(len(k))]; w=int((z-a)*g.uniform(.94,1.05)); k=a+int(g.integers(-3,4)); k=max(0,k); b[:,k:k+w]=np.maximum(b[:,k:k+w],cv2.resize(q,(w,140)))
        return self.vary(b,g)
    def vary(self,b,g):
        """The same print from another machine run or camera: thicker, thinner, softer, a little bent, uneven ink."""
        t=g.random(); n=int(g.integers(2,6))
        if t<.25: b=cv2.dilate(b,np.ones((n,n),'B'))
        elif t<.5: b=cv2.erode(b,np.ones((n,n),'B'))
        if g.random()<.5: b=cv2.GaussianBlur(b,(0,0),g.uniform(.6,4))
        h,w=b.shape; dx=cv2.resize(g.normal(0,1,(3,7)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*g.uniform(0,3.5); dy=cv2.resize(g.normal(0,1,(3,7)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*g.uniform(0,3.5); x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); sl=g.normal(0,.05); b=cv2.remap(b,x+dx+(y-h/2)*sl,y+dy,cv2.INTER_LINEAR)
        if g.random()<.5: b=b*np.clip(1+.35*cv2.resize(g.normal(0,1,(6,24)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC),.45,1.3)
        return np.clip(b,0,1)
    def picture(self,g,rating=None,length=None,blur=None,direction=None,hard=True,flip=None,damage=True):
        """-> grey 960 x 512 cut-out as the app makes it, 2x3 matrix (place in the reading cut -> place in the picture), three digits (10 = not readable), upright?"""
        if rating is None: rating=OURS[g.integers(5)] if g.random()<.5 else f'{g.integers(10)}.{g.integers(10)}{g.choice([0,5]) if g.random()<.6 else g.integers(10)}'
        n,body=self.bodies[g.integers(len(self.bodies))]; im=body.astype(np.float32).copy(); target=[int(c) for c in rating[0]+rating[2:4]]
        w=int(164*g.uniform(.96,1.06)); h=int(w*140/600*g.uniform(.94,1.12)); ink=cv2.resize(self.line(rating,g),(w,h),interpolation=cv2.INTER_AREA)
        x0,y0=int(511+g.integers(-4,5)),int(170-h/2+g.integers(-3,4)); strength=g.uniform(.38,.72); im[y0:y0+h,x0:x0+w]*=1-strength*np.clip(ink,0,1); cell=w/600
        if damage and g.random()<.14:  # something covers a digit: a wire, a finger, shine
            k=g.integers(3); a,z=CELLS[k]; cx=x0+cell*(a+z)/2+g.uniform(-3,3); cy=y0+h/2+g.uniform(-5,5); m=np.zeros(im.shape,np.float32); kind=g.random()
            if kind<.4: t=g.uniform(-.6,.6); cv2.line(m,(int(cx-300*t),int(cy-300)),(int(cx+300*t),int(cy+300)),1,int(g.uniform(9,22))); v=g.uniform(150,250)
            elif kind<.7: cv2.ellipse(m,(int(cx),int(cy)),(int(g.uniform(12,60)),int(g.uniform(16,50))),g.uniform(0,180),0,360,1,-1); v=g.uniform(60,255)
            else: cv2.rectangle(m,(int(cx-9),int(cy-g.uniform(8,22))),(int(cx+9),int(cy+g.uniform(8,22))),1,-1); v=None
            m=cv2.GaussianBlur(m,(0,0),1.2); cover=np.array([m[y0+2:y0+h-2,int(x0+cell*a):int(x0+cell*z)].mean() for a,z in CELLS]); im=im*(1-m)+m*(v if v is not None else cv2.GaussianBlur(im,(0,0),25))
            target=[10 if c>.22 else d for c,d in zip(cover,target)]
            if cover.max()<=.22 and cover.max()>.08: return self.picture(g,None,length,blur,direction,hard,flip,damage)
        # place: the app cuts the body so that it fills the picture; the print is rolled up or down
        s=960/825*g.uniform(.93,1.07); roll=g.uniform(-75,75); ang=g.normal(0,1.6); upside=(g.random()<.12) if flip is None else flip
        M=cv2.getRotationMatrix2D((512,243),ang+(180 if upside else 0),s); M[:,2]+=[480-512+g.uniform(-22,22),256-243+roll]
        if hard and g.random()<.5:  # a line of light along the capacitor
            y=np.arange(H,dtype=np.float32)[:,None]; band=np.exp(-((y-g.uniform(60,440))/g.uniform(8,40))**2)*g.uniform(10,120); im=im+band*(1-.6*(1-ratio(np.clip(im,0,255))[0]))
        L=length or g.uniform(210,680); k=L/960; A=M.copy()*k; small=cv2.warpAffine(np.clip(im,0,255),A,(max(8,int(960*k)),max(8,int(H*k))),flags=cv2.INTER_AREA if k*s<1 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        b=blur if blur is not None else (0 if g.random()<.12 else g.uniform(0,.030*L)); t=direction if direction is not None else g.uniform(0,np.pi)
        if b>.6:
            r=int(np.ceil(b/2))+1; q=np.zeros((2*r*4+4,)*2,np.float32); c=q.shape[0]/2-.5; cv2.line(q,(int(round((c-np.cos(t)*b*2)*8)),int(round((c-np.sin(t)*b*2)*8))),(int(round((c+np.cos(t)*b*2)*8)),int(round((c+np.sin(t)*b*2)*8))),1,3,cv2.LINE_AA,3); q=cv2.resize(q,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); small=cv2.filter2D(small,-1,q/q.sum(),borderType=cv2.BORDER_REPLICATE)
        if g.random()<.7: small=cv2.GaussianBlur(small,(0,0),g.uniform(.3,1.15 if hard else .6))
        if g.random()<.35: small=small+(small-cv2.GaussianBlur(small,(0,0),1.2))*g.uniform(.3,1.4)
        hh,ww=small.shape; gx=np.linspace(-1,1,ww,dtype=np.float32)[None]; gy=np.linspace(-1,1,hh,dtype=np.float32)[:,None]
        small=small*(g.uniform(.45,1.12)+gx*g.uniform(-.12,.12)+gy*g.uniform(-.2,.2)); small=255*np.power(np.clip(small,0,255)/255,g.uniform(.8,1.25)); noise=g.uniform(0,7); small=small+cv2.GaussianBlur(g.normal(0,1,small.shape).astype(np.float32),(0,0),g.uniform(.3,.9))*noise*1.6
        small=np.clip(small,0,255).astype('B')
        if g.random()<.7: small=cv2.imdecode(cv2.imencode('.jpg',small,[1,int(g.integers(45,96))])[1],0)
        out=cv2.resize(small,(W,H),interpolation=cv2.INTER_CUBIC)
        P=np.array([[SPAN[0]/208,0,ZONE[0]-SPAN[0]/2],[0,SPAN[1]/64,ZONE[1]-SPAN[1]/2],[0,0,1]]); place=(np.vstack([M,[0,0,1]])@P)[:2]
        return out,place.astype(np.float32),(target if not upside else [10,10,10]),not upside
if __name__=='__main__':
    s=Synth(); g=np.random.default_rng(3); rows=[]; import time; t=time.time()
    for i in range(24):
        o,p,d,u=s.picture(g); v=cv2.cvtColor(o,8); c=cv2.transform(np.float32([[[0,0],[208,0],[208,64],[0,64]]]),p)[0]; cv2.polylines(v,[c.astype(int)],True,(0,0,255),3); cv2.putText(v,str(d),(10,60),0,1.8,(255,0,0),4)
        cut=cv2.warpAffine(o,p,(208,64),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); v[-128:,-416:]=cv2.cvtColor(cv2.resize(cut,(416,128)),8); rows.append(cv2.resize(v,(480,256)))
    print(len(s.bodies),'bodies',{k:len(v) for k,v in s.digits.items()},round((time.time()-t)/24*1000,1),'ms each'); cv2.imwrite('synth.jpg',np.vstack([np.hstack(rows[i:i+4]) for i in range(0,24,4)]))
