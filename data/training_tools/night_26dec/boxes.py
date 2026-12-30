"""Full boxes with any wire colour: the real photo without its wires, then new wires drawn from each top."""
import sys,cv2,numpy as np,os
sys.path[:0]=['./real']
from truth import TRUTH,R
P=np.array(TRUTH['box_full_50.jpg'],float); HERE=os.path.dirname(os.path.abspath(__file__))
def bare():
    """The photo with all wires painted out. Tops are filled from their own clean parts, so they stay round and shaded."""
    f=f'{HERE}/bare.png'
    if os.path.exists(f): return cv2.imread(f)
    im=cv2.imread(R+'box_full_50.jpg'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(im,6); H,S,V=cv2.split(hsv); out=im.copy(); lids=np.zeros(g.shape,'B')
    for x,y,r in P: cv2.circle(lids,(round(x),round(y)),round(r*.99),255,-1)
    big=cv2.morphologyEx(cv2.medianBlur(g,5),cv2.MORPH_CLOSE,np.ones((31,31),'B')); m=((S>42)|(g.astype(int)<big.astype(int)-34)).astype('B')*255; m[lids==0]=0; m=cv2.dilate(m,np.ones((5,5),'B')); m[lids==0]=0
    out=cv2.inpaint(out,m,7,cv2.INPAINT_TELEA)
    for x,y,r in P:  # smooth the filled part, keep the light of this top
        a=int(r)+3; X,Y=int(round(x)),int(round(y)); y0,y1,x0,x1=max(0,Y-a),Y+a,max(0,X-a),X+a; t=out[y0:y1,x0:x1].astype(np.float32); q=m[y0:y1,x0:x1]; k=cv2.GaussianBlur((q>0).astype(np.float32),(0,0),1.6)[...,None]; out[y0:y1,x0:x1]=(t*(1-k)+cv2.GaussianBlur(cv2.medianBlur(out[y0:y1,x0:x1],9),(0,0),4)*k).astype('B')
    card=cv2.morphologyEx(cv2.inRange(hsv,(6,35,60),(26,150,240)),cv2.MORPH_CLOSE,np.ones((31,31),'B')); card[cv2.dilate(lids,np.ones((9,9),'B'))>0]=0
    thin=(((cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,np.ones((19,19),'B'))>28)|(cv2.inRange(hsv,(15,125,90),(38,255,255))>0)|(cv2.inRange(hsv,(0,60,60),(14,255,255))>0))&(card>0)).astype('B')*255
    out=cv2.inpaint(out,cv2.dilate(thin,np.ones((7,7),'B')),5,cv2.INPAINT_TELEA)
    gap=((lids==0)&(card==0)&((cv2.inRange(hsv,(15,110,90),(38,255,255))>0))).astype('B')*255; out=cv2.inpaint(out,cv2.dilate(gap,np.ones((5,5),'B')),5,cv2.INPAINT_TELEA); cv2.imwrite(f,out); return out
KINDS={'white':[(228,230,232)],'blue':[(200,92,38)],'white and blue':[(228,230,232),(200,92,38)],'yellow and black':[(38,200,240),(34,32,32)],'grey':[(178,180,182)],'black':[(36,34,34)],'red and black':[(40,40,200),(34,32,32)],'cream':[(200,222,235)]}
def draw(im,g,kind=None,skip=(),scale=1.):
    """Two wires from two holes in each top. Returns the picture. `skip`: tops without wires (taken out)."""
    kind=kind or list(KINDS)[g.integers(len(KINDS))]; cols=KINDS[kind]; im=im.astype(np.float32); h,w=im.shape[:2]; order=g.permutation(len(P)); shade=np.ones((h,w),np.float32); T=max(2,2.0*g.uniform(3.0,4.6)*scale)
    lie=g.uniform(-.4,1.2)
    for i in order:
        if i in skip: continue
        x,y,r=P[i]*scale; a=g.uniform(0,np.pi)
        for s in(1,-1):
            hole=np.array([x+np.cos(a)*r*.3*s,y+np.sin(a)*r*.3*s]); way=np.arctan2(y-h/2,x-w/2)*max(0,lie)+g.uniform(-1.6,1.6) if g.random()<.7 else g.uniform(0,2*np.pi); L=r*g.uniform(1.2,4.6); c1=hole+np.array([np.cos(way+g.uniform(-1,1)),np.sin(way+g.uniform(-1,1))])*L*.4; c2=hole+np.array([np.cos(way),np.sin(way)])*L*.75+g.normal(0,L*.13,2); e=hole+np.array([np.cos(way+g.uniform(-.5,.5)),np.sin(way+g.uniform(-.5,.5))])*L
            t=np.linspace(0,1,26)[:,None]; c=((1-t)**3*hole+3*(1-t)**2*t*c1+3*(1-t)*t*t*c2+t**3*e); col=np.array(cols[(0 if s==1 else -1)],np.float32)*g.uniform(.86,1.04); pts=(c*8).round().astype(np.int32)[None]
            cv2.circle(im,tuple((hole*8).round().astype(int).tolist()),int(T*.62*8),(70,70,72),-1,cv2.LINE_AA,3)
            sh=np.zeros((h,w),np.float32); x0,y0=np.maximum(c.min(0)-16*scale-T,0).astype(int); x1,y1=(c.max(0)+16*scale+T).astype(int); 
            if x1<=x0+2 or y1<=y0+2 or x0>=w or y0>=h: continue
            off=np.array([g.uniform(1,5),g.uniform(2,7)])*scale; cv2.polylines(sh,((c+off)*8).round().astype(np.int32)[None],False,1,max(1,int(T)),cv2.LINE_AA,3); z=sh[y0:y1,x0:x1]; z=cv2.GaussianBlur(z,(0,0),max(.6,2.2*scale)); im[y0:y1,x0:x1]*=(1-.3*z[...,None])
            for wd,f in((T,.66),(T*.72,.88),(T*.36,1.06)): cv2.polylines(im,pts,False,tuple(float(v) for v in np.clip(col*f,0,255)),max(1,int(round(wd))),cv2.LINE_AA,3)
            if g.random()<.6: q=(c[-3:]*8).round().astype(np.int32)[None]; cv2.polylines(im,q,False,(70.,100.,165.),max(1,int(T*.5)),cv2.LINE_AA,3)
    return np.clip(im,0,255).astype('B')
if __name__=='__main__':
    b=bare(); g=np.random.default_rng(2); v=[b,draw(b,g,'white'),draw(b,g,'blue'),draw(b,g,'yellow and black')]; cv2.imwrite(f'{HERE}/boxes.jpg',np.hstack([cv2.resize(q,None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA) for q in v]))
