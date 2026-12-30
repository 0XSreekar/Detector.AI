"""Lifts the print off the real label photos and unrolls it for the 3D body."""
import sys,cv2,numpy as np,pathlib
H=pathlib.Path(__file__).resolve().parent; R=H.parents[1]; sys.path[:0]=[str(R/'backend'),str(R/'tests/verify'),str(R/'scripts')]
import vbelt
AX,AR=2400,1664   # along the body; around it, for 150 degrees
for n in ('2.00','2.25','2.50','3.15','4.00'):
    g=cv2.imread(str(R/f'samples/labels/{n}_belt.jpg'),0); _,_,hull=vbelt.body(g); x,y,w,h=cv2.boundingRect(hull)
    if n=='3.15': pass
    f=g.astype(np.float32); bg=cv2.GaussianBlur(cv2.morphologyEx(f,cv2.MORPH_CLOSE,np.ones((31,31))),(0,0),9)
    big=lambda a:cv2.resize(a,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    r=big(cv2.GaussianBlur(f,(0,0),.6))/big(bg); dark=np.percentile(r[(y+70)*3:(y+int(h*.8))*3,(x+90)*3:(x+w-60)*3],1.5)
    ink=np.clip(((1-r)/(1-dark)-.36)/.36,0,1); ink=ink*ink*(3-2*ink)
    th=np.linspace(-75,75,AR)*np.pi/180; sx=(x+np.linspace(0,1,AX)*w)*3; sy=(y+h/2+h/2*np.sin(th))*3
    mx,my=np.meshgrid(sx.astype(np.float32),sy.astype(np.float32)); t=cv2.remap(ink.astype(np.float32),mx,my,cv2.INTER_CUBIC)
    # only the print itself: no edges, dirt or wires
    m=(t>.25).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,61),np.uint8)); k,l,s,_=cv2.connectedComponentsWithStats(m)
    keep=np.zeros_like(m); a0,a1,b0,b1=int(.085*AX),int(.955*AX),int(.20*AR),int(.80*AR)
    for i in range(1,k):
        X,Y,W,Hh,A=s[i]
        if A>1500 and X>=a0 and X+W<=a1 and Y>=b0 and Y+Hh<=b1: keep|=(l==i).astype(np.uint8)
    t=np.clip(t,0,1)*cv2.dilate(keep,np.ones((9,9),np.uint8)); cv2.imwrite(str(H/f'a/ink_{n}.png'),(t*255).astype(np.uint8)); print(n,(x,y,w,h),round(float(dark),2),k,round(float(t.mean()),3))
# one sharp label for all, each with its own digits
S=(AX/900,AR/624); T=130*S[1]
box={'2.00':(462,180,628,240),'2.25':(470,400,644,452),'2.50':(428,788,594,838),'3.15':(463,1194,622,1246),'4.00':(428,1603,606,1655)}
row={n:i*370 for i,n in enumerate(box)}; im={n:cv2.imread(str(H/f'a/ink_{n}.png'),0) for n in box}
def cut(n):
    a,b,c,d=box[n]; b-=row[n]; d-=row[n]; X0,X1=int(a*S[0]),int(c*S[0]); Y0,Y1=int(b*S[1]+T),int(d*S[1]+T); p=im[n][Y0:Y1,X0:X1]; ys,xs=np.where(p>90)
    return p[ys.min():ys.max()+1,xs.min():xs.max()+1],(X0+xs.min(),Y0+ys.min(),X0+xs.max()+1,Y0+ys.max()+1)
_,(x0,y0,x1,y1)=cut('2.25')
for n in box:
    q=im['2.25'].copy()
    if n!='2.25':
        p,_=cut(n); q[y0-8:y1+8,x0-8:x1+8]=0; q[y0:y1,x0:x1]=cv2.resize(p,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(H/f'a/label_{n}.png'),q)
print('digits at',x0/AX,x1/AX,y0/AR,y1/AR)
