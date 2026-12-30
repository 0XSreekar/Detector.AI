"""Real tops against shine and plain discs in a hole: does the filter behind the new model still help, or only hurt?"""
import sys; sys.argv=['x',sys.argv[1],'0','1']
exec(open('cnt2.py').read().split('bad=[]')[0])
from capqc.trained_lids import _mark
def shine(im,x,y,r,g):
    q=np.zeros(im.shape[:2],np.float32); s=r*g.uniform(.45,.8); yy,xx=np.mgrid[:im.shape[0],:im.shape[1]]; k=np.exp(-((xx-x)**2+(yy-y)**2)/(2*s*s))*g.uniform(150,255); return np.clip(im+k[...,None],0,255).astype('B')
def disc(im,x,y,r,g):
    im=im.copy(); v=g.uniform(185,235); cv2.circle(im,(round(x),round(y)),round(r*g.uniform(.75,1.)),(v,v,v),-1,cv2.LINE_AA)
    if g.random()<.4: a=g.uniform(0,6.28); c=[(230,230,228),(200,92,38),(34,32,32)][g.integers(3)]; cv2.line(im,(int(x-r*np.cos(a)*1.3),int(y-r*np.sin(a)*1.3)),(int(x+r*np.cos(a)*1.3),int(y+r*np.sin(a)*1.3)),c,8,cv2.LINE_AA)
    return im
g=np.random.default_rng(4); good=[]; fake=[]; names=[]
for i in range(int(40)):
    kind=list(KINDS)[i%len(KINDS)]; j=int(g.integers(50)); im=R2.box(g,kind,{j}); x,y,r=P=R2.P[j]; mode='shine' if i%2 else 'disc'; im=(shine if i%2 else disc)(im,x,y,r,g)
    # find the changed place in the picture with a second picture where it is marked
    st=g.bit_generator.state; f=view(im,g); g.bit_generator.state=st; mk=np.zeros_like(im); cv2.circle(mk,(round(x),round(y)),14,(255,255,255),-1); h=cv2.cvtColor(view(mk,g),6); X,Y=cv2.minMaxLoc(cv2.GaussianBlur(h,(0,0),9))[3]
    L=[d for d in T._model.detect(f) if d[0]=='lid']; gray=cv2.cvtColor(f,6); mm=[_mark(gray,*d[1:4]) for d in L]; med=float(np.median(mm))
    for d,m in zip(L,mm):
        near=np.hypot(d[1]-X,d[2]-Y)<.6*d[3]; (fake if near else good).append((m,med,d[4],kind,mode)) 
    names.append(any(np.hypot(d[1]-X,d[2]-Y)<.6*d[3] for d in L))
print('the model itself takes shine or a plain disc for a top:',sum(names),'of',len(names),'| shine',sum(names[1::2]),'disc',sum(names[0::2]))
print('real tops',len(good),'dropped today',sum(m>=max(.53,1.4*q) for m,q,*_ in good),{k:sum(m>=max(.53,1.4*q) for m,q,c,kk,_ in good if kk==k) for k in KINDS})
for a,b in((.53,1.4),(.65,1.6),(.75,1.8),(.8,2.),(.85,2.2),(.9,9)): print('limit',a,b,'real dropped',sum(m>=max(a,b*q) for m,q,*_ in good),'fake left',sum(m<max(a,b*q) for m,q,*_ in fake),'of',len(fake))
print('fakes',[(round(m,2),round(q,2),round(c,2),k,s) for m,q,c,k,s in fake][:24])
