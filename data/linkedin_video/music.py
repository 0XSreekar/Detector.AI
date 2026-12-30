"""The film's own music and sounds, made from scratch (no samples, so nobody else has rights in it).
100 beats a minute: one bar is 2.4 s, and every cut of the film lies on a beat."""
import numpy as np,wave,sys
SR=48000;T=62.4;N=int(SR*T);rng=np.random.default_rng(7);BT=.6;BAR=2.4
hz=lambda m:440*2**((m-69)/12);tt=lambda d:np.arange(int(d*SR))/SR;noise=lambda n:rng.standard_normal(n)
names=('piano','pad','bass','drums','fx','boom');bus={k:np.zeros((N,2)) for k in names};send=np.zeros((N,2));duck=np.zeros(N)
def filt(x,lo=0,hi=0,o=2):
    f=np.fft.rfftfreq(len(x),1/SR)+1e-9;H=np.ones_like(f)
    if lo:H=H*(f/lo)**o/np.sqrt(1+(f/lo)**(2*o))
    if hi:H=H/np.sqrt(1+(f/hi)**(2*o))
    return np.fft.irfft(np.fft.rfft(x,axis=0)*(H[:,None] if x.ndim>1 else H),len(x),axis=0)
def put(b,at,s,g=1.,pan=0.,rev=0.):
    if s.ndim==1:a=(pan+1)*np.pi/4;s=np.stack([s*np.cos(a),s*np.sin(a)],1)*1.414
    i=int(round(at*SR));j=max(0,-i);i=max(0,i);k=min(len(s)-j,N-i)
    if k>0:
        bus[b][i:i+k]+=s[j:j+k]*g
        if rev:send[i:i+k]+=s[j:j+k]*g*rev
def fade(s,a=.002,r=.05):
    n=len(s);e=np.ones(n);A=max(1,int(a*SR));R_=max(1,int(r*SR));e[:A]=np.linspace(0,1,A)**.5;e[-R_:]*=np.linspace(1,0,R_)**1.5;return s*(e[:,None] if s.ndim>1 else e)
# ---- instruments
memo={}
def piano(m,v=.6,d=4.2):
    k=(m,round(v,2),d)
    if k in memo:return memo[k]
    f=hz(m);t=tt(d);o=np.zeros((len(t),2));B=.0003*(f/220)**.7;n=1
    while n<=18 and f*n<9500:
        fn=f*n*np.sqrt(1+B*n*n);a=np.exp(-(n-1)/(1.5+2.6*v))*(abs(np.sin(np.pi*n*.13))+.12);tau=3.0*(220/f)**.5/(1+.30*(n-1));e=.7*np.exp(-t/(tau*.33))+.3*np.exp(-t/(tau*1.3))
        for c,x in((0,-1),(1,1)):o[:,c]+=a*e*np.sin(2*np.pi*(fn+x*.09*n**.5)*t+rng.uniform(0,6.28)*(n>1))
        n+=1
    o*=(1-np.exp(-t/.0035))[:,None];h=filt(noise(len(t))*np.exp(-t/.010),180,1500);o+=(h*.5*v)[:,None];o=fade(o,.0005,.35);o/=np.abs(o).max()+1e-9;memo[k]=o*v;return memo[k]
def strings(notes,d,att=.6,rel=1.,hi=1500,lo=140):
    t=tt(d+rel);o=np.zeros((len(t),2))
    for m in notes:
        for v in range(7):
            f=hz(m+(v-3)*.045+rng.normal(0,.012));vib=.0022*np.sin(2*np.pi*(4.6+rng.uniform(0,.9))*t+rng.uniform(0,6.28))*np.minimum(1,t/1.2);p=np.cumsum(f*(1+vib))/SR+rng.uniform();s=2*(p%1)-1;q=rng.uniform(-.85,.85);o[:,0]+=s*np.sqrt((1-q)/2);o[:,1]+=s*np.sqrt((1+q)/2)
    o=filt(filt(o,lo,hi,2),0,hi*1.8,2);e=np.minimum(1,t/att)**1.4*np.minimum(1,np.maximum(0,(d+rel-t)/rel))**1.3;o*=e[:,None];return o/(np.abs(o).max()+1e-9)
def bass(m,d,v=1.):
    t=tt(d);f=hz(m);s=.62*np.sin(2*np.pi*f*t)+.62*np.sin(4*np.pi*f*t+.4)*np.exp(-t*1.2)+.42*np.sin(6*np.pi*f*t)*np.exp(-t*2.5)+.24*np.sin(8*np.pi*f*t)*np.exp(-t*4)+.10*np.sin(12*np.pi*f*t)*np.exp(-t*7);return fade(np.tanh(1.5*s*np.exp(-t*.9/d))*.7,.005,.06)*v
def kick(v=1.):
    t=tt(.42);s=np.sin(2*np.pi*(47*t+(128-47)/34*(1-np.exp(-34*t))))*np.exp(-t/.15);s+=filt(noise(len(t))*np.exp(-t/.0022),1200,7000)*.5;return fade(np.tanh(1.8*s)*.8,.0005,.08)*v
def clap(v=1.):
    t=tt(.5);e=sum(np.where(t>=d,np.exp(-np.maximum(0,t-d)/.0045),0)*.7 for d in(0,.010,.021))+np.where(t>=.029,np.exp(-np.maximum(0,t-.029)/.095),0)*.55;s=np.stack([filt(noise(len(t)),850,5200),filt(noise(len(t)),850,5200)],1)*e[:,None];s=.6*s+.4*s.mean(1)[:,None];return s/np.abs(s).max()*v
def hat(v=1.,d=.026):
    t=tt(d*7);s=filt(noise(len(t)),7800,15000,3)*np.exp(-t/d);return s/np.abs(s).max()*v
def boom(d=2.6,f0=78,f1=33,v=1.):
    t=tt(d);s=np.sin(2*np.pi*(f1*t+(f0-f1)/9*(1-np.exp(-9*t))))*np.exp(-t/(d*.32));s=np.tanh(2.6*s)*.8;s=filt(s,38,0,1)+.35*filt(s,95,400);n=filt(noise(len(t)),40,420)*np.exp(-t/.28);return fade(s+.5*n/np.abs(n).max()*.6,.001,.4)*v
def crash(d=3.,v=1.):
    t=tt(d);s=np.stack([filt(noise(len(t)),2600,13000) for _ in(0,1)],1)*(.7*np.exp(-t/.16)+.3*np.exp(-t/.9))[:,None];return fade(s/np.abs(s).max(),.001,.5)*v
def svf(x,fc,q):
    lp=bp=0.;o=np.empty(len(x));F=2*np.sin(np.pi*np.minimum(fc,SR/7)/SR);x=x.tolist();F=F.tolist()
    for i in range(len(x)):
        lp+=F[i]*bp;hp=x[i]-lp-q*bp;bp+=F[i]*hp;o[i]=bp
    return o
def whoosh(d,f0,f1,f2,peak=.5,v=1.,q=.55):
    t=tt(d);x=t/d;fc=np.where(x<peak,f0*(f1/f0)**(x/peak),f1*(f2/f1)**((x-peak)/(1-peak)));e=np.where(x<peak,(x/peak)**2.2,((1-x)/(1-peak))**1.6);L=svf(noise(len(t)),fc,q)*e;R=svf(noise(len(t)),fc*1.04,q)*e;p=x*1.2-.6;s=np.stack([L*(1-p*.6),R*(1+p*.6)],1);return s/np.abs(s).max()*v
def riser(d,v=1.):
    t=tt(d);x=t/d;n=np.stack([svf(noise(len(t)),260*(9000/260)**(x**1.3),.45) for _ in(0,1)],1);n/=np.abs(n).max();p=np.cumsum(hz(45)*2**(x**2*2))/SR;s=sum(2*((p*r)%1)-1 for r in(1,1.006,.994,2.003));s=filt(s,200,2600);s/=np.abs(s).max();return fade((n*.75+s[:,None]*.32)*(x**2.4)[:,None],.01,.012)*v
def shutter(v=1.):
    t=tt(.30);c=lambda at,lo,hi,tau,g:np.where(t>=at,np.exp(-np.maximum(0,t-at)/tau),0)*filt(noise(len(t)),lo,hi)*g
    s=c(0,1500,6500,.0035,1.)+c(.006,3000,9000,.002,.7)+c(.070,1100,5200,.006,.9)+c(.078,2500,8000,.003,.6)+.35*np.sin(2*np.pi*170*t)*np.exp(-t/.02)+.25*np.where(t>.07,np.sin(2*np.pi*140*t)*np.exp(-np.maximum(0,t-.07)/.025),0);return s/np.abs(s).max()*v
def lamp(v=1.):
    t=tt(.9);s=.9*np.sin(2*np.pi*(62*t+2.2*(1-np.exp(-t*40))))*np.exp(-t/.10)+filt(noise(len(t))*np.exp(-t/.004),900,6000)*1.6+filt(noise(len(t))*np.exp(-t/.05),120,700)*.7;hum=sum(np.sin(2*np.pi*100*k*t)/k for k in(1,2,3,5))*np.exp(-t/.22)*.05;s=s+hum;return fade(s/np.abs(s).max(),.0005,.2)*v
def tock(f=820,v=1.):
    t=tt(.22);s=np.sin(2*np.pi*f*t)*np.exp(-t/.020)+.5*np.sin(2*np.pi*f*2.41*t)*np.exp(-t/.010)+.7*np.sin(2*np.pi*(150*t+1.2*(1-np.exp(-t*70))))*np.exp(-t/.035)+filt(noise(len(t))*np.exp(-t/.0018),1500,7000)*1.1;return s/np.abs(s).max()*v
def tick(f,v=1.):
    t=tt(.05);s=filt(noise(len(t))*np.exp(-t/.0016),f*.7,f*1.5)+.35*np.sin(2*np.pi*f*t)*np.exp(-t/.004);return s/np.abs(s).max()*v
def bell(m,v=1.,d=1.8):
    t=tt(d);f=hz(m);s=np.sin(2*np.pi*f*t+1.4*np.exp(-t/.10)*np.sin(2*np.pi*3.5*f*t))*np.exp(-t/(d*.25))+.25*np.sin(2*np.pi*f*2.01*t)*np.exp(-t/(d*.12));return fade(s,.001,.2)*v/1.25
def blip(at,v=.2,lo=88,hi=93):
    for k,g in((0,1),(1,.34),(2,.12)):put('fx',at+k*.15,bell(lo,v*g,.5),1,(-.5,.5,-.2)[k],.25);put('fx',at+.045+k*.15,bell(hi,v*g,.6),1,(.4,-.4,.3)[k],.25)
def alarm(v=1.):
    d=2.1;t=tt(d);o=np.zeros((len(t),2))
    for m in(28,40,46,52,53):
        for x in(-.09,.08):
            f=hz(m+x);p=f*t+rng.uniform();s=2*(p%1)-1;q=rng.uniform(-.6,.6);o[:,0]+=s*(1-q);o[:,1]+=s*(1+q)
    a=filt(o,50,420);b=filt(o,50,3200);k=np.exp(-t/.16)[:,None];o=(b*k+a*(1-k));o=np.tanh(2.2*o/np.abs(o).max());return fade(o*np.exp(-t/.75)[:,None],.002,.4)*v
K=lambda at,v=1.:(put('drums',at,kick(),.92*v),hits.append((at,v)));hits=[]
C=lambda at,v=1.:put('drums',at,clap(),.40*v,0,.30)
Hh=lambda at,v=1.,d=.026,pan=.25:put('drums',at,hat(1,d),.105*v,pan,.05)
P=lambda at,m,v=.55,d=4.2,g=.30,rev=.42:put('piano',at,piano(m,v,d),g,(m-70)/60,rev)
A9=dict(p=[57,60,64,67,71],a=[69,72,76,79,83],b=33);F9=dict(p=[53,57,60,64,67],a=[65,69,72,76,79],b=29);C9=dict(p=[55,60,62,64,67],a=[67,72,74,76,79],b=36);G6=dict(p=[55,59,62,64,69],a=[67,71,74,76,81],b=31);D9=dict(p=[53,57,60,62,64],a=[65,69,72,74,76],b=38);E7=dict(p=[52,56,59,62,64],a=[64,68,71,74,76],b=28)
pad=lambda at,c,d,g=.11,hi=1500,att=.5:put('pad',at,strings(c['p'],d,att,1.1,hi),g,0,.35)
def arp(at,c,n=8,v=.42,step=.3,pat=(0,2,4,3,1,3,4,2),oct=0):
    for i in range(n):P(at+i*step,c['a'][pat[i%8]]+oct,v*(1.12 if i%4==0 else .86)*rng.uniform(.94,1.05),2.2,.25,.38)
def low(at,c,pat,v=1.):
    for b,d,o in pat:put('bass',at+b*BT,bass(c['b']+o,d*BT*.96),.44*v)
def groove(at,v=1.,claps=(1,3),kicks=(0,1.5,2),h16=False,end=4):
    for k in kicks:K(at+k*BT,v)
    for k in claps:C(at+k*BT,v)
    for i in range(int(end*2)):Hh(at+i*.3,(.55 if i%2==0 else 1.)*v,.05 if i%4==3 else .024)
    if h16:
        for i in range(int(end*2)):Hh(at+i*.3+.15,.42*v,.016,-.3)
# ==== 0-4.8 the label in the dark
t=tt(5.4);dr=sum(np.sin(2*np.pi*hz(33)*k*t+k)*g for k,g in((1,.55),(2,.5),(3,.28),(4,.12),(5,.05)))*np.minimum(1,t/2)*np.minimum(1,(5.4-t)/.8);put('pad',0,fade(dr,.01,.3),.066,0,.2)
put('pad',.2,strings([57,64],4.4,2.2,1.,900),.045,0,.5)
for i in range(16):put('fx',i*.3,tick(4200 if i%2 else 3300,.5),.10+.05*i/16,(-1)**i*.35,.10)
for at,m in((.6,69),(1.2,72),(1.8,76)):P(at,m,.50,4.5,.40,.7);P(at,m-12,.30,4.5,.22,.6)
for at,m,v in((3.0,71,.45),(3.6,70,.52),(4.2,69,.44)):P(at,m,v,4,.40,.7);P(at,m-12,.28,4,.20,.6)
# ==== 4.8-8.4 five lamps, one after the other
for i,m in enumerate((57,60,64,67,71)):at=4.8+i*.6;put('fx',at,lamp(),.50,(i-2)*.28,.40);P(at,m,.62,4,.36,.5);P(at,m+12,.44,4,.24,.5);put('bass',at,bass((33,33,29,29,31)[i],.56),.26)
for i in range(12):put('fx',4.8+i*.3,tick(4200 if i%2 else 3300,.5),.15,(-1)**i*.35,.10)
put('pad',5.4,strings(A9['p'],3.6,2.6,.25,1700),.12,0,.4);put('fx',7.2,riser(2.25),.42,0,.12);P(7.8,74,.5,3,.3,.5)
for i in range(8):put('fx',7.2+i*.15,tick(5200,.5),.06+.012*i,(-1)**i*.5,.05)
# ==== 8.4-9.45 the digits flip
for i in range(7):put('fx',8.4+i*.15,tock(620*2**(i*2/12)),.40+.03*i,(-1)**i*.45,.18);put('fx',8.4+i*.15,shutter(),.20,(-1)**i*.3,.08)
for i in range(7):put('drums',8.4+i*.15,clap(),.07+.035*i,0,.2)
# ==== 9.6 the title
put('boom',9.6,boom(3.2),.95,0,.30);put('fx',9.6,crash(3.4),.24,0,.45);put('fx',9.6,whoosh(1.2,300,2600,240,.28),.42,0,.30)
for m in(45,52,57,64,71,76):P(9.6,m,.72,5,.24,.55)
bars=[(4,A9),(5,F9)]
for b,c in bars:pad(b*BAR,c,BAR,.13);low(b*BAR,c,((0,1.4,0),(1.5,.45,0),(2,1.4,0),(3.5,.45,12)));arp(b*BAR,c,8,.44);groove(b*BAR,.92,claps=(2,),kicks=(0,1.5) if b==4 else (0,1.5,3.5))
for at,m in((0,76),(1.5,79),(2,74),(4,76),(5.5,72),(6,74),(7,71)):P(9.6+at*BT,m+0,.62,3.5,.30,.5)
put('fx',13.5,whoosh(.9,200,3200,3000,.98),.22,0,.2)
# ==== 14.4-21.6 the belt: claps fall where a label is read
for b,c in((6,A9),(7,C9),(8,G6)):
    at=b*BAR;pad(at,c,BAR,.12,1700);low(at,c,((0,.9,0),(1,.45,12),(1.5,.45,0),(2,.9,0),(3,.45,12),(3.5,.45,7)));groove(at,1.,h16=True,kicks=(0,1.5,2,3.5) if b==8 else (0,1.5,2));arp(at,c,8,.38,.3,(0,2,3,4,2,3,1,4))
for i in range(6):at=14.4+.6+1.2*i;blip(at,.19,(88,86,91,88,93,91)[i],(93,91,96,93,98,95)[i]);put('fx',at-.34,whoosh(.68,500,2400,500,.5),.10,0,.1)
for at,m in((0,81),(1,79),(2,76),(4,79),(5,76),(6,74),(8,74),(9,71),(10,74),(11,76)):P(14.4+at*BT,m,.50,2.6,.26,.45)
# ==== 21.6 the real picture
put('fx',21.6,shutter(),.62,0,.30);put('boom',21.6,boom(2.2,70,38),.42,0,.25)
for m in(41,53,60,64,67,72):P(21.6,m,.56,4.5,.24,.6)
pad(21.6,F9,BAR,.10,1100);arp(22.2,F9,6,.34);blip(22.65,.16);put('fx',22.8,riser(1.2),.16,0,.2)
# ==== 24-31.2 fifty fall into the box
drop=lambda i:i*.3 if i<4 else 1.2+(i-4)*.15 if i<12 else 2.4+(i-12)*.075
scale=[45,48,50,52,55,57,60,62,64,67,69,72,74,76,79,81]
for i in range(50):
    big=i<12;k=min(15,int(i/50*16));put('fx',24+drop(i),tock(hz(scale[k]+24)*.5+260,1),(.46 if big else .25)+.10*i/50,((i*7)%11-5)/7,.16 if big else .10)
    if big or i%2==0:P(24+drop(i),scale[k]+12,.40 if big else .30,1.6,.24 if big else .17,.3)
for b,c in((10,D9),(11,F9),(12,E7)):
    at=b*BAR;pad(at,c,BAR,(.09,.12,.15)[b-10],(900,1400,2100)[b-10])
    if b==10:low(at,c,((0,1.9,0),(2,1.9,0)));[K(at+k*BT,.8) for k in(0,2)]
    if b==11:low(at,c,tuple((k/2,.42,12 if k%4==3 else 0) for k in range(8)));[K(at+k*BT,.85) for k in range(4)];[Hh(at+k*.15,.3+.5*(k%2)) for k in range(16)]
    if b==12:low(at,c,((0,2,0),(2,1.9,0)));K(at,1.);put('boom',at,boom(2.4,70,34),.5,0,.3);[P(at,m,.6,4,.24,.5) for m in(40,52,59,62,68,71)]
put('fx',29.4,crash(2.4),.10,0,.4);put('fx',29.4,riser(1.75),.42,0,.15)
for i in range(8):put('drums',30.0+i*.15,clap(),.05+.028*i,0,.15)
# ==== 31.2 the real box
put('fx',31.2,shutter(),.62,0,.3);put('boom',31.2,boom(2.8),.80,0,.3);put('fx',31.2,crash(2.8),.17,0,.4)
for m in(45,57,60,64,71,76):P(31.2,m,.68,4.5,.24,.55)
pad(31.2,A9,BAR,.13,1900);low(31.2,A9,((0,2.6,0),(3,.9,0)));K(31.2,1.)
for i in range(16):put('fx',31.3+i*.042,bell([69,72,74,76,79,81,84,86,88,91,93,96,98,100,103,105][i],1,.6),.055,(i/7.5-1)*.7,.35)
put('fx',31.95,bell(88,1,2.2),.20,0,.5);put('fx',31.95,bell(95,1,1.8),.12,.3,.5)
# ==== 33.6-38.4 the sticker
put('fx',33.6,shutter(),.60,0,.3)
for b,c in((14,F9),(15,G6)):at=b*BAR;pad(at,c,BAR,.12);low(at,c,((0,1.4,0),(1.5,.45,0),(2,1.4,0),(3.5,.45,12)));groove(at,.86);arp(at,c,8,.40)
blip(34.8+.12,.19);blip(36.0+.12,.19,91,95)
for at,m in((0,77),(1.5,76),(2,72),(4,74),(5.5,76),(6,79)):P(33.6+at*BT,m,.54,3.,.28,.5)
put('fx',37.5,whoosh(.95,200,3000,2600,.97),.22,0,.2)
# ==== 38.4-45.6 the screen, and the red alert on the bar
at=38.4;pad(at,A9,BAR,.13,1800);low(at,A9,((0,.9,0),(1,.45,12),(1.5,.45,0),(2,.9,0),(3,.45,12)));groove(at,1.,h16=True,kicks=(0,1.5,2));arp(at,A9,8,.40);put('boom',38.4,boom(1.8,70,40),.35,0,.2);put('fx',39.9,riser(.88),.26,0,.1)
put('fx',40.8,alarm(),.62,0,.35);put('boom',40.8,boom(3.,84,31),.95,0,.3);K(40.8,1.)
for k,g in((1.2,.50),(1.8,.30)):put('fx',40.8+k,alarm(),.62*g*.6,0,.4)
put('pad',40.8,strings([40,46,52,58],2.2,.2,.5,900),.08,0,.4);low(40.8,E7,((0,3.8,0),))
at=43.2;pad(at,F9,BAR,.13,1700);low(at,F9,((0,.9,0),(1,.45,12),(1.5,.45,0),(2,.9,0),(3,.45,12)));groove(at,.95,h16=True,kicks=(0,1.5,2),end=3.5);arp(at,F9,8,.40)
for i in range(4):put('drums',45.0+i*.15,clap(),.14+.06*i,0,.2)
# ==== 45.6-50.4 three hundred and sixty lights
put('boom',45.6,boom(2.6,72,36),.62,0,.3);gl=[57,60,64,67,69,72,74,76,79,81,84,86,88,91,93,96,98,100,103,105,108,110]
for i,m in enumerate(gl):put('fx',45.75+i*.075,bell(m,1,1.1),.075*(1-.35*i/22),np.sin(i*1.3)*.8,.55)
for b,c in((19,F9),(20,C9)):pad(b*BAR,c,BAR,.13,2000);low(b*BAR,c,((0,1.9,0),(2,1.9,0)));arp(b*BAR,c,8,.36,.3,(0,2,4,3,1,3,4,2),12 if b==20 else 0)
for at,ms in((46.8,(53,60,65,69,72,76)),(48.0,(48,55,60,64,67,74)),(49.2,(48,55,64,67,72,79))):[P(at,m,.64,4.,.24,.55) for m in ms];put('boom',at,boom(1.5,66,42),.34,0,.25);K(at,.7)
for i in range(16):Hh(45.6+i*.3,.55 if i%2 else .3)
# ==== 50.4-55.2 pass, stop, ask
for i,(at,ms,bs) in enumerate(((50.4,(60,64,67,72,76,84),36),(51.6,(40,46,52,58,64),28),(52.8,(53,60,62,67,69,79),29))):
    put('fx',at,lamp(),.72,(i-1)*.45,.45);put('boom',at,boom(2.2,74,38),.60,0,.3);[P(at,m,.68,4.2,.26,.6) for m in ms];put('bass',at,bass(bs,1.15 if i<2 else 2.3),.40);K(at,.9)
put('fx',50.45,bell(84,1,2),.16,-.4,.5);put('fx',50.55,bell(91,1,2),.11,-.3,.5);put('fx',51.6,alarm(),.17,0,.4);put('fx',52.85,bell(86,1,2),.12,.4,.5)
pad(50.4,C9,1.2,.12,2000,.1);put('pad',51.6,strings([52,58,64],1.1,.1,.5,1100),.09,0,.4);pad(52.8,F9,2.3,.12,1700,.2);put('fx',53.9,riser(1.28),.24,0,.2);P(54.0,74,.5,3,.3,.5);P(54.6,76,.55,3,.3,.5)
# ==== 55.2-57.6 all of it once more, a cut on every eighth
put('fx',55.2,riser(2.32),.52,0,.15);pad(55.2,F9,1.2,.13,1900,.1);pad(56.4,G6,1.2,.15,2300,.1);low(55.2,F9,tuple((k/2,.45,12 if k%2 else 0) for k in range(4)));low(56.4,G6,tuple((k/2,.45,12 if k%2 else 0) for k in range(4)))
for i,m in enumerate((69,72,76,77,79,83,86,88)):
    at=55.2+i*.3;put('fx',at,shutter(),.26,(-1)**i*.4,.12);put('fx',at,tock(560*2**(i*1.5/12)),.42,(-1)**i*.4,.18);P(at,m,.58,2.2,.30,.45);P(at,m-12,.45,2.2,.22,.4);put('drums',at,clap(),.10+.035*i,0,.22)
for i in range(4):K(55.2+i*.6,.95)
for i in range(16):Hh(55.2+i*.15,.45+.03*i,.018,(-1)**i*.3)
for i in range(4):put('drums',57.0+i*.15+.075,clap(),.12+.04*i,0,.2)
# ==== 57.6-62.4 the end
put('boom',57.6,boom(3.2),.95,0,.3);put('fx',57.6,crash(3.4),.22,0,.45);K(57.6,1.)
for m in(36,48,55,64,67,74,79):P(57.6,m,.72,5,.24,.6)
pad(57.6,C9,BAR,.15,1900,.12);low(57.6,C9,((0,1.4,0),(1.5,.45,0),(2,1.4,0),(3.5,.45,7)));arp(57.6,C9,8,.44);C(57.6+1.2,.8);K(57.6+.9,.7);[Hh(57.6+k*.3,.6 if k%2 else .35) for k in range(8)]
for at,m in((0,79),(1.5,84),(2,83),(3,79)):P(57.6+at*BT,m,.60,3.5,.30,.55)
for m in(36,48,55,60,64,67,74,76):P(60.0,m,.66,5,.25,.65)
pad(60.0,C9,2.3,.14,1500,.15);put('bass',60.0,bass(36,2.3),.40);put('boom',60.0,boom(2.4,70,36),.55,0,.3);K(60.,.8);put('fx',60.05,bell(84,1,2.4),.10,.3,.6);put('fx',60.35,bell(91,1,2.2),.07,-.3,.6)
# ---- room
d=2.8;t=tt(d);ir=np.zeros((len(t),2))
for lo,hi,rt,g in((60,250,2.0,.7),(250,1200,2.5,1.),(1200,4000,1.9,.75),(4000,11000,1.0,.40)):
    for c in(0,1):ir[:,c]+=filt(noise(len(t)),lo,hi)*np.exp(-6.91*t/rt)*g
ir*=np.minimum(1,t/.012)[:,None];ir/=np.sqrt((ir**2).sum(0));ir=np.vstack([np.zeros((int(.022*SR),2)),ir])
send=filt(send,170,8500);M=1<<int(np.ceil(np.log2(N+len(ir))));wet=np.stack([np.fft.irfft(np.fft.rfft(send[:,c],M)*np.fft.rfft(ir[:,c],M),M)[:N] for c in(0,1)],1)
# ---- the kick makes room for itself
tm=np.arange(N)/SR
for at,v in hits:i=int(at*SR);k=min(N-i,int(.5*SR));e=np.exp(-np.arange(k)/SR/.13)*v;duck[i:i+k]=np.maximum(duck[i:i+k],e)
bus['pad']*=(1-.55*duck)[:,None];bus['bass']*=(1-.62*duck)[:,None];wet*=(1-.25*duck)[:,None]
G=dict(piano=1.75,pad=2.3,bass=.74,drums=.72,fx=1.05,boom=.60)
mix=sum(bus[k]*G[k] for k in names)+wet*.95
gate=np.ones(N)
for x,y in((9.45,9.6),(57.53,57.6)):a,b=int(x*SR),int(y*SR);k=int(.012*SR);gate[a:b]=.04;gate[a-k:a]=np.linspace(1,.04,k);gate[b-int(.002*SR):b]=1
mix*=gate[:,None]
# gentle tone: less rumble, more air
fr=np.fft.rfftfreq(N,1/SR)+1e-9;eq=10**((-2.5/(1+(fr/62)**4)+3.2/(1+(4200/fr)**2)+1.2*np.exp(-(np.log2(fr/2300)/.9)**2))/20);mix=np.fft.irfft(np.fft.rfft(mix,axis=0)*eq[:,None],N,axis=0)
mix=filt(mix,30,0,2);mix*=np.where(tm>61.0,np.maximum(0,1-(tm-61.0)/1.35)**1.5,1)[:,None]
if __name__=='__main__':
    for k in names:print(k,'rms %.3f peak %.2f'%(np.sqrt((bus[k]**2).mean())*G[k],np.abs(bus[k]).max()*G[k]))
    print('wet rms %.3f'%np.sqrt((wet**2).mean()),'mix peak %.2f'%np.abs(mix).max())
    x=mix/np.percentile(np.abs(mix),99.93);x=np.tanh(x*.92)/np.tanh(1.6);x=x/np.abs(x).max()*.94
    w=wave.open('music.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((x*32767).astype('<i2').tobytes());print('done %.2f s'%(len(x)/SR))
