"""Both counters on the same picture copies. python compare.py <model.pt> <imgsz> <first> <last> [full|all]"""
import sys,collections,random,time
S='./real/'
argv=sys.argv; sys.argv=['x','backend/capqc','real','0','0']
src=open(S+'judge.py').read().split('C=collections.defaultdict')[0]; exec(src)
sys.path.insert(0,'.'); from fuse import Fused
class Once:
    """Five equal frames need one look."""
    def __init__(s,d): s.d=d; s.names=d.names; s.k=None
    def detect(s,im):
        if s.k is not im: s.k,s.r=im,s.d.detect(im)
        return s.r
conf=float(argv[6]) if len(argv)>6 else .4
D={'now':Once(CircleLidDetector()),**{m:Once(Fused(m)) for m in ('both',)}}
def go(d,im,sample=None):
    c=LidCounter(cfg,d,sample=sample); r=None
    for f in range(5): r=c.update(Frame(im,f,f/30)) or r
    return (r.status.value,r.count) if r else ('NONE',0)
C={k:collections.defaultdict(collections.Counter) for k in D}; bad=[]; T=collections.Counter()
full,five=cv2.imread(R+'box_full_50.jpg'),cv2.imread(R+'box_open_5.jpg')
for k in range(int(argv[3]),int(argv[4])):
    rng=np.random.default_rng(90000+k); random.seed(90000+k); ang=rng.choice([90,270,rng.uniform(75,105),rng.uniform(0,360)]); q=dict(frac=rng.uniform(.6,1),gain=rng.uniform(.6,1.2),blur=rng.uniform(0,3),noise=rng.uniform(0,8),rng=rng)
    n=[0,1,0,2,1,4,5][k%7]
    if n==5:
        if len(argv)>5 and argv[5]=='full': continue
        im=view(five,None,ang,**q)
        for m,d in D.items(): s=go(d,im,5); C[m]['5 loose, sample'][('right' if s[0]=='GREEN' else 'WRONG RED' if s[0]=='RED' else s[0])]+=1
        continue
    gone=random.sample(range(50),n); st=int(rng.integers(3)); im=view(remove(full,TRUTH['box_full_50.jpg'],gone,rng,st),None,ang,**q)
    for m,d in D.items():
        t=time.time(); s=go(d,im); T[m]+=time.time()-t; want=('GREEN',50) if n==0 else ('RED',50-n)
        v='right' if s==want else 'FALSE GREEN' if s[0]=='GREEN' else 'FALSE RED' if s[0]=='RED' and n==0 else 'red, wrong number' if s[0]=='RED' else s[0]
        C[m][f'{n} missing'][v]+=1
        if m=='both' and v!='right': bad.append((k,n,s,'style',st,'blur',round(q['blur'],1),'gain',round(q['gain'],2)))
for m in D: print(m,round(T[m],1),'s'); [print('  ',a,dict(b)) for a,b in sorted(C[m].items())]
print(*bad[:12],sep='\n')
