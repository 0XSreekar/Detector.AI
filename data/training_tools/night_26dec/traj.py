"""traj.py <src> <net> <trials> <seed> [other]: full evidence of each moving capacitor while it is in view. The reader is kept from deciding."""
import sys; A=sys.argv; oth='other' in A; sys.argv=['x',A[1],A[2],'100000',A[3],A[4]]+(['other'] if oth else [])
exec(open('bench.py').read().split("if __name__=='__main__':")[0])
import pickle,time; CapacitorReader._decide=lambda self,track:None
LOOK=[]; o=net.look
def look(cut):
    q=o(cut); LOOK.append((q[0],q[1])); return q
net.look=look; g=np.random.default_rng(seed); out=[]; t0=time.time(); V=[]
fin=CapacitorReader._finish
def keep(self,track,*a): V.append(list(track.votes)); return fin(self,track,*a)
CapacitorReader._finish=keep
for L in(290,490):
    for share in(.006,.012,.018,.024,.030):
        for i in range(trials):
            for r in OURS:
                LOOK.clear(); V.clear(); v=run(r,L,share*L,g); out.append((L,share,v[1],[q[1] for q in LOOK],V[0] if V else None))
pickle.dump(out,open(f"traj_{'o' if oth else 'h'}{seed}.pkl",'wb')); print(len(out),'capacitors',round(time.time()-t0),'s','looks each',np.median([len(x[3]) for x in out]),'with votes',sum(x[4] is not None for x in out))
