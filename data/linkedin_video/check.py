import numpy as np,music as M
SR=48000;db=lambda v:20*np.log10(v+1e-9)
sec=[(0,4.8,'macro'),(4.8,8.4,'five'),(8.4,9.45,'flip'),(9.6,14.4,'title'),(14.4,21.6,'belt'),(21.6,24,'photo'),(24,31.2,'box'),(31.2,33.6,'realbox'),(33.6,38.4,'sticker'),(38.4,40.8,'screen'),(40.8,43.2,'RED'),(43.2,45.6,'scr2'),(45.6,50.4,'field'),(50.4,55.2,'trio'),(55.2,61,'end')]
print('section   ',' '.join(k[:5].rjust(6) for k in M.names),'   wet    mix')
for a,b,n in sec:
    s=slice(int(a*SR),int(b*SR));r=[db(np.sqrt((M.bus[k][s]**2).mean())*M.G[k]) for k in M.names];print(n.ljust(10),' '.join('%6.1f'%v for v in r),'%6.1f'%db(np.sqrt((M.wet[s]**2).mean())*.95),'%6.1f'%db(np.sqrt((M.mix[s]**2).mean())))
m=M.mix.mean(1)
def en(x):
    f=np.abs(np.fft.rfft(x))**2;fr=np.fft.rfftfreq(len(x),1/SR);return [round(10*np.log10(f[(fr>=a)&(fr<b)].sum()/f.sum()+1e-9),1) for a,b in((20,60),(60,120),(120,250),(250,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,16000))]
print('dB by octave (20-60,60-120,...,8k-16k)');print('all ',en(m));print('belt',en(m[int(14.4*SR):int(21.6*SR)]));print('intro',en(m[:int(4.8*SR)]))
print('stereo correlation %.2f'%np.corrcoef(M.mix[:,0],M.mix[:,1])[0,1])
