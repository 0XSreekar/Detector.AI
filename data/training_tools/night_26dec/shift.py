import sys,cv2,numpy as np
sys.path[:0]=['backend','./scripts']
import capqc.rating_net as rn; import rating_pictures as rp
from rating_pictures import Pictures,LABELS
g=np.random.default_rng(2); P=Pictures()
nets={'held back':rn.RatingNet('r1.pt',.95),'app':rn.RatingNet('./models/rating.pt',.95)}
def looks(net,body,shifts):
    page=rn._page(body)[0]; f=net._run(net._finder,[cv2.resize(page,rn.SMALL,interpolation=cv2.INTER_AREA)])[0]; c=(f[:6].reshape(3,2)*[rn.WIDTH,rn.HEIGHT]).astype(np.float32); fr=np.float32([[0,0],[208,0],[0,64]]); cuts=[cv2.warpAffine(page,cv2.getAffineTransform((fr+[s,0]).astype(np.float32),c),rn.CUT,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE) for s in shifts]
    q=np.exp(net._run(net._reader,cuts)); return q/q.sum(-1,keepdims=True),c
for name in('2.50_phone_b','2.50_phone_c','2.50_hand_a','2.00_phone_a','3.15_hand_a','2.25_belt'):
    im=cv2.imread(str(LABELS/f'{name}.jpg'),0).astype(np.float32); im=cv2.copyMakeBorder(im,0,2,0,0,cv2.BORDER_REPLICATE)
    for blur in(0,8,12):
        seen,where=P.seen(im,g,490,blur,False,0.); true=(where@np.array([[0,208,0],[0,0,64],[1,1,1]],float)).T
        for n,net in nets.items():
            q,c=looks(net,seen[:510],(-24,-16,-8,0,8,16,24)); d=c[0,0]-true[0,0]; print(name,'blur',blur,n,'| place off %.0f px'%d,'|',' '.join(''.join('x' if a==10 else str(a) for a in r.argmax(-1))+'(%.2f)'%r[:,10].max() for r in q))
