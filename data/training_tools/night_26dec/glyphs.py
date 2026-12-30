"""The digits of the rating line as ink pictures (0 paper, 1 full ink), from the sharpest cuts."""
import cv2,glob,numpy as np,pickle
Y0,Y1,X0,X1=140,198,500,684; K=4
def ratio(g):
    g=g.astype(np.float32); p=cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((41,41),'B')),(0,0),12); return np.clip(1-g/np.maximum(p,1),0,1)
def parts(cut,box=(Y0,Y1,X0,X1),least=30):
    y0,y1,x0,x1=box; z=cv2.resize(ratio(cv2.cvtColor(cut,6))[y0:y1,x0:x1],None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC); z=np.clip(z,0,1); t=np.percentile(z,97)*.45
    n,l,s,_=cv2.connectedComponentsWithStats((z>t).astype('B')); out=[]
    for i in range(1,n):
        x,y,w,h,a=s[i]
        if a>=least*4: out.append((x,y,w,h,a,(z*cv2.dilate((l==i).astype(np.float32),np.ones((7,7))))[max(0,y-6):y+h+6,max(0,x-6):x+w+6]/np.percentile(z,99.5)))
    return z,sorted(out,key=lambda o:o[0])
if __name__=='__main__':
    G={}; rows=[]
    for p in sorted(glob.glob('cut_*.png')):
        r=p.split('_')[1]; z,o=parts(cv2.imread(p)); big=[q for q in o if q[3]>70]; dot=[q for q in o if q[3]<=40 and q[0]<160]
        print(p[4:-4],[(q[0],q[1],q[2],q[3]) for q in o]); v=np.uint8(255-z/z.max()*255); rows.append(cv2.resize(v,(736,232)))
        if len(big)>=6 and len(dot)==1:
            seq=[big[0],dot[0],big[1],big[2]]; G.setdefault('lines',[]).append((r,[(ch,q[0]-big[0][0],q[1]-big[0][1],q[2],q[3],q[5]) for ch,q in zip(r,seq)],big[3][0]-big[0][0]))
    pickle.dump(G,open('glyphs.pkl','wb')); print(len(G.get('lines',[])),'lines'); 
    while len(rows)%3: rows.append(np.zeros_like(rows[0]))
    cv2.imwrite('glyphs.jpg',np.vstack([np.hstack(rows[i:i+3]) for i in range(0,len(rows),3)]))
