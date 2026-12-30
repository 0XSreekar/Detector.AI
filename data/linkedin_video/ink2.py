"""Smooth, high resolution print for close-ups, and the real photos turned so that the print is upright."""
import cv2,numpy as np,pathlib
H=pathlib.Path(__file__).resolve().parent
for n in ('2.00','2.25','2.50','3.15','4.00'):
    a=cv2.imread(str(H/f'a/label_{n}.png'),0).astype(np.float32)/255
    a=cv2.GaussianBlur(a,(0,0),2.6); a=cv2.resize(a,(4000,2774),interpolation=cv2.INTER_CUBIC); a=np.clip((a-.40)/.16,0,1); a=a*a*(3-2*a)
    cv2.imwrite(str(H/f'a/hi_{n}.png'),(a*255).astype(np.uint8))
t=cv2.rotate(cv2.imread(str(H/'a/table.jpg')),cv2.ROTATE_90_CLOCKWISE); cv2.imwrite(str(H/'a/table_r.jpg'),t,[1,95])
b=cv2.rotate(cv2.imread(str(H/'a/box.jpg')),cv2.ROTATE_90_CLOCKWISE); b=cv2.resize(b,None,fx=2.4,fy=2.4,interpolation=cv2.INTER_LANCZOS4)
b=cv2.addWeighted(b,1.45,cv2.GaussianBlur(b,(0,0),2.2),-.45,0); cv2.imwrite(str(H/'a/box_r.jpg'),b,[1,94]); print(t.shape,b.shape)
# when does the recorded screen turn red?
for k in range(1,361):
    f=cv2.imread(str(H/f'a/demo/{k:03d}.jpg'))[150:500,1100:1850].mean((0,1))
    if f[2]>110 and f[1]<60: print('red from frame',k,f); break
