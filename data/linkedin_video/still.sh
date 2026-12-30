node still.mjs "$@"; ../../.venv/bin/python - "$@" <<'P'
import cv2,numpy as np,sys
a=[cv2.resize(cv2.imread(f's_{x}.jpg'),(960,540),interpolation=3) for x in sys.argv[1:]]
if len(a)%2: a.append(a[0]*0)
cv2.imwrite('t.jpg',np.vstack([np.hstack(a[i:i+2]) for i in range(0,len(a),2)]))
P
rm -f s_*.jpg
