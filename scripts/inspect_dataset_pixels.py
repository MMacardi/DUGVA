import argparse
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser(); p.add_argument('dataset',type=Path); args=p.parse_args()
for path in sorted((args.dataset/'frames').glob('*.png'))[::30]:
    image=cv2.imread(str(path)); b,g,r=cv2.split(image)
    mask=(r.astype(float)>g.astype(float)*1.5)&(r.astype(float)>b.astype(float)*1.5)&(r>35)
    yy,xx=np.where(mask)
    print(path.name,len(xx),[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else None)
