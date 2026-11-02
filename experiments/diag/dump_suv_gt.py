"""Dump GT vs fused frames for the moving-SUV clip, cropped to the road band.

Row 1 = real source frames, row 2 = model output at the same timestamps.
"""
import cv2
import numpy as np
from pathlib import Path

VIDEO = '0112_1732'
START = 172
OFFSETS = (50, 56, 62, 68)
BAND = (230, 440)
MP4 = 'save/car_clip/suv_baseline.mp4'
OUT = 'save/suv_vs_gt.png'

files = sorted((Path('data/M3SVD/test/visible_Enhance') / VIDEO).glob('*.png'))
gt = []
for off in OFFSETS:
    im = cv2.imread(str(files[START + off]))
    gt.append(im[BAND[0]:BAND[1], 0:640])

cap = cv2.VideoCapture(MP4)
mo = []
for off in OFFSETS:
    cap.set(cv2.CAP_PROP_POS_FRAMES, off * 2)
    ok, f = cap.read()
    if ok:
        mo.append(f[BAND[0]:BAND[1], 0:640])
cap.release()

print('gt', len(gt), 'model', len(mo))
row1 = np.concatenate(gt, axis=1)
row2 = np.concatenate(mo, axis=1)
cv2.imwrite(OUT, np.concatenate([row1, row2], axis=0))
print('saved', OUT, row1.shape)
