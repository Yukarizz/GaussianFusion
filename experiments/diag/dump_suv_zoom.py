"""Zoom on the moving car: GT | fusion target | model | flow-warped anchor.

Scoring against the visible GT alone is unfair (the model is asked to inject IR
brightness), so the fusion target is included. If the model's car matches the
target, the ghosting perception comes from the target; if the model's car is a
translucent smear while the target is solid, the model is at fault.
"""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

VIDEO = '0112_1732'
START = 172
OFF_0, OFF_1 = 56, 60          # two source offsets bracketing the car mid-frame
CROP = (240, 380, 40, 360)     # y0,y1,x0,x1
MP4 = 'save/car_clip/suv_baseline.mp4'
OUT = 'save/suv_zoom.png'

vdir = Path('data/M3SVD/test/visible_Enhance') / VIDEO
idir = Path('data/M3SVD/test/infrared_Enhance') / VIDEO
files = sorted(vdir.glob('*.png'))

import torch
import torch.nn.functional as F
import kornia


def to_t(im):
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)[None]


def fusion_target(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], 1)).clamp(0, 1)


cap = cv2.VideoCapture(MP4)
rows = []
for off in (OFF_0, OFF_1):
    gt_im = cv2.imread(str(files[START + off]))
    ir_im = cv2.imread(str(idir / files[START + off].name))
    gt = to_t(gt_im)
    ir = to_t(ir_im)
    tgt = (fusion_target(gt, ir)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    tgt = cv2.cvtColor(tgt, cv2.COLOR_RGB2BGR)

    cap.set(cv2.CAP_PROP_POS_FRAMES, off * 2)
    ok, f = cap.read()
    assert ok
    cells = [gt_im, tgt, f]
    y0, y1, x0, x1 = CROP
    crops = [c[y0:y1, x0:x1] for c in cells]
    crops = [cv2.resize(c, ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_LANCZOS4)
             for c in crops]
    rows.append(np.concatenate(crops, axis=1))
cap.release()

cv2.imwrite(OUT, np.concatenate(rows, axis=0))
print('saved', OUT, 'columns per row: GT | fusion_target | model')
