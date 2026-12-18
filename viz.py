"""Overlay ground truth (green) and predictions (red) for one validation window."""
import json, sys
import cv2, numpy as np
from PIL import Image
from prepare import labels
Image.MAX_IMAGE_PIXELS = None
key, folder, y0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
path = f"data/train_images_b12/{key}.tif"
with Image.open(path) as im:
    w, h = im.size
    rgb = np.asarray(im.crop((0, y0, w, min(h, y0 + 1600))).convert("RGB")).copy()
row = labels(key)
def draw(img, curves, color):
    for c in curves:
        seg = []
        for p in c + [None]:
            if p is None:
                if len(seg) > 1:
                    cv2.polylines(img, [np.rint(np.array(seg) - [0, y0]).astype(np.int32)], False, color, 2)
                seg = []
            else:
                seg.append(p)
a, b = rgb.copy(), rgb.copy()
draw(a, json.loads(row["curves"]), (0, 200, 0))
for z in json.loads(row["zone"]):
    cv2.rectangle(a, (int(z[0]), int(z[1] - y0)), (int(z[2]), int(z[3] - y0)), (255, 0, 255), 3)
draw(b, json.loads(open(f"{folder}/{key}.json").read()), (255, 0, 0))
out = np.hstack([rgb, a, b])
out = cv2.resize(out, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)
cv2.imwrite(f"/tmp/viz_{key}_{y0}.jpg", out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
print(w, h, out.shape, len(json.loads(row["curves"])), json.loads(row["zone"]))
