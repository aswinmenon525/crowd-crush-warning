"""
Open Images 'Human head' boxes -> YOLO dataset (train / val / held-out test).

    python src/head_model/build_dataset.py          # from the repository root

Needs, in data/heads/oi/ (from https://storage.googleapis.com/openimages/):
    v5/validation-annotations-bbox.csv, v5/test-annotations-bbox.csv
Images come from the open-images-dataset S3 bucket, shrunk to <= 1024 px.

Kept: real photos with >= 3 head boxes and no 'group' box (a group box means
some heads were not boxed one by one). Held-out test: 100 photos with >= 12
heads from Open Images' own test split, never trained on. Afterwards
src/head_model/drop_nonphotos.py removes drawings, stamps, posters etc.
(Open Images image-level tags), leaving 2246 / 235 / 88 photos.
"""
import io, os, random, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests, cv2
os.chdir("data/heads")
OUT = "yolo"; HEAD = "/m/04hgtk"
rows = []
for split, f in (("validation", "oi/validation-annotations-bbox.csv"), ("test", "oi/test-annotations-bbox.csv")):
    d = pd.read_csv(f); h = d[d.LabelName == HEAD].copy(); h["split"] = split; rows.append(h)
h = pd.concat(rows)
g = h.groupby("ImageID").agg(n=("XMin", "size"), grp=("IsGroupOf", "sum"), dep=("IsDepiction", "sum"), split=("split", "first"))
clean = g[(g.grp == 0) & (g.dep == 0) & (g.n >= 3)]
rng = random.Random(0)
crowd_test = sorted(clean[(clean.split == "test") & (clean.n >= 12)].index)
rng.shuffle(crowd_test); test_ids = set(crowd_test[:100])
rest = sorted(set(clean.index) - test_ids); rng.shuffle(rest)
val_ids = set(rest[:250]); train_ids = set(rest[250:])
plan = [(i, "test") for i in test_ids] + [(i, "val") for i in val_ids] + [(i, "train") for i in train_ids]
for s in ("train", "val", "test"):
    os.makedirs(f"{OUT}/images/{s}", exist_ok=True); os.makedirs(f"{OUT}/labels/{s}", exist_ok=True)
boxes = {k: v for k, v in h[h.ImageID.isin(clean.index)].groupby("ImageID")}
sess = requests.Session()
def get(item):
    iid, s = item
    img_path = f"{OUT}/images/{s}/{iid}.jpg"
    if not os.path.exists(img_path):
        src = clean.loc[iid, "split"]
        for _ in range(3):
            try:
                r = sess.get(f"https://open-images-dataset.s3.amazonaws.com/{src}/{iid}.jpg", timeout=60)
                if r.status_code == 200: break
            except Exception: pass
        else:
            return iid, False
        im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if im is None: return iid, False
        sc = 1024 / max(im.shape[:2])
        if sc < 1: im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        cv2.imwrite(img_path, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b = boxes[iid]
    with open(f"{OUT}/labels/{s}/{iid}.txt", "w") as fl:     # boxes are normalised already
        for x0, x1, y0, y1 in b[["XMin", "XMax", "YMin", "YMax"]].values:
            fl.write(f"0 {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}\n")
    return iid, True
ok = 0
with ThreadPoolExecutor(16) as ex:
    for k, (iid, good) in enumerate(ex.map(get, plan), 1):
        ok += good
        if k % 200 == 0: print(k, "of", len(plan), flush=True)
open(f"{OUT}/heads.yaml", "w").write(f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: head\n")
stats = {s: {"images": len(ids), "heads": int(clean.loc[list(ids), "n"].sum())} for s, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids))}
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("downloaded", ok, "of", len(plan), stats)
