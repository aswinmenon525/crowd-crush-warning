"""
Move drawings, stamps, posters, statues etc. out of data/heads/yolo.

Open Images marks some drawn heads as real (IsDepiction = 0), so the image-
level human labels are used too: any image tagged with one of NONPHOTO
(confidence 1) goes to data/heads/excluded/. Needs, in data/heads/oi/:
v5/{validation,test}-annotations-human-imagelabels.csv, v6/oidv6-class-descriptions.csv
"""
import glob
import json
import os
import shutil

import pandas as pd

NONPHOTO = ["Cartoon", "Illustration", "Drawing", "Animation", "Anime", "Fictional character",
            "Art", "Painting", "Postage stamp", "Sculpture", "Toy", "Doll", "Comics", "Poster",
            "Statue", "Mannequin", "Figurine", "Visual arts", "Graphic design", "Font", "Collage",
            "Album cover", "Video game", "Screenshot", "Action figure", "Mural", "Graffiti",
            "Stamp", "Paper", "Mask", "Puppet", "Fiction", "Games", "Pc game", "Advertising",
            "Book", "Text", "Sketch", "Line art", "Clip art"]
os.chdir("data/heads")
cd = pd.read_csv("oi/oidv6-class-descriptions.csv")
cd.columns = ["id", "name"]
bad = set(cd[cd.name.isin(NONPHOTO)].id)
L = pd.concat([pd.read_csv(f"oi/{s}-annotations-human-imagelabels.csv") for s in ("validation", "test")])
badimg = set(L[(L.Confidence == 1) & L.LabelName.isin(bad)].ImageID)
stats = {}
for s in ("train", "val", "test"):
    for p in glob.glob(f"yolo/images/{s}/*.jpg"):
        iid = os.path.basename(p)[:-4]
        if iid in badimg:
            for kind, ext in (("images", "jpg"), ("labels", "txt")):
                os.makedirs(f"excluded/{kind}/{s}", exist_ok=True)
                shutil.move(f"yolo/{kind}/{s}/{iid}.{ext}", f"excluded/{kind}/{s}/{iid}.{ext}")
    labs = glob.glob(f"yolo/labels/{s}/*.txt")
    stats[s] = {"images": len(labs), "heads": sum(len(open(l).readlines()) for l in labs)}
json.dump(stats, open("yolo/stats.json", "w"), indent=1)
print(stats)
