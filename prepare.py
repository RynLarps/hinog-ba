"""Group look-alike photos and split them into train / val / test.

    .venv/bin/python prepare.py

Why groups? These datasets have many photos of the SAME fruit:
  - BananaImageBD shoots each banana ~15 times, turning it around.
  - BananaID shoots each banana from 4 sides.
  - The mango set was "augmented" by its authors: each real photo was copied
    several times with small rotations / zooms / flips.
If one copy lands in training and another in the test set, the test is
basically an open-book exam and the score lies. So photos that look almost
the same (same fruit) are put in one group, and a whole group goes to only
one split.

How we find copies of the same fruit:
  - BananaID: the file name says which banana it is.
  - BananaImageBD: photos are in shooting order, so we cut them into blocks.
  - Mango: a pretrained network turns each photo into a list of 960 numbers
    (an "embedding"). Copies of one photo get almost the same list, so pairs
    above a similarity cut-off are joined into one group.

Writes data/manifest.csv with one row per photo.
"""
import csv, os, random, re
import numpy as np
import torch
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
OUT = os.path.join(HERE, "data", "manifest.csv")

# every dataset's folder name -> one of our 4 stages
STAGE = {
    "Green": "unripe", "Unripe": "unripe",
    "Semi-ripe": "half-ripe", "Half_Ripe": "half-ripe", "Semiripe": "half-ripe",
    "Ripe": "ripe", "Fullyripe": "ripe",
    "Overripe": "overripe", "Perished": "overripe",  # rotting mangoes count as overripe
}
FRUIT = {"banana_bd": "banana", "banana_id": "banana", "mango": "mango"}
MANGO_SAME = 0.93   # similarity above which two mango photos are copies of one photo
MANGO_COPY = 0.97   # above this, two photos are always the same photo
BD_BLOCK = 30       # BananaImageBD photos per block (each banana has ~15 in a row)
SPLIT = (0.70, 0.15, 0.15)  # train, val, test (by group, not by photo)


def list_photos():
    rows = []
    for source in sorted(FRUIT):
        for folder in sorted(os.listdir(os.path.join(RAW, source))):
            d = os.path.join(RAW, source, folder)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith(".jpg"):
                    rows.append(dict(path=os.path.relpath(os.path.join(d, f), HERE), source=source,
                                     folder=folder, fruit=FRUIT[source], stage=STAGE[folder]))
    return rows


@torch.no_grad()
def embed(paths):
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = models.mobilenet_v3_large(weights=w).eval().to(dev)
    net.classifier = torch.nn.Identity()
    tf = w.transforms()
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([tf(Image.open(os.path.join(HERE, p)).convert("RGB")) for p in paths[i:i + 64]]).to(dev)
        e = net(x) + net(torch.flip(x, dims=[3]))  # also look at the mirror image
        out.append(torch.nn.functional.normalize(e, dim=1).cpu())
        print(f"  embedded {min(i + 64, len(paths))}/{len(paths)}", end="\r", flush=True)
    print()
    return torch.cat(out).numpy()


def number(path):
    n = re.findall(r"\d+", os.path.basename(path))
    return int(n[-1]) if n else 0


def group(rows, emb):
    """Give every photo a group id. One group = (as far as we can tell) one real fruit."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(i)] = find(j)

    by_folder = {}
    for i, r in enumerate(rows):
        by_folder.setdefault((r["source"], r["folder"]), []).append(i)
    for (source, _), idx in by_folder.items():
        if source == "mango":
            # augmented copies of one photo look almost identical. Cluster the
            # photos so that, on average, photos in one cluster are above the
            # cut-off (checked by eye: above ~0.93 it's the same mango photo).
            # "average" linkage avoids chains like A~B~C~D... joining everything.
            dist = np.clip(1 - emb[idx] @ emb[idx].T, 0, None)
            np.fill_diagonal(dist, 0)
            tree = linkage(squareform(dist, checks=False), method="average")
            first = {}
            for i, c in zip(idx, fcluster(tree, 1 - MANGO_SAME, criterion="distance")):
                join(i, first.setdefault(c, i))
        elif source == "banana_id":
            # file names are Variety_Stage_Side_Number: the same number from
            # the 4 sides (top/bottom/left/right) is the same banana
            first = {}
            for i in idx:
                key = re.sub(r"_(top|bottom|left|right)_", "_", os.path.basename(rows[i]["path"]).lower())
                join(i, first.setdefault(key, i))
        elif source == "banana_bd":
            # each banana was shot ~15 times in a row, so photos are numbered
            # in shooting order: cut the sequence into blocks of BD_BLOCK
            order = sorted(idx, key=lambda i: number(rows[i]["path"]))
            for k, i in enumerate(order):
                join(i, order[k - k % BD_BLOCK])
    # near-exact copies (e.g. a mirrored copy) always go together, even when the
    # dataset put them in DIFFERENT stage folders (that happens ~100 times in
    # the mango set: the same photo labelled both "Semiripe" and "Unripe")
    idx = np.array([i for i, r in enumerate(rows) if r["source"] == "mango"])
    sim = emb[idx] @ emb[idx].T
    for a, b in zip(*np.where(np.triu(sim, 1) > MANGO_COPY)):
        join(idx[a], idx[b])
    return [find(i) for i in range(len(rows))]


def main():
    rows = list_photos()
    print(len(rows), "photos")
    emb = embed([r["path"] for r in rows])
    np.save(os.path.join(HERE, "data", "embeddings.npy"), emb)
    groups = group(rows, emb)

    # a group whose copies carry different stage labels: we can't know which
    # label is right, so leave those photos out
    stages = {}
    for i, g in enumerate(groups):
        stages.setdefault(g, set()).add(rows[i]["stage"])
    keep = [i for i, g in enumerate(groups) if len(stages[g]) == 1]
    print(f"dropped {len(rows) - len(keep)} photos whose copies have clashing labels")
    rows, emb, groups = [rows[i] for i in keep], emb[keep], [groups[i] for i in keep]

    rng = random.Random(0)
    members = {}
    for i, g in enumerate(groups):
        members.setdefault((rows[i]["source"], rows[i]["stage"], g), []).append(i)
    by_bucket = {}
    for (source, stage, g), idx in members.items():
        by_bucket.setdefault((source, stage), []).append(idx)
    for (source, stage), glist in sorted(by_bucket.items()):
        if source == "banana_bd":
            # keep shooting order so only 2 block edges touch another split
            glist.sort(key=lambda g: min(number(rows[i]["path"]) for i in g))
        else:
            rng.shuffle(glist)
        total = sum(len(g) for g in glist)
        seen = 0
        for idx in glist:
            frac = seen / total
            split = "train" if frac < SPLIT[0] else "val" if frac < SPLIT[0] + SPLIT[1] else "test"
            for i in idx:
                rows[i]["split"] = split
                rows[i]["group"] = f"{source}-{groups[i]}"
            seen += len(idx)
        print(f"{source:10s} {stage:10s} {total:5d} photos in {len(glist):4d} groups")

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "source", "folder", "fruit", "stage", "group", "split"])
        w.writeheader()
        w.writerows(rows)

    # sanity check: does any test photo have a near-exact copy in train?
    split = np.array([r["split"] for r in rows])
    src = np.array([r["source"] for r in rows])
    for s in sorted(FRUIT):
        tr, te = emb[(split == "train") & (src == s)], emb[(split == "test") & (src == s)]
        near = (te @ tr.T).max(1)
        print(f"{s:10s} test photos with a near-copy (>{MANGO_COPY}) in train: {(near > MANGO_COPY).mean():.1%}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
