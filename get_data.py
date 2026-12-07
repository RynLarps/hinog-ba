"""Download the public fruit photo datasets (CC BY / CC BY-SA, Mendeley Data + Kaggle).

    .venv/bin/python get_data.py

  banana_bd     BananaImageBD (Bangladesh)      Green / Semi-ripe / Ripe / Overripe
  banana_id     BananaID (Indonesia)            Unripe / Half_Ripe / Ripe / Overripe
  mango         Mango Shelf-Life (Pakistan)     Unripe / Semiripe / Fullyripe / Overripe / Perished
                (from the authors' Kaggle copy, CC BY-SA 4.0)

Photos are shrunk to 320 px on the long side as they come in (plenty for a
224 px model, and it keeps the folder small). Nothing here is committed to git:
run this script to get the photos again.
"""
import io, os, time, urllib.request, zipfile
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
FILES = "https://data.mendeley.com/public-files/datasets"
UA = {"User-Agent": "Mozilla/5.0"}
SIDE = 320

BANANA_ZIPS = {
    "banana_bd": ("ptfscwtnyz/files/6225da7a-83d0-4e03-803d-09a4aff65553", "Banana Ripeness Detection Dataset"),
    "banana_id": ("h6n5srjjyw/files/ba61311a-63f2-4005-8fe5-66434d659a07", "Banana Ripeness Classification Dataset"),
}
MANGO_KAGGLE = "syedwajahat/mango-shelf-life-dataset"  # same authors, faster than Mendeley


def fetch(url, tries=30):
    # Mendeley's server often answers "502" for a bit; just wait and retry.
    for i in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            if not data.startswith(b"{\"url\"") and b"error code: 502" not in data[:40]:
                return data
        except Exception:
            pass
        time.sleep(min(60, 3 * (i + 1)))
    raise SystemExit("gave up on " + url)


def save_small(data, path):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((SIDE, SIDE))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, quality=92)


def get_banana(name):
    ref, top = BANANA_ZIPS[name]
    out = os.path.join(RAW, name)
    if os.path.isdir(out):
        return
    print("downloading", name)
    with zipfile.ZipFile(io.BytesIO(fetch(f"{FILES}/{ref}/file_downloaded"))) as z:
        for f in z.namelist():
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                label, fname = f.split("/")[-2:]
                save_small(z.read(f), os.path.join(out, label, os.path.splitext(fname)[0] + ".jpg"))


def get_mango():
    out = os.path.join(RAW, "mango")
    if os.path.isdir(out):
        return
    tmp = os.path.join(RAW, "mango.zip")
    if not os.path.exists(tmp):
        print("downloading mango (2.7 GB, only once)")
        req = urllib.request.Request(f"https://www.kaggle.com/api/v1/datasets/download/{MANGO_KAGGLE}", headers=UA)
        with urllib.request.urlopen(req) as r, open(tmp + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.rename(tmp + ".part", tmp)
    print("shrinking mango photos")
    with zipfile.ZipFile(tmp) as z:
        for f in z.namelist():
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                # Training/Training/Unripe/x.jpg -> mango/Unripe/train_x.jpg
                part, label, fname = f.split("/")[0], f.split("/")[-2], f.split("/")[-1]
                name = part.lower()[:5] + "_" + os.path.splitext(fname)[0].replace(" ", "") + ".jpg"
                save_small(z.read(f), os.path.join(out, label, name))
    os.remove(tmp)


if __name__ == "__main__":
    get_banana("banana_bd")
    get_banana("banana_id")
    get_mango()
    for root, dirs, files in sorted(os.walk(RAW)):
        if files and not dirs:
            print(f"{len(files):5d}  {os.path.relpath(root, RAW)}")
