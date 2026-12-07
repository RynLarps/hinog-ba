# hinog ba?

*hinog ba?* = "is it ripe?". take a photo of a mango or a banana and it tells you if it's unripe, half-ripe, ripe or overripe.

**try it: [rynlarps.github.io/hinog-ba](https://rynlarps.github.io/hinog-ba/)**

my first image model. it's a small pretrained neural network (MobileNetV3) that i fine-tuned on ~5,400 public photos of mangoes and bananas (~7,500 in total incl. validation and test). the demo runs in the browser, upload a photo or point your camera at the fruit. the photo never leaves your phone.

![train vs validation accuracy](training_curves.png)

## results

the test set is 1,058 photos the model never saw while training (and no copies of them either, see "the split" below).

| model | validation | test: exact stage | test: within one stage |
|---|---|---|---|
| small CNN from scratch | 81.0% | 78.0% | 97.9% |
| pretrained, frozen (only the last layer trained) | 78.0% | 75.4% | 95.8% |
| **pretrained, fine-tuned** (picked) | **90.0%** | **86.9%** | **100%** |

fruit (mango vs banana) is right 100% of the time. stage accuracy by fruit: **mango 89.6%, banana 81.6%**. every mistake is off by one stage, mostly half-ripe vs ripe bananas and unripe vs half-ripe mangoes. it never calls a green fruit overripe or the other way around.

**stranger bananas: 59.6%** (90% within one stage). this is the honest-er test: i trained a copy without a single photo from the bangladesh banana set, then tested it on all 820 of them. different bananas, camera, room and people deciding what "ripe" means. it drops a lot, it mostly mixes up ripe and overripe. so the 87% is for photos like the ones it trained on, a random banana in your kitchen will be harder.

the model was picked by the validation score, the test set was looked at once at the end.

## what i learned

- **transfer learning.** a network trained from scratch only knows what my 5,000 photos teach it. a pretrained one already learned edges, textures and colours from 1.2 million ImageNet photos, so i only have to teach it "ripe vs unripe". fine-tuning it beat the from-scratch CNN by 9 points.
- **frozen vs fine-tuned.** keeping the pretrained network frozen and only training the last layer was the *worst*. imagenet features care about "what object is this", not "how many brown spots". letting every layer adjust a little fixed that.
- **train / validation / test split.** train = what it learns from. validation = what i use to pick the model and the best epoch. test = touched once at the end so the score isn't something i tuned for.
- **overfitting.** look at the curves: the fine-tuned model gets 98% on training photos but ~89% on validation. the gap is it memorising training photos. i keep the epoch with the best validation score (early stopping) and use augmentation (random crops, flips, turns, brightness) so it sees a slightly different photo every time. i don't change the colours, because colour is the main clue for ripeness. (train accuracy is measured on the augmented photos, which is why it can be lower than validation early on.)
- **leakage is the sneaky part.** see below.

## the split (why a random split would lie)

these datasets have lots of photos of the *same* fruit:

- the bangladesh set shoots each banana ~15 times in a row, turning it around
- the indonesia set shoots each banana from 4 sides
- the mango set was "augmented" by its authors: each real photo was copied several times with small rotations and zooms

if one copy goes to training and another to test, the test is basically an open-book exam. so `prepare.py` puts all photos of one fruit in a **group**, and a whole group goes to train, validation or test, never split across them. for mangoes there's no name to go by, so a pretrained network turns each photo into 960 numbers and photos with almost the same numbers are the same mango.

while doing that i found that **about 1 in 5 mango photos had a copy sitting in a different ripeness folder** (the same photo labelled both "semiripe" and "unripe"). you can't know which label is right, so i dropped those 1,110 photos.

after grouping, 0% of mango test photos and ~1% of banana test photos have a near-copy in training.

## run it

```
python3 -m venv .venv
.venv/bin/pip install torch torchvision pillow numpy scipy matplotlib onnx onnxscript onnxruntime

.venv/bin/python get_data.py     # downloads + shrinks the photos (~2.7 GB download, 115 MB kept)
.venv/bin/python prepare.py      # groups copies of the same fruit, makes the split
.venv/bin/python train.py        # trains the 3 models (~1.5 hrs on an M1 Air), writes results.json
.venv/bin/python plot.py         # training_curves.png
.venv/bin/python export_web.py   # web/model.onnx for the demo
```

then the demo:

```
cd web && python3 -m http.server 8000
```

and open http://localhost:8000. (the camera works on localhost or https, so it'll also work on github pages.)

## files

- `get_data.py` downloads the 3 datasets into `data/raw/` (not in the repo, re-download them with this)
- `prepare.py` groups and splits, writes `data/manifest.csv` (every photo, its stage and split)
- `train.py` the experiment: scratch vs frozen vs fine-tuned, then the stranger bananas test
- `results.json` all the numbers incl. confusion matrices, `train_output.txt` the training log
- `web/` the demo: `index.html` + `model.onnx` (17 MB)

## honest limits

- only 2 fruits. show it an apple and it will still say mango or banana.
- trained on fruit on a plain table / white background. a fruit in a market pile or on a tree will be worse.
- the mangoes are all one pakistani variety (white chaunsa). carabao mangoes from here might look different when ripe (they stay greener-yellow). the bananas are bangladeshi and indonesian varieties, no lakatan or latundan.
- the stages are what each dataset's makers called them, and they don't fully agree (that's part of why stranger bananas scores 60%).

next ideas: take my own photos of carabao mangoes and lakatan bananas from the palengke as a real stranger test, add a "not a mango or banana" class, try a bigger model (efficientnet).

## data

thanks to the people who shared these:

| dataset | what | license |
|---|---|---|
| [BananaImageBD](https://data.mendeley.com/datasets/ptfscwtnyz) (Mendeley Data) | bangladesh bananas: green, semi-ripe, ripe, overripe | CC BY 4.0 |
| [BananaID](https://data.mendeley.com/datasets/h6n5srjjyw) (Mendeley Data) | indonesia bananas: unripe, half-ripe, ripe, overripe | CC BY 4.0 |
| [Mango Shelf-Life Dataset](https://www.kaggle.com/datasets/syedwajahat/mango-shelf-life-dataset) by Syed Wajahat Mashkoor & Ayesha Hakim ([also on Mendeley](https://data.mendeley.com/datasets/rk4mm635rn)) | pakistan mangoes: unripe, semiripe, fully ripe, overripe, perished (counted as overripe) | CC BY-SA 4.0 (Kaggle) / CC BY 4.0 (Mendeley) |

the pretrained network is torchvision's MobileNetV3-Large (ImageNet weights).
