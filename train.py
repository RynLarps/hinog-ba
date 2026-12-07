"""Train the ripeness checker and score it honestly.

    .venv/bin/python train.py            # the full experiment (about 30-40 min on an M1 Air)
    .venv/bin/python train.py --quick    # tiny run on 600 photos, just to see it run

Three ways to train, all on the same train/val/test split from prepare.py:

  scratch   a small CNN that starts knowing nothing
  frozen    a pretrained MobileNetV3 (already learned from 1.2M ImageNet photos);
            we only train a new last layer on top ("transfer learning")
  finetune  same pretrained network, but every layer is allowed to adjust a bit

The winner is picked by the VALIDATION score. The test set is looked at once,
at the very end, for the winner only.

Extra honest test ("stranger bananas"): train on everything except the
Bangladesh banana photos, then test on them. Different bananas, different
camera, different room.
"""
import argparse, csv, json, os, random, shutil, time
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["unripe", "half-ripe", "ripe", "overripe"]
FRUITS = ["banana", "mango"]
CLASSES = [f"{f} {s}" for f in FRUITS for s in STAGES]  # 8 classes
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Augmentation = show the model slightly different versions of each training
# photo every epoch (crops, flips, turns, a bit brighter/darker). NO hue
# changes: colour is the main clue for ripeness, so we must not mess with it.
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
    T.ColorJitter(brightness=0.25, contrast=0.2),
    T.ToTensor(), T.Normalize(MEAN, STD),
])
EVAL_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class Photos(Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(HERE, r["path"])).convert("RGB")
        return self.tf(img), CLASSES.index(f"{r['fruit']} {r['stage']}")


def small_cnn():
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, len(CLASSES)))


def mobilenet(freeze):
    net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(CLASSES))  # new last layer
    return net


@torch.no_grad()
def predict(net, rows):
    was_training = net.training
    dev = next(net.parameters()).device
    net.eval()
    dl = DataLoader(Photos(rows, EVAL_TF), batch_size=32)
    out = [net(x.to(dev)).softmax(1).cpu() for x, _ in dl]
    net.train(was_training)
    return torch.cat(out).numpy()


def accuracy(probs, rows):
    y = np.array([CLASSES.index(f"{r['fruit']} {r['stage']}") for r in rows])
    return float((probs.argmax(1) == y).mean())


def train(kind, train_rows, val_rows, epochs, log):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    net = {"scratch": small_cnn, "frozen": lambda: mobilenet(True), "finetune": lambda: mobilenet(False)}[kind]()
    net.to(DEVICE)
    params = [p for p in net.parameters() if p.requires_grad]
    lr = {"scratch": 1e-3, "frozen": 1e-3, "finetune": 3e-4}[kind]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # balance: rare classes (e.g. overripe mango) count a bit more
    counts = np.bincount([CLASSES.index(f"{r['fruit']} {r['stage']}") for r in train_rows], minlength=len(CLASSES))
    weight = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(DEVICE), label_smoothing=0.1)
    dl = DataLoader(Photos(train_rows, TRAIN_TF), batch_size=32, shuffle=True)
    best, best_state = -1, None
    for ep in range(1, epochs + 1):
        net.train()
        if kind == "frozen":
            net.eval()  # keep the frozen layers' batch-norm stats as they were
        t0, seen, correct = time.time(), 0, 0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = net(x)
            loss = loss_fn(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            seen += len(y); correct += (out.argmax(1) == y).sum().item()
        sched.step()
        tr_acc, va_acc = correct / seen, accuracy(predict(net, val_rows), val_rows)
        log.append(dict(model=kind, epoch=ep, train_acc=tr_acc, val_acc=va_acc))
        mem = torch.mps.driver_allocated_memory() / 1e9 if DEVICE == "mps" else 0
        print(f"  {kind:8s} epoch {ep:2d}  train {tr_acc:.1%}  val {va_acc:.1%}  ({time.time() - t0:.0f}s, gpu {mem:.1f} GB)", flush=True)
        if va_acc > best:  # keep the epoch that did best on validation ("early stopping")
            best, best_state = va_acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.to("cpu")  # free the GPU memory (the Air only has 8 GB shared)
    del opt
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return net, best


def report(probs, rows):
    y = np.array([CLASSES.index(f"{r['fruit']} {r['stage']}") for r in rows])
    p = probs.argmax(1)
    fruit_ok = (p // 4 == y // 4)
    stage_ok = (p % 4 == y % 4)
    near = np.abs(p % 4 - y % 4) <= 1  # off by at most one stage (e.g. ripe vs half-ripe)
    res = dict(n=len(rows), exact=float((p == y).mean()), fruit=float(fruit_ok.mean()),
               stage=float(stage_ok.mean()), within_one_stage=float(near.mean()))
    for f in FRUITS:
        m = y // 4 == FRUITS.index(f)
        if m.any():
            res[f"{f}_stage"] = float(stage_ok[m].mean())
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y, p):
        conf[a, b] += 1
    res["confusion"] = conf.tolist()
    return res


def load_split(quick):
    random.seed(0)
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "manifest.csv"))))
    if quick:  # tiny run just to check everything works
        rows = random.sample(rows, 600)
    split = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    return rows, split


def job(name, kind, epochs, quick, stranger):
    """Train one model. Runs in its own process so the GPU memory is fully
    given back when it ends (the Air only has 8 GB, shared with the GPU)."""
    rows, split = load_split(quick)
    tr, va, te = split["train"], split["val"], split["test"]
    if stranger:  # never see a single Bangladesh banana while training
        tr = [r for r in tr if r["source"] != "banana_bd"]
        va = [r for r in va if r["source"] != "banana_bd"]
        te = [r for r in rows if r["source"] == "banana_bd"]
    log = []
    net, val = train(kind, tr, va, epochs, log)
    # the test score is computed here but only LOOKED AT after the winner
    # has been picked by validation score
    res = dict(val=val, log=log, test=report(predict(net.to(DEVICE), te), te))
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    torch.save(net.state_dict(), os.path.join(HERE, "runs", f"{name}.pt"))
    json.dump(res, open(os.path.join(HERE, "runs", f"{name}.json"), "w"))


def run(name, kind, epochs, quick, stranger=False):
    print(f"\n== {name}", flush=True)
    p = mp.get_context("spawn").Process(target=job, args=(name, kind, epochs, quick, stranger))
    p.start(); p.join()
    if p.exitcode != 0:
        raise SystemExit(f"{name} failed")
    return json.load(open(os.path.join(HERE, "runs", f"{name}.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows, split = load_split(args.quick)
    print({k: len(v) for k, v in split.items()}, "device:", DEVICE)
    E = 1 if args.quick else None
    epochs = {"scratch": E or 12, "frozen": E or 8, "finetune": E or 10}

    runs = {kind: run(kind, kind, epochs[kind], args.quick) for kind in ["scratch", "frozen", "finetune"]}
    val_scores = {k: r["val"] for k, r in runs.items()}
    winner = max(val_scores, key=val_scores.get)
    print(f"\nbest on validation: {winner} ({val_scores[winner]:.1%}). now the test set, once:")
    results = {"val": val_scores, "winner": winner, "classes": CLASSES}
    for kind, r in runs.items():  # all three shown in the README; only the winner was chosen (by val)
        results[f"test_{kind}"] = r["test"]
        print(f"  {kind:8s} test exact {r['test']['exact']:.1%}  stage {r['test']['stage']:.1%}")
    shutil.copy(os.path.join(HERE, "runs", f"{winner}.pt"), os.path.join(HERE, "model.pt"))

    print("\n(stranger bananas: train without BananaImageBD, then test on all of it)")
    r = run("stranger_bananas", winner, epochs[winner], args.quick, stranger=True)
    results["stranger_bananas"] = r["test"]
    print(f"  stage accuracy on stranger bananas: {r['test']['stage']:.1%}")

    json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    log = [x for r in list(runs.values()) for x in r["log"]]
    json.dump(log, open(os.path.join(HERE, "training_log.json"), "w"), indent=1)
    print("saved model.pt, results.json, training_log.json")


if __name__ == "__main__":
    main()
