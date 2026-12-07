"""Draw train vs validation accuracy per epoch (training_curves.png).

    .venv/bin/python plot.py

When the train line keeps rising but the validation line stops (or drops),
the model is starting to memorise the training photos: that's overfitting.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
log = json.load(open(os.path.join(HERE, "training_log.json")))
names = {"scratch": "from scratch", "frozen": "pretrained, frozen", "finetune": "pretrained, fine-tuned"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, kind in zip(axes, names):
    rows = [r for r in log if r["model"] == kind]
    ep = [r["epoch"] for r in rows]
    ax.plot(ep, [r["train_acc"] * 100 for r in rows], color="#999", label="train")
    ax.plot(ep, [r["val_acc"] * 100 for r in rows], color="#1d1d1b", lw=2, label="validation")
    ax.set_title(names[kind], fontsize=11)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.25)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("accuracy (%)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "training_curves.png"), dpi=150)
print("wrote training_curves.png")
