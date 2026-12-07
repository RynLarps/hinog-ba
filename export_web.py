"""Turn model.pt into web/model.onnx so the web page can run it in the browser.

    .venv/bin/python export_web.py
"""
import json, os
import numpy as np
import torch
import train

HERE = os.path.dirname(os.path.abspath(__file__))
results = json.load(open(os.path.join(HERE, "results.json")))
kind = results["winner"]
net = train.small_cnn() if kind == "scratch" else train.mobilenet(freeze=False)
net.load_state_dict(torch.load(os.path.join(HERE, "model.pt"), map_location="cpu"))
net.eval()


class WithSoftmax(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).softmax(1)


model = WithSoftmax(net).eval()
out = os.path.join(HERE, "web", "model.onnx")
x = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, x, out, input_names=["image"], output_names=["probs"],
                  opset_version=17, dynamo=False)

# check the browser copy gives the same answer as PyTorch
import onnxruntime as ort
a = model(x).detach().numpy()
b = ort.InferenceSession(out).run(None, {"image": x.numpy()})[0]
print("max difference vs pytorch:", float(np.abs(a - b).max()))
json.dump({"classes": train.CLASSES, "mean": train.MEAN, "std": train.STD},
          open(os.path.join(HERE, "web", "labels.json"), "w"))
print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")
