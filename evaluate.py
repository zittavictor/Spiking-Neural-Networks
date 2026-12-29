"""Measure the trained network on the N-MNIST test set.

Writes results/test.json and results/figures.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from snn.data import STEP_US, STEPS, load_nmnist
from snn.model import SpikingNet, read_out

ROOT = Path(__file__).parent


def load_model(path=ROOT / "models" / "nmnist.pt"):
    saved = torch.load(path, map_location="cpu")
    model = SpikingNet(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.eval()


@torch.no_grad()
def measure(model, data, batch=250):
    right = np.zeros(STEPS)
    confusion = np.zeros((10, 10), dtype=int)  # row: true digit, column: answer
    spikes = neurons = 0
    for i in range(0, len(data), batch):
        x, y = data.batch(np.arange(i, min(i + batch, len(data))))
        out = model(x)
        for k in range(1, STEPS + 1):
            answer = read_out(out, k).argmax(1)
            right[k - 1] += (answer == y).sum().item()
        np.add.at(confusion, (y.numpy(), answer.numpy()), 1)
        for name in ("conv1", "conv2", "hidden", "output"):
            spikes += out[name].sum().item()
            neurons += out[name].numel()
    return {
        "recordings": len(data),
        "accuracy": right[-1] / len(data),
        "silent": 1 - spikes / neurons,
        "accuracy_by_ms": [{"ms": (k + 1) * STEP_US // 1000, "accuracy": r / len(data)} for k, r in enumerate(right)],
        "confusion": confusion.tolist(),
    }


def draw(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, line = "#0a3c40", "#e0523a"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    curve = results["accuracy_by_ms"]
    left.plot([p["ms"] for p in curve], [100 * p["accuracy"] for p in curve], color=line, linewidth=2)
    left.set(title="Accuracy by how much it has seen", xlabel="Milliseconds", ylabel="Correct (%)", ylim=(0, 102), xlim=(0, 305))
    left.spines[["top", "right"]].set_visible(False)
    left.grid(axis="y", color="#d7e3e2")
    left.set_axisbelow(True)
    wrong = np.array(results["confusion"])
    np.fill_diagonal(wrong, 0)
    right.imshow(wrong, cmap="Oranges")
    for (row, column), n in np.ndenumerate(wrong):
        if n:
            right.text(column, row, n, ha="center", va="center", color="white" if n > wrong.max() * 0.6 else ink)
    right.set(title=f"The {wrong.sum()} mistakes", xlabel="Answer", ylabel="Digit", xticks=range(10), yticks=range(10))
    figure.savefig(path, dpi=160)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=ROOT / "data" / "nmnist")
    args = a.parse_args()
    results = measure(load_model(), load_nmnist(args.data, "Test"))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "test.json").write_text(json.dumps(results, indent=1) + "\n")
    draw(results, ROOT / "results" / "figures.png")
    print(f"Accuracy on {results['recordings']:,} test recordings: {results['accuracy']:.2%}")
    print(f"Neurons silent at any step: {results['silent']:.1%}")
