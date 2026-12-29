"""Put the trained network, its results and the sample recordings into docs/.

GitHub Pages cannot run Python, so the page runs the network in the visitor's
browser with docs/js/snn.js. Run this again after training a new model.
"""

import json
import shutil
from pathlib import Path

import numpy as np

from evaluate import load_model

ROOT = Path(__file__).parent
PER_DIGIT = 20


def export_model(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {n: t for n, t in model.state_dict().items() if n.endswith("weight")}
    info = {
        "config": model.config,
        "leaks": [lif.leak.item() for lif in (model.lif1, model.lif2, model.lif3, model.lif4)],
        "tensors": [{"name": n, "shape": list(t.shape)} for n, t in tensors.items()],
    }
    (folder / "model.json").write_text(json.dumps(info, indent=1) + "\n", newline="\n")
    weights = np.concatenate([t.numpy().ravel() for t in tensors.values()])
    (folder / "weights.bin").write_bytes(weights.astype("<f4").tobytes())


def export_samples(source, folder):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    samples = []
    for digit in range(10):
        for path in sorted((source / str(digit)).glob("*.bin"))[:PER_DIGIT]:
            shutil.copyfile(path, folder / path.name)
            samples.append({"file": path.name, "label": digit})
    (folder / "samples.json").write_text(json.dumps(samples) + "\n", newline="\n")


if __name__ == "__main__":
    export_model(load_model(), ROOT / "docs" / "model")
    shutil.copyfile(ROOT / "results" / "test.json", ROOT / "docs" / "model" / "results.json")
    export_samples(ROOT / "data" / "nmnist" / "sample" / "test", ROOT / "docs" / "samples")
    print("Built docs/. To see it: python serve.py")
