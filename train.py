"""Train the spiking network on N-MNIST.

    python train.py

Needs the N-MNIST recordings in data/nmnist (see data/README.md).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from snn.data import SpikeData, load_nmnist
from snn.model import SpikingNet, read_out

ROOT = Path(__file__).parent


def move(x, reach=2):
    """Shift a batch by up to `reach` pixels, so the exact position matters less."""
    dx, dy = np.random.randint(-reach, reach + 1, 2)
    return torch.roll(x, (int(dy), int(dx)), (-2, -1))


@torch.no_grad()
def accuracy(model, data, batch=250):
    model.eval()
    right = 0
    for i in range(0, len(data), batch):
        x, y = data.batch(np.arange(i, min(i + batch, len(data))))
        right += (read_out(model(x)).argmax(1) == y).sum().item()
    return right / len(data)


def train(model, data, held_out, epochs, batch, lr, bf16, save):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(data) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * i / steps)))
    history, best = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        order = np.random.permutation(len(data))
        for n, i in enumerate(range(0, len(data) - batch + 1, batch), 1):
            x, y = data.batch(order[i : i + batch])
            with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
                out = model(move(x))
            # The right output neuron should fire the most. The second term
            # asks the hidden layers to stay quiet, since silence is free.
            loss = F.cross_entropy(out["output"].sum(0) * 0.5, y)
            quiet = sum(F.relu(out[k].mean() - 0.10) for k in ("conv1", "conv2", "hidden"))
            optimizer.zero_grad()
            (loss + quiet).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
            if n % 100 == 0:
                print(f"  {n:4d} loss {total / n:.3f} {time.time() - start:.0f}s", flush=True)
        score = accuracy(model, held_out)
        history.append({"epoch": epoch, "loss": total / n, "held_out_accuracy": score})
        print(f"epoch {epoch}: loss {total / n:.3f}, held-out {score:.2%}, {time.time() - start:.0f}s", flush=True)
        if score >= best:  # keep the best epoch, judged on the held-out recordings
            best = score
            torch.save({"config": model.config, "state": model.state_dict()}, save)
        Path(save).with_suffix(".json").write_text(json.dumps(history, indent=1) + "\n")
    return history


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=ROOT / "data" / "nmnist")
    a.add_argument("--epochs", type=int, default=10)
    a.add_argument("--batch", type=int, default=100)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--bf16", action="store_true", help="faster on recent Intel CPUs")
    a.add_argument("--save", type=Path, default=ROOT / "models" / "nmnist.pt")
    args = a.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    args.save.parent.mkdir(exist_ok=True)
    data = load_nmnist(args.data, "Train")
    # 5,000 training recordings are held out to pick the best epoch. The test
    # set is only used by evaluate.py, once training is finished.
    order = np.random.permutation(len(data))
    part = lambda i: SpikeData(data.packed[i], data.labels[i])
    train(SpikingNet(dropout=args.dropout), part(order[5000:]), part(order[:5000]),
          args.epochs, args.batch, args.lr, args.bf16, args.save)
