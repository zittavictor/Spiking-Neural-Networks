"""Reading N-MNIST recordings.

Each recording is a .bin file made by an event camera. There are no frames: a
pixel reports an event when it gets brighter (ON) or darker (OFF). An event
takes 5 bytes: x, y, then 1 bit of polarity and 23 bits of time in microseconds.
"""

import zipfile
from pathlib import Path

import numpy as np
import torch

SIZE = 34          # the sensor is 34 x 34 pixels
STEPS = 30         # the network runs 30 steps ...
STEP_US = 10_000   # ... of 10 milliseconds each


def parse_events(raw):
    """Turn the bytes of a .bin file into arrays x, y, polarity (1 = ON) and time."""
    b = np.frombuffer(raw, dtype=np.uint8)
    b = b[: len(b) // 5 * 5].reshape(-1, 5).astype(np.int64)
    t = ((b[:, 2] & 127) << 16) | (b[:, 3] << 8) | b[:, 4]
    return b[:, 0], b[:, 1], b[:, 2] >> 7, t


def write_events(x, y, p, t):
    """The reverse of parse_events."""
    x, y, p, t = (np.asarray(a).astype(np.int64) for a in (x, y, p, t))
    return np.stack([x, y, (p << 7) | (t >> 16), (t >> 8) & 255, t & 255], 1).astype(np.uint8).tobytes()


def to_spikes(x, y, p, t):
    """Sort events into steps. A pixel either spikes in a step or it does not."""
    spikes = np.zeros((STEPS, 2, SIZE, SIZE), dtype=np.uint8)
    step = t // STEP_US
    keep = (step < STEPS) & (x < SIZE) & (y < SIZE)
    spikes[step[keep], p[keep], y[keep], x[keep]] = 1
    return spikes


class SpikeData(torch.utils.data.Dataset):
    """Recordings held in memory as packed bits, 8 pixels to a byte."""

    def __init__(self, packed, labels):
        self.packed = packed
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def batch(self, index):
        bits = np.unpackbits(self.packed[np.asarray(index)], axis=1)
        x = torch.from_numpy(bits).view(len(index), STEPS, 2, SIZE, SIZE)
        return x.transpose(0, 1).float(), self.labels[index]  # time first

    def __getitem__(self, i):
        x, y = self.batch([i])
        return x[:, 0], y[0]


def load_nmnist(folder, part):
    """Read the "Train" or "Test" recordings of N-MNIST, sorted by their number.

    `folder` holds either Train.zip and Test.zip or the same files unpacked. The
    result is kept in a small cache file, so this is only slow the first time.
    """
    folder = Path(folder)
    cache = folder / f"{part.lower()}.npz"
    if cache.exists():
        saved = np.load(cache)
        return SpikeData(saved["packed"], saved["labels"])
    if (folder / part).is_dir():
        files = [(p, p.read_bytes) for p in (folder / part).glob("[0-9]/*.bin")]
    elif (folder / f"{part}.zip").exists():
        archive = zipfile.ZipFile(folder / f"{part}.zip")
        files = [(Path(n), lambda n=n: archive.read(n)) for n in archive.namelist()
                 if n.endswith(".bin") and "__MACOSX" not in n]
    else:
        raise SystemExit(f"No {part} recordings in {folder}. See data/README.md for where to get them.")
    files.sort(key=lambda f: f[0].stem)
    labels = np.array([int(path.parent.name) for path, _ in files], dtype=np.uint8)
    packed = np.zeros((len(files), STEPS * 2 * SIZE * SIZE // 8), dtype=np.uint8)
    for i, (_, read) in enumerate(files):
        packed[i] = np.packbits(to_spikes(*parse_events(read())))
    np.savez(cache, packed=packed, labels=labels)
    return SpikeData(packed, labels)
