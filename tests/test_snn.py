import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluate import load_model
from snn.camera import record
from snn.data import SIZE, STEPS, parse_events, to_spikes, write_events
from snn.model import LIF, SpikingNet, read_out

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"


def test_events_survive_writing_and_reading():
    events = [3, 33], [0, 21], [1, 0], [299_999, 65_537]
    for wrote, read in zip(events, parse_events(write_events(*events))):
        assert list(read) == wrote


def test_events_land_in_the_right_step():
    spikes = to_spikes(*map(np.array, ([5, 5, 6], [7, 7, 8], [1, 1, 0], [10_000, 19_999, 400_000])))
    assert spikes.sum() == 1 and spikes[1, 1, 7, 5] == 1  # the last event is past the end


def test_neuron_leaks_and_fires():
    lif = LIF(0.5)
    spikes, volts = lif(torch.tensor([[0.8], [0.0], [0.9], [0.0]]))
    assert spikes.flatten().tolist() == [0, 0, 1, 0]
    assert volts.flatten().tolist() == pytest.approx([0.8, 0.4, 1.1, 0.05], abs=1e-5)


def test_silence_in_silence_out():
    out = SpikingNet()(torch.zeros(STEPS, 1, 2, SIZE, SIZE))
    assert all(out[k].sum() == 0 for k in ("conv1", "conv2", "hidden", "output"))


def test_learning_signal_reaches_every_layer():
    torch.manual_seed(0)
    net = SpikingNet()
    out = net((torch.rand(STEPS, 2, 2, SIZE, SIZE) < 0.5).float())
    out["output"].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in (net.conv1.weight, net.conv2.weight, net.fc1.weight, net.fc2.weight))


@pytest.fixture(scope="module")
def browser():
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    done = subprocess.run(["node", ROOT / "tests" / "run_site.mjs", DOCS], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_browser_network_matches_pytorch(browser):
    samples = json.loads((DOCS / "samples" / "samples.json").read_text())
    x = np.stack([to_spikes(*parse_events((DOCS / "samples" / s["file"]).read_bytes())) for s in samples], 1)
    with torch.no_grad():
        out = load_model()(torch.from_numpy(x).float())
    counts = out["output"].sum(0).numpy()
    assert [s["digit"] for s in browser["samples"]] == read_out(out).argmax(1).tolist()
    assert np.abs(counts - [s["counts"] for s in browser["samples"]]).max() <= 1


def test_browser_camera_matches_python(browser):
    row, column = np.mgrid[:28, :28]
    picture = np.exp(-((column - 12.3) ** 2) / 9 - (row - 14.1) ** 2 / 50)[None]  # a soft blob, as in run_site.mjs
    ours = Counter(tuple(e[1:4].tolist()) for e in record(picture))
    theirs = Counter(tuple(e[:3]) for e in browser["camera"])
    # Which pixels fire, and how often. Rounding may move a few events in time.
    assert (ours - theirs).total() + (theirs - ours).total() <= 0.02 * ours.total()
