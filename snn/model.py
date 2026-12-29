"""The spiking network.

Every neuron is a leaky integrate-and-fire (LIF) neuron. It keeps a voltage that
leaks away over time. Incoming spikes push the voltage up or down. When it
reaches the threshold the neuron fires one spike and the voltage drops by 1.
"""

import torch
from torch import nn
from torch.nn import functional as F

THRESHOLD = 1.0


class Spike(torch.autograd.Function):
    """1 at or above the threshold, 0 below.

    A step has no useful slope to learn from, so training uses the slope of a
    smooth curve in its place. This is called a surrogate gradient.
    """

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= THRESHOLD).to(v.dtype)

    @staticmethod
    def backward(ctx, grad):
        (v,) = ctx.saved_tensors
        return grad / (1 + 5 * (v - THRESHOLD).abs()) ** 2


class LIF(nn.Module):
    def __init__(self, leak=0.8):
        super().__init__()
        self.raw = nn.Parameter(torch.logit(torch.tensor(leak)))

    @property
    def leak(self):
        """The share of its voltage a neuron keeps from one step to the next."""
        return torch.sigmoid(self.raw)

    def forward(self, current):
        leak, v, spikes, volts = self.leak, 0.0, [], []
        for now in current.float():  # one step at a time
            v = leak * v + now
            s = Spike.apply(v)
            volts.append(v)
            v = v - s * THRESHOLD
            spikes.append(s)
        return torch.stack(spikes), torch.stack(volts)


class SpikingNet(nn.Module):
    def __init__(self, maps1=12, maps2=32, hidden=128, dropout=0.0):
        super().__init__()
        self.config = {"maps1": maps1, "maps2": maps2, "hidden": hidden}
        # No biases: a neuron that receives no spikes does nothing at all.
        self.conv1 = nn.Conv2d(2, maps1, 5, stride=2, bias=False)       # 34 -> 15
        self.conv2 = nn.Conv2d(maps1, maps2, 5, stride=2, bias=False)   # 15 -> 6
        self.fc1 = nn.Linear(maps2 * 36, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, 10, bias=False)
        self.lif1, self.lif2, self.lif3, self.lif4 = LIF(), LIF(), LIF(), LIF()
        self.dropout = dropout
        with torch.no_grad():
            for layer, gain in ((self.conv1, 2.0), (self.conv2, 2.0), (self.fc1, 2.0), (self.fc2, 1.0)):
                layer.weight.mul_(gain)

    def forward(self, x):
        """x: spikes of shape (steps, batch, 2, 34, 34). Returns each layer's spikes."""
        steps, batch = x.shape[:2]

        def drop(s):  # the same neurons stay silent for the whole recording
            if not self.training or not self.dropout:
                return s
            return s * F.dropout(torch.ones_like(s[:1]), self.dropout)

        s1, _ = self.lif1(self.conv1(x.flatten(0, 1)).unflatten(0, (steps, batch)))
        s2, _ = self.lif2(self.conv2(s1.flatten(0, 1)).unflatten(0, (steps, batch)))
        s3, _ = self.lif3(self.fc1(drop(s2.flatten(2))))
        s4, volts = self.lif4(self.fc2(drop(s3)))
        return {"conv1": s1, "conv2": s2, "hidden": s3, "output": s4, "volts": volts}


def read_out(out, steps=None):
    """Score per digit: its spike count. The voltage left over breaks ties."""
    s, v = out["output"][:steps], out["volts"][:steps]
    return s.sum(0) + 0.01 * torch.tanh(v[-1] - s[-1])
