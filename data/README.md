# The recordings

This project uses [N-MNIST](https://www.garrickorchard.com/datasets/n-mnist), the spiking version of MNIST. An event camera was moved in three quick movements in front of each of the 70,000 MNIST digits. It has no frames: each pixel reports an event when it gets brighter or darker.

## What is included

`nmnist/sample/` holds 1,500 original recordings, sorted into a folder per digit:

- `train/`: 1,000 recordings, 100 of each digit
- `test/`: 500 recordings, 50 of each digit

A file's name is the number of its image in MNIST, starting at 1. The whole dataset is 1.7 GB, which is too large for GitHub.

## File format

Each event takes 5 bytes: x (8 bits), y (8 bits), polarity (1 bit, 1 = brighter) and time in microseconds (23 bits). `parse_events` in `snn/data.py` reads them:

```python
from snn.data import parse_events
x, y, polarity, time = parse_events(open("data/nmnist/sample/test/7/00001.bin", "rb").read())
```

## Get the whole dataset

You only need it to train or measure the network yourself.

1. Download `Train.zip` and `Test.zip` from [Mendeley Data](https://data.mendeley.com/datasets/468j46mzdv/1).
2. Put both files in `data/nmnist/`. There is no need to unzip them.

## Source and licence

Garrick Orchard, Ajinkya Jayawant, Gregory Cohen and Nitish Thakor. [Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades](https://doi.org/10.3389/fnins.2015.00437). Frontiers in Neuroscience, 2015.

N-MNIST is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The recordings here and in `docs/samples/` are unchanged and under the same licence. The full set used for training came from an [unpacked copy on Hugging Face](https://huggingface.co/datasets/Blackrose900/N-MNIST).
