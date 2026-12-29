# Reading digits in spikes

A spiking neural network that reads handwritten digits recorded by an event camera. It is written in PyTorch and comes with a trained model, real recordings and a 3D web app that shows every spike.

![The web app reading a digit](results/app.png)

**[Try it in your browser](https://zittavictor.github.io/Spiking-Neural-Networks/)**. There is nothing to install.

## Run the web app on Windows

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. If the installer offers **Add python.exe to PATH**, tick it.
2. On this page, press the green **Code** button, then **Download ZIP**. Right-click the downloaded file and choose **Extract All**.
3. Open the extracted folder and double-click **start.bat**. If Windows shows a warning, choose **More info**, then **Run anyway**.
4. Your browser opens the app at <http://127.0.0.1:8000>.
5. To stop the app, press Ctrl+C in the black window or close it.

On macOS or Linux, run `python3 serve.py` instead. The app itself needs no Python packages.

## Results

Measured on all 10,000 N-MNIST test recordings, which the network never saw in training:

| Measure | Result |
|---|---|
| Recordings named correctly | 99.23% |
| Correct after half of the recording (150 ms) | 98.5% |
| Neurons silent at any step | 95.9% |

It has 159,000 connections and trained in about 20 minutes on a 4-core CPU. On drawings the simulated camera does the recording, which costs some accuracy: 97.5% on 3,000 MNIST test images recorded that way.

![Accuracy over time and the mistakes it makes](results/figures.png)

## How it works

An ordinary network passes numbers between its layers. A spiking network passes **spikes**: a neuron either fires at a given moment or it does not.

1. An event camera has no frames. Each pixel reports when it gets brighter or darker. A recording lasts about 300 milliseconds and holds about 4,200 of these events.
2. The events are sorted into 30 steps of 10 milliseconds and enter the network as spikes.
3. Every neuron is a **leaky integrate-and-fire** neuron. Spikes push its voltage up or down, the voltage leaks away over time, and at the threshold the neuron fires.
4. The layers hold 2,700, 1,152, 128 and 10 neurons. The first two look for shapes, like a convolutional network. The output neuron that fires most often is the answer.

A spike is all or nothing, so it has no slope to learn from. Training uses the slope of a smooth curve in its place, called a **surrogate gradient** (`Spike` in [`snn/model.py`](snn/model.py)).

When you draw your own digit, a simulated event camera records it. It slides the drawing along the same path as the real camera and turns each change in brightness into an event.

## Dataset

[`data/nmnist/sample`](data) contains 1,500 original N-MNIST recordings. Its [README](data/README.md) covers the format, the licence and where to get all 70,000.

## Train it yourself

Get the whole dataset first ([how](data/README.md#get-the-whole-dataset)), then:

```
pip install -r requirements.txt
python train.py        # add --bf16 on a recent Intel CPU
python evaluate.py     # measures accuracy and draws the figures
python build_site.py   # puts the new model into the web app
pytest
```

| File | Purpose |
|---|---|
| `snn/model.py` | The spiking neurons and the network |
| `snn/data.py` | Reading N-MNIST recordings |
| `snn/camera.py` | The simulated event camera |
| `train.py`, `evaluate.py` | Training and measurement |
| `docs/` | The web app: `js/snn.js` runs the network, `js/scene.js` draws it with three.js, `js/app.js` directs the film with GSAP |
| `build_site.py`, `serve.py` | Export the model to the web app, and show the app on your computer |

GitHub Pages cannot run Python, so the page runs the trained network in plain JavaScript. The tests check that it gives the same answers as PyTorch on all 200 recordings in the app.

## Credits

N-MNIST by [Orchard, Jayawant, Cohen and Thakor](https://doi.org/10.3389/fnins.2015.00437), shared under CC BY-SA 4.0. The web app uses [three.js](https://threejs.org) (MIT), [GSAP](https://gsap.com) (its [standard licence](https://gsap.com/standard-license)) and the [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk) typeface (SIL Open Font License).
