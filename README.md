<p align="center"><img src="docs/hero.svg" alt="tinyexpert: big model knowledge, 41 KB on disk" width="100%"></p>

<p align="center">
<a href="https://github.com/harshita-phulwani/tinyexpert/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/harshita-phulwani/tinyexpert/actions/workflows/ci.yml/badge.svg"></a>
<img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square">
<img alt="dependencies: numpy" src="https://img.shields.io/badge/dependencies-numpy-2ea44f?style=flat-square">
<img alt="cost: free" src="https://img.shields.io/badge/cost-free-2ea44f?style=flat-square">
<img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square">
</p>

**A narrow job does not need a large model.** tinyexpert trains a group of larger classifiers, teaches a tiny one to copy them, squeezes it to 8 bits, and adapts it to new domains with a removable LoRA adapter. The result runs offline on a CPU, with NumPy as its only dependency.

## Results

<p align="center"><img src="docs/results.svg" alt="Bar chart: LoRA lifts accuracy in a new domain from 26 to 77 percent, and removing it restores 82 percent in the old one" width="100%"></p>

| Model | Accuracy | Size |
|---|---|---|
| One teacher | 81.3% | 6.0 MB |
| Small model, labels only | 80.6% | 130 KB |
| Small model, distilled | 81.8% | 130 KB |
| **Distilled, 8-bit** | **81.8%** | **41 KB** |

One message takes about 0.13 ms on a laptop CPU. These are means over 8 seeds, with 150 labelled and 3,000 unlabelled [synthetic messages](src/tinyexpert/synth.py).

**Distillation adds only about 1 point here.** The large size reduction is the real gain.

## Quick start

```sh
pip install git+https://github.com/harshita-phulwani/tinyexpert
tinyexpert sample data.jsonl
tinyexpert build data.jsonl -o model.npz
tinyexpert predict model.npz "i cannot log in"
```

Your own data is one JSON object per line. Rows without a label still help, because the teachers label them:

```json
{"text": "i was charged twice", "label": "billing"}
{"text": "the app is down again"}
```

## How it works

```mermaid
flowchart LR
  A[A few labelled rows] --> T[3 large teachers]
  U[Many unlabelled rows] --> D
  T -->|soft opinions| D[Distill] --> S[Small student]
  S --> Q[8-bit weights] --> F[model.npz]
  S --> L[LoRA adapter<br/>for a new domain]
```

Everything is written from scratch in NumPy: hashed features, backpropagation, Adam, distillation, LoRA and quantization. The gradients are checked against finite differences in the [tests](tests/test_tinyexpert.py).

<details>
<summary><b>Adapt a model from Python</b></summary>

```python
from tinyexpert.model import one_hot

student.add_adapter(rank=4)                       # freezes the original weights
student.fit(new_texts, one_hot(new_labels, student.labels), epochs=60, lr=0.02)
student.remove_adapter()                          # back to exactly the old model
```

</details>

## Limits

- It classifies short text. It is not a language model and does not generate anything.
- With the adapter on, accuracy in the old domain drops to 69%. Take it off for old traffic.
- The adapter is 26% of the model's size, because the model is so small.
- The word order inside a sentence is mostly ignored.

## Development

```sh
git clone https://github.com/harshita-phulwani/tinyexpert
cd tinyexpert
pip install -e .
python -m unittest discover -s tests
python benchmarks/run.py          # rewrites benchmarks/results.json
```

The parts: [model](src/tinyexpert/model.py), [quantize](src/tinyexpert/quantize.py), [features](src/tinyexpert/features.py).

## License

[MIT](LICENSE)
