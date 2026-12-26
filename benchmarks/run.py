"""What each step costs and gains: distilling, quantizing and adapting.

All text is synthetic. Every number is the mean of several seeds.
Run: python benchmarks/run.py [--quick]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per process, set before numpy loads
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tinyexpert.model import Net, distill, one_hot
from tinyexpert.quantize import TinyModel, quantize
from tinyexpert.synth import LABELS, make

LABELLED, UNLABELLED, ADAPT = 150, 3000, 120


def accuracy(model, texts, labels):
    got = model.predict(texts)
    return float(np.mean([(g if isinstance(g, str) else g[0]) == l for g, l in zip(got, labels)]))


def one(seed):
    rng = random.Random(seed)
    x, y = make(rng, LABELLED)
    pool, _ = make(rng, UNLABELLED)
    test, truth = make(rng, 1500)
    teachers = [Net(LABELS, 2 ** 15, 48, 96, seed * 10 + i).fit(x, one_hot(y, LABELS), epochs=40) for i in range(3)]
    alone = Net(LABELS, 2 ** 11, 16, 24, seed).fit(x, one_hot(y, LABELS), epochs=60)
    student = distill(teachers, x + pool, Net(LABELS, 2 ** 11, 16, 24, seed))
    tiny = quantize(student)

    new_x, new_y = make(rng, ADAPT, "telecom")
    new_test, new_truth = make(rng, 1500, "telecom")
    full = copy.deepcopy(student).fit(new_x, one_hot(new_y, LABELS), epochs=30)
    adapted = copy.deepcopy(student).add_adapter(4).fit(new_x, one_hot(new_y, LABELS), epochs=60, lr=0.02)
    adapter = sum(a.size + b.size for a, b in adapted.lora.values())
    after = accuracy(adapted, new_test, new_truth)
    old_with_adapter = accuracy(adapted, test, truth)
    adapted.remove_adapter()

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.npz"
        tiny.save(path)
        size, loaded = path.stat().st_size, TinyModel.load(path)
    times = []
    for text in test[:400]:
        start = time.perf_counter()
        loaded.predict([text])
        times.append((time.perf_counter() - start) * 1000)
    return {
        "one teacher": accuracy(teachers[0], test, truth), "small model, labels only": accuracy(alone, test, truth),
        "small model, distilled": accuracy(student, test, truth), "distilled, 8-bit": accuracy(loaded, test, truth),
        "teacher_parameters": teachers[0].size, "student_parameters": student.size, "teacher_kb": teachers[0].size * 4 / 1024, "file_kb": size / 1024,
        "ms_per_message": float(np.median(times)),
        "new domain, before": accuracy(student, new_test, new_truth), "new domain, LoRA": after, "new domain, full fine-tune": accuracy(full, new_test, new_truth),
        "old domain, LoRA on": old_with_adapter, "old domain, LoRA removed": accuracy(adapted, test, truth), "old domain, full fine-tune": accuracy(full, test, truth),
        "adapter_parameters": adapter}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer seeds, and do not save results")
    quick = parser.parse_args().quick
    seeds = range(1, 3 if quick else 9)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, seeds))
    results = {"seeds": len(rows), "labelled": LABELLED, "unlabelled": UNLABELLED, "adaptation_examples": ADAPT,
               **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}
    print(json.dumps(results, indent=2))
    if not quick:
        (Path(__file__).parent / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert abs(results["distilled, 8-bit"] - results["small model, distilled"]) < 0.02
    assert results["new domain, LoRA"] > results["new domain, before"]
