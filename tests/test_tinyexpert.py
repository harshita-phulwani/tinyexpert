import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tinyexpert import Net, TinyModel, quantize
from tinyexpert.cli import main
from tinyexpert.features import encode
from tinyexpert.model import distill, one_hot, softmax
from tinyexpert.synth import LABELS, make


def small(seed=0):
    return Net(["a", "b", "c"], 64, 5, 7, seed)


class Gradients(unittest.TestCase):
    def test_against_finite_differences(self):
        for temperature in (1.0, 2.0):
            net = small()
            net.params = {k: v.astype(np.float64) for k, v in net.params.items()}
            ids, starts = encode(["hello there", "bye", "hello bye bye"], 64)
            target = np.array([[0.7, 0.2, 0.1], [0, 1, 0], [0.3, 0.3, 0.4]])
            loss = lambda: -(target * np.log(softmax(net._forward(ids, starts)[2], temperature))).sum() / 3 * temperature ** 2
            grads = net.gradients(ids, starts, target, temperature)
            rows, g = grads.pop("emb")
            dense = np.zeros_like(net.params["emb"])
            dense[rows] = g
            grads["emb"] = dense
            rng = np.random.default_rng(0)
            for name, grad in grads.items():
                p = net.params[name]
                for _ in range(12):
                    at = (rng.choice(rows), rng.integers(p.shape[1])) if name == "emb" else tuple(rng.integers(n) for n in p.shape)
                    old = p[at]
                    p[at] = old + 1e-6
                    up = loss()
                    p[at] = old - 1e-6
                    down = loss()
                    p[at] = old
                    self.assertAlmostEqual((up - down) / 2e-6, grad[at], places=5, msg=name)


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(0)
        cls.x, cls.y = make(rng, 400)
        cls.test, cls.truth = make(rng, 400)
        cls.net = Net(LABELS, 2 ** 11, 16, 24).fit(cls.x, one_hot(cls.y, LABELS), epochs=25)

    def score(self, model):
        got = model.predict(self.test)
        return np.mean([(g if isinstance(g, str) else g[0]) == l for g, l in zip(got, self.truth)])

    def test_learns(self):
        self.assertGreater(self.score(self.net), 0.6)

    def test_distilled_student_agrees_with_its_teacher(self):
        student = distill([self.net], self.x, Net(LABELS, 2 ** 11, 8, 12, 5), epochs=25)
        self.assertGreater(np.mean([a == b for a, b in zip(student.predict(self.test), self.net.predict(self.test))]), 0.75)

    def test_eight_bits_barely_change_the_output(self):
        tiny = quantize(self.net)
        self.assertLess(abs(self.score(tiny) - self.score(self.net)), 0.03)
        self.assertLess(tiny.bytes, self.net.size * 1.5)

    def test_save_and_load(self):
        tiny = quantize(self.net)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.bin"
            tiny.save(path)
            np.testing.assert_array_equal(TinyModel.load(path).logits(self.test[:9]), tiny.logits(self.test[:9]))

    def test_adapter_starts_neutral_learns_alone_and_comes_off(self):
        net = copy.deepcopy(self.net)
        before, frozen = net.logits(self.test[:5]), {k: v.copy() for k, v in net.params.items()}
        net.add_adapter(4)
        np.testing.assert_allclose(net.logits(self.test[:5]), before)
        x, y = make(random.Random(3), 120, "telecom")
        net.fit(x, one_hot(y, LABELS), epochs=5)
        self.assertFalse(np.allclose(net.logits(self.test[:5]), before))
        np.testing.assert_allclose(net.merged().logits(self.test[:5]), net.logits(self.test[:5]), atol=1e-4)
        for name, value in frozen.items():
            np.testing.assert_array_equal(net.params[name], value)
        net.remove_adapter()
        np.testing.assert_array_equal(net.logits(self.test[:5]), before)


class Edges(unittest.TestCase):
    def test_empty_and_odd_text(self):
        self.assertEqual(small().predict([]), [])
        self.assertEqual(len(small().predict(["", "🙂", "नमस्ते"])), 3)

    def test_batching_does_not_change_answers(self):
        texts = make(random.Random(1), 20)[0]
        np.testing.assert_allclose(small().logits(texts, batch=3), small().logits(texts), atol=1e-5)

    def test_unknown_label(self):
        with self.assertRaises(ValueError):
            one_hot(["x"], ["a", "b"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            data, model = str(Path(d) / "d.jsonl"), str(Path(d) / "m.npz")
            self.assertEqual(main(["sample", data, "--count", "300", "--unlabelled", "0.5"]), 0)
            self.assertEqual(main(["build", data, "-o", model, "--teachers", "1"]), 0)
            self.assertEqual(main(["eval", model, data]), 0)
            self.assertEqual(main(["predict", model, "i cannot log in"]), 0)
            Path(data).write_text("[1]\n", encoding="utf-8")
            self.assertEqual(main(["build", data]), 2)
            self.assertEqual(main(["predict", data, "x"]), 2)


if __name__ == "__main__":
    unittest.main()
