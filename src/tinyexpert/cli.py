from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

from .model import Net, distill, one_hot
from .quantize import TinyModel, quantize
from .synth import make


def read(path: str) -> tuple[list[str], list[str | None]]:
    """JSON Lines with "text" and, optionally, "label"."""
    texts, labels = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
                texts.append(str(row["text"]))
                labels.append(row.get("label"))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path}:{number}: expected {{"text": ..., "label": ...}}') from exc
    return texts, labels


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="tinyexpert", description="Build tiny text classifiers that run offline.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="write synthetic training data")
    p.add_argument("out")
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--unlabelled", type=float, default=0.8, help="share of rows without a label")
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("build", help="train teachers, distill a student, quantize it")
    p.add_argument("data")
    p.add_argument("-o", "--out", default="model.npz")
    p.add_argument("--teachers", type=int, default=3)
    for name, text in (("eval", "measure accuracy on labelled data"), ("predict", "classify text")):
        p = sub.add_parser(name, help=text)
        p.add_argument("model")
        p.add_argument("data" if name == "eval" else "text")
    args = parser.parse_args(argv)
    try:
        if args.command == "sample":
            rng = random.Random(args.seed)
            rows = [{"text": t} if rng.random() < args.unlabelled else {"text": t, "label": l} for t, l in zip(*make(rng, args.count))]
            Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            print(f"Wrote {len(rows)} rows to {args.out}, {sum('label' in r for r in rows)} of them labelled")
        elif args.command == "build":
            texts, labels = read(args.data)
            known = [(t, l) for t, l in zip(texts, labels) if l is not None]
            names = sorted({l for _, l in known})
            if len(names) < 2:
                raise ValueError("need labelled rows for at least two classes")
            x, y = [t for t, _ in known], one_hot([l for _, l in known], names)
            print(f"Training {args.teachers} teachers on {len(x)} labelled rows...")
            teachers = [Net(names, 2 ** 15, 48, 96, seed).fit(x, y, epochs=40) for seed in range(args.teachers)]
            print(f"Distilling on {len(texts)} rows...")
            model = quantize(distill(teachers, texts, Net(names, 2 ** 11, 16, 24)))
            model.save(args.out)
            print(f"Wrote {args.out}, {Path(args.out).stat().st_size / 1024:.0f} KB")
        else:
            model = TinyModel.load(args.model)
            if args.command == "predict":
                label, p = model.predict([args.text])[0]
                print(f"{label}  {p:.2f}")
            else:
                texts, labels = read(args.data)
                rows = [(t, l) for t, l in zip(texts, labels) if l is not None]
                if not rows:
                    raise ValueError("no labelled rows to score")
                right = sum(g[0] == l for g, (_, l) in zip(model.predict([t for t, _ in rows]), rows))
                print(f"{right / len(rows):.1%} correct on {len(rows)} rows")
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"tinyexpert: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
