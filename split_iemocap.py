"""Split IEMOCAP JSONL annotations, reserving Session 05 for testing."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def split(source, train, test):
    if len({p.resolve() for p in (source, train, test)}) != 3:
        raise ValueError("Input and output paths must be distinct")
    for path in (train, test):
        path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=train.parent) as a, TemporaryDirectory(dir=test.parent) as b:
        training, testing = Path(a) / "train", Path(b) / "test"
        with source.open(encoding="utf-8") as rows, training.open("w", encoding="utf-8") as tr, testing.open("w", encoding="utf-8") as te:
            for line in rows:
                if line.strip():
                    dest = te if json.loads(line).get("id", "").startswith("Ses05") else tr
                    dest.write(line.rstrip("\n") + "\n")
        training.replace(train)
        testing.replace(test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "train", "test"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    split(args.input, args.train, args.test)
