"""Normalize emotion names in JSONL records, event lists, and final target text."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

EMOTION_MAP = {
    # IEMOCAP
    "neu": "neutral",
    "fru": "frustration",
    "ang": "anger",
    "sad": "sadness",
    "hap": "happiness",
    "exc": "excitement",
    "sur": "surprise",
    "fea": "fear",
    "dis": "disgust",
    "oth": "other",
    "xxx": "unknown",
    # DFEW
    "1": "happiness",
    "2": "sadness",
    "3": "neutral",
    "4": "anger",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",
    # Full names and common aliases
    "happy": "happiness",
    "happiness": "happiness",
    "sadness": "sadness",
    "neutral": "neutral",
    "angry": "anger",
    "anger": "anger",
    "surprise": "surprise",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
}


def normalize_emotion(x):
    if x is None:
        return x
    key = str(x).strip().lower()
    return EMOTION_MAP.get(key, key)


def fix_target_text(text: str) -> str:
    def repl(match):
        raw = match.group(1).strip()
        return f"[emotion] {normalize_emotion(raw)}"

    return re.sub(
        r"\[emotion\]\s*([A-Za-z0-9_+-]+)",
        repl,
        text,
    )


def fix_record(record: dict) -> dict:
    if "emotion" in record:
        record["emotion"] = normalize_emotion(record["emotion"])

    if "final_target_text" in record and isinstance(record["final_target_text"], str):
        record["final_target_text"] = fix_target_text(record["final_target_text"])

    if "event" in record and isinstance(record["event"], dict):
        if "emotion" in record["event"]:
            record["event"]["emotion"] = normalize_emotion(record["event"]["emotion"])

    if "events" in record and isinstance(record["events"], list):
        for e in record["events"]:
            if isinstance(e, dict) and "emotion" in e:
                e["emotion"] = normalize_emotion(e["emotion"])

    return record


def fix_jsonl(input_path: Path, output_path: Path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be distinct")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        result = Path(tmp) / "normalized.jsonl"
        with input_path.open(encoding="utf-8") as source, result.open("w", encoding="utf-8") as out:
            for line in source:
                if line.strip():
                    record = fix_record(json.loads(line))
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
        result.replace(output_path)

    print(f"Saved {count} fixed records to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, nargs="?", default=Path("iemocap_test/iemocap_test.jsonl")
    )
    parser.add_argument("output", type=Path, nargs="?", help="Defaults to <input_stem>_fixed.jsonl")
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.stem}_fixed.jsonl")
    fix_jsonl(args.input, output)
