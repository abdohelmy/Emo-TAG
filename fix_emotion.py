import json
import re
from pathlib import Path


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

    # already-normal
    "happy": "happiness",
    "happiness": "happiness",
    "sad": "sadness",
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
    # top-level emotion
    if "emotion" in record:
        record["emotion"] = normalize_emotion(record["emotion"])

    # target text
    if "final_target_text" in record and isinstance(record["final_target_text"], str):
        record["final_target_text"] = fix_target_text(record["final_target_text"])

    # single event
    if "event" in record and isinstance(record["event"], dict):
        if "emotion" in record["event"]:
            record["event"]["emotion"] = normalize_emotion(record["event"]["emotion"])

    # multiple events
    if "events" in record and isinstance(record["events"], list):
        for e in record["events"]:
            if isinstance(e, dict) and "emotion" in e:
                e["emotion"] = normalize_emotion(e["emotion"])

    return record


def fix_jsonl(input_path: Path, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue

            record = json.loads(line)
            record = fix_record(record)

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1

    print(f"Saved {n} fixed records to {output_path}")


if __name__ == "__main__":
    fix_jsonl(
        input_path=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_test.jsonl"),
        output_path=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_test_fixed.jsonl"),
    )