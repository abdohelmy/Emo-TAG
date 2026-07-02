#!/usr/bin/env python3
import json
from pathlib import Path, PurePosixPath
from collections import Counter


COMMON_AUDIO_ROOT = Path("/scratch/project_465002706/abdelram/data")

DATASETS = [
    {
        "name": "IEMOCAP",
        "jsonl_path": "/scratch/project_465002706/abdelram/data/iemocap_final_Gold/iemocap_train.jsonl",
    },
    {
        "name": "MAFW",
        "jsonl_path": "/scratch/project_465002706/abdelram/data/MAFW_GOLD/mafw_train_audio_timeline_qwen_wer.jsonl",
    },
    {
        "name": "MELD",
        "jsonl_path": "/scratch/project_465002706/abdelram/data/MELD_GOLD_train_final_tone_batch/meld_hybrid_pause_aware_audio_timeline.jsonl",
    },
    {
        "name": "DFEW",
        "jsonl_path": "/scratch/project_465002706/abdelram/data/DFEW_GOLD/dfew_train_audio_timeline_qwen_wer.jsonl",
    },
    {
        "name": "Emov-DB",
        "jsonl_path": "/scratch/project_465002706/abdelram/data/emovdb_GOLD/emovdb_all_hybrid_pause_aware_audio_timeline.jsonl",
    },
]

OUTPUT_JSONL = "/scratch/project_465002706/abdelram/data/all_datasets_train.jsonl"
OUTPUT_CONFIG = "/scratch/project_465002706/abdelram/data/all_datasets_train_config.json"


def normalize_audio_path(audio_path: str, audio_root: Path) -> str:
    """
    Convert audio_path to be relative to COMMON_AUDIO_ROOT.

    Examples:
    /scratch/project_465002706/abdelram/data/MELD/file.wav
    -> MELD/file.wav

    MELD/file.wav
    -> MELD/file.wav
    """
    if not audio_path:
        return audio_path

    audio_path = str(audio_path).strip()
    p = Path(audio_path)

    if p.is_absolute():
        try:
            return p.relative_to(audio_root).as_posix()
        except ValueError:
            raise ValueError(
                f"Audio path is absolute but not under audio_root:\n"
                f"  audio_path: {audio_path}\n"
                f"  audio_root: {audio_root}"
            )

    # Keep relative paths relative, but normalize slashes like ./x or a//b.
    return PurePosixPath(audio_path).as_posix()


def main():
    output_path = Path(OUTPUT_JSONL)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    total = 0
    missing_audio_paths = 0
    missing_audio_files = 0

with output_path.open("w", encoding="utf-8") as fout:
    for ds in DATASETS:
        dataset_name = ds["name"]
        jsonl_path = Path(ds["jsonl_path"])

        if not jsonl_path.exists():
            raise FileNotFoundError(f"Missing JSONL file: {jsonl_path}")

        with jsonl_path.open("r", encoding="utf-8") as fin:
            for line_idx, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue

                row = json.loads(line)

                # Keep all fields, but remove instruction.
                row.pop("instruction", None)

                # Make sure dataset field is present.
                row["dataset"] = row.get("dataset", dataset_name)

                if "audio_path" not in row or not row["audio_path"]:
                    missing_audio_paths += 1
                else:
                    row["audio_path"] = normalize_audio_path(
                        row["audio_path"],
                        COMMON_AUDIO_ROOT,
                    )

                    full_audio_path = COMMON_AUDIO_ROOT / row["audio_path"]
                    if not full_audio_path.exists():
                        missing_audio_files += 1
                        print(
                            f"[WARN] Missing audio file: {full_audio_path} "
                            f"from {jsonl_path}:{line_idx}"
                        )

                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

                counts[row["dataset"]] += 1
                total += 1

    config = [
        {
            "name": "ALL",
            "jsonl_path": str(output_path),
            "audio_root": str(COMMON_AUDIO_ROOT),
        }
    ]

    with open(OUTPUT_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Merged JSONL: {OUTPUT_JSONL}")
    print(f"Config JSON:   {OUTPUT_CONFIG}")
    print(f"Total rows:    {total}")
    print("\nRows per dataset:")
    for name, count in counts.items():
        print(f"  {name}: {count}")

    if missing_audio_paths:
        print(f"\n[WARN] Rows missing audio_path: {missing_audio_paths}")

    if missing_audio_files:
        print(f"[WARN] Audio files not found under {COMMON_AUDIO_ROOT}: {missing_audio_files}")


if __name__ == "__main__":
    main()