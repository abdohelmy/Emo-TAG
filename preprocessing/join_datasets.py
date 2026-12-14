"""Combine JSONL annotations and write a training manifest for the merged file."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def merge(manifest, audio_root, output, output_config):
    datasets = json.loads(manifest.read_text())
    audio_root = audio_root.resolve()
    sources = {Path(ds["jsonl_path"]).resolve() for ds in datasets} | {manifest.resolve()}
    destinations = {output.resolve(), output_config.resolve()}
    if not datasets or sources & destinations or len(destinations) != 2:
        raise ValueError("Provide at least one dataset and distinct input and output paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    output_config.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent) as tmp, TemporaryDirectory(dir=output_config.parent) as cfg_tmp:
        merged = Path(tmp) / "records"
        with merged.open("w", encoding="utf-8") as dest:
            for ds in datasets:
                source = Path(ds["jsonl_path"])
                root = Path(ds.get("audio_root") or source.parent)
                with source.open(encoding="utf-8") as rows:
                    for line in rows:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        row.pop("instruction", None)
                        row.setdefault("dataset", ds["name"])
                        if row.get("audio_path"):
                            audio = (root / row["audio_path"]).resolve()
                            row["audio_path"] = audio.relative_to(audio_root).as_posix()
                            if not audio.is_file():
                                print(f"Missing audio file: {audio}")
                        dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count += 1
        config = Path(cfg_tmp) / "manifest"
        config.write_text(json.dumps([{"name": "ALL", "jsonl_path": str(output.resolve()),
                                       "audio_root": str(audio_root)}], indent=2) + "\n")
        merged.replace(output)
        config.replace(output_config)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/train_datasets.json"))
    parser.add_argument("--audio-root", type=Path, required=True, help="Common parent of the audio files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    args = parser.parse_args()
    count = merge(args.manifest, args.audio_root, args.output, args.output_config)
    print(f"Wrote {count} records to {args.output}")


if __name__ == "__main__":
    main()
