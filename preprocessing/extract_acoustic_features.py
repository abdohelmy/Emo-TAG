"""Extract acoustic features from single-utterance JSONL, optionally aligning words and phones."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import parselmouth
from tqdm import tqdm

from preprocessing.common.acoustics import extract_features, rounded

TONE_RE = re.compile(r"\[tone\]\s*(.*?)(?=\s*,?\s*\[emotion\]|\Z)", re.IGNORECASE | re.DOTALL)
SPEECH_RE = re.compile(
    r'\[speech\]\s*(?:<[^>]+>\s*:\s*)?["“](.*?)["”]\s+from', re.IGNORECASE | re.DOTALL
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-field", default="target_text")
    parser.add_argument("--transcript-field", default=None)
    parser.add_argument(
        "--audio-field", default="audio_path", help="JSON field containing the audio path"
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Root directory for relative audio paths. If omitted, several likely roots are tried.",
    )
    parser.add_argument("--fallback-tone-field", default=None)
    parser.add_argument("--pitch-floor", type=float, default=75.0)
    parser.add_argument("--pitch-ceiling", type=float, default=600.0)
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--pause-min-ms", type=float, default=150.0)
    parser.add_argument("--voiced-min-ms", type=float, default=80.0)
    parser.add_argument("--skip-errors", action="store_true")
    parser.add_argument(
        "--phonetic-alignment",
        action="store_true",
        help="Use Montreal Forced Aligner to add word- and phone-level timestamps",
    )
    parser.add_argument("--mfa-command", default="mfa", help="Montreal Forced Aligner executable")
    parser.add_argument(
        "--mfa-dictionary",
        default="english_us_mfa",
        help="MFA pronunciation dictionary name or path",
    )
    parser.add_argument(
        "--mfa-acoustic-model", default="english_mfa", help="MFA acoustic model name or path"
    )
    parser.add_argument(
        "--mfa-g2p-model",
        default=None,
        help="Optional MFA G2P model name or path for out-of-vocabulary words",
    )
    parser.add_argument(
        "--mfa-num-jobs", type=int, default=None, help="Number of parallel MFA jobs"
    )
    parser.add_argument(
        "--mfa-work-dir", type=Path, default=None, help="Parent directory for temporary MFA files"
    )
    parser.add_argument(
        "--keep-mfa-files",
        action="store_true",
        help="Keep the generated MFA corpus and TextGrid files",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def short_id(record):
    record_id = str(record.get("id", "")).strip()
    dataset = str(record.get("dataset", "")).strip()
    split = str(record.get("split", "")).strip()
    if not record_id:
        raise ValueError("missing id")
    prefix = f"{dataset}_{split}_"
    return (
        record_id[len(prefix) :]
        if dataset and split and record_id.lower().startswith(prefix.lower())
        else record_id
    )


def tone(record, args):
    text = record.get(args.target_field)
    if isinstance(text, str):
        m = TONE_RE.search(text)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip(" ,")
    if args.fallback_tone_field and isinstance(record.get(args.fallback_tone_field), str):
        return re.sub(r"\s+", " ", record[args.fallback_tone_field]).strip(" ,")
    raise ValueError("tone not found")


def transcript(record, args):
    if (
        args.transcript_field
        and isinstance(record.get(args.transcript_field), str)
        and record[args.transcript_field].strip()
    ):
        return record[args.transcript_field].strip()
    text = record.get(args.target_field)
    if isinstance(text, str):
        m = SPEECH_RE.search(text)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
    return None


def normalized_alignment_transcript(text):
    return re.sub(
        r"\s+", " ", text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    ).strip()


def empty_alignment(status, reason):
    return dict(status=status, reason=reason, words=[], phones=[])


def parse_mfa_textgrid(path):
    grid = parselmouth.read(str(path))
    if not isinstance(grid, parselmouth.TextGrid):
        raise ValueError(f"not a TextGrid: {path}")

    words = []
    phones = []
    tier_count = int(parselmouth.praat.call(grid, "Get number of tiers"))
    for tier_index in range(1, tier_count + 1):
        name = str(parselmouth.praat.call(grid, "Get tier name", tier_index))
        name = re.sub(r"[\s_-]+", " ", name.lower()).strip()
        if re.search(r"\bphones?\b", name):
            key = "phone"
            target = phones
        elif re.search(r"\bwords?\b", name):
            key = "word"
            target = words
        else:
            continue
        interval_count = int(parselmouth.praat.call(grid, "Get number of intervals", tier_index))
        for interval_index in range(1, interval_count + 1):
            label = str(
                parselmouth.praat.call(grid, "Get label of interval", tier_index, interval_index)
            ).strip()
            if not label:
                continue
            target.append(
                {
                    key: label,
                    "start": rounded(
                        parselmouth.praat.call(
                            grid, "Get start time of interval", tier_index, interval_index
                        )
                    ),
                    "end": rounded(
                        parselmouth.praat.call(
                            grid, "Get end time of interval", tier_index, interval_index
                        )
                    ),
                }
            )

    words.sort(key=lambda x: (x["start"], x["end"]))
    phones.sort(key=lambda x: (x["start"], x["end"]))
    if not phones:
        raise ValueError("phone tier is missing or empty")
    return dict(status="aligned", words=words, phones=phones)


def resolve_audio_path(record, args):
    value = record.get(args.audio_field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty audio field: {args.audio_field}")

    raw = Path(value).expanduser()
    if raw.is_absolute():
        candidates = [raw]
    elif args.audio_root is not None:
        candidates = [args.audio_root.expanduser() / raw]
    else:
        candidates = [
            Path.cwd() / raw,
            args.input.parent / raw,
            args.input.parent.parent / raw,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    attempted = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"audio file not found for {value!r}; attempted:\n  {attempted}")


def run_mfa_alignment(args):
    if args.mfa_num_jobs is not None and args.mfa_num_jobs < 1:
        raise ValueError("--mfa-num-jobs must be at least 1")
    if shutil.which(args.mfa_command) is None:
        raise FileNotFoundError(
            f"MFA executable not found: {args.mfa_command!r}. "
            "Install Montreal Forced Aligner or set --mfa-command."
        )

    parent = None
    if args.mfa_work_dir is not None:
        parent = args.mfa_work_dir.expanduser().resolve()
        parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mfa_alignment_", dir=parent))
    corpus = work / "corpus"
    aligned = work / "aligned"
    corpus.mkdir()
    aligned.mkdir()
    line_by_key = {}
    results = {}

    try:
        with args.input.open(encoding="utf-8") as src:
            for line_number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    text = transcript(record, args)
                    if not text:
                        results[line_number] = empty_alignment("skipped", "transcript_not_found")
                        continue
                    text = normalized_alignment_transcript(text)
                    if not text:
                        results[line_number] = empty_alignment(
                            "skipped", "transcript_empty_after_normalization"
                        )
                        continue
                    audio_path = resolve_audio_path(record, args)
                    key = f"{line_number:09d}"
                    audio_link = corpus / f"{key}{audio_path.suffix.lower()}"
                    try:
                        audio_link.symlink_to(audio_path)
                    except OSError:
                        shutil.copy2(audio_path, audio_link)
                    (corpus / f"{key}.lab").write_text(text + "\n", encoding="utf-8")
                    line_by_key[key] = line_number
                except Exception as e:
                    results[line_number] = empty_alignment("failed", f"preparation_failed: {e}")

        if not line_by_key:
            return results

        command = [
            args.mfa_command,
            "align",
            str(corpus),
            args.mfa_dictionary,
            args.mfa_acoustic_model,
            str(aligned),
            "--clean",
        ]
        if args.mfa_g2p_model:
            command.extend(["--g2p_model_path", args.mfa_g2p_model])
        if args.mfa_num_jobs is not None:
            command.extend(["--num_jobs", str(args.mfa_num_jobs)])

        print(f"Running MFA alignment for {len(line_by_key)} records...")
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"MFA alignment failed with exit code {e.returncode}") from e

        grids = {
            path.stem: path
            for path in aligned.rglob("*")
            if path.is_file() and path.suffix.lower() == ".textgrid"
        }
        for key, line_number in line_by_key.items():
            path = grids.get(key)
            if path is None:
                results[line_number] = empty_alignment("failed", "textgrid_not_produced")
                continue
            try:
                results[line_number] = parse_mfa_textgrid(path)
            except Exception as e:
                results[line_number] = empty_alignment("failed", f"textgrid_parse_failed: {e}")
        return results
    finally:
        if args.keep_mfa_files:
            print(f"MFA files kept at: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    args = parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must be different files")
    if not 0 < args.pitch_floor < args.pitch_ceiling or min(args.frame_ms, args.hop_ms) <= 0:
        raise ValueError("Check pitch bounds, frame length and hop length")
    if not args.input.is_file():
        raise FileNotFoundError(f"input JSONL not found: {args.input}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; use --overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = sum(1 for x in args.input.open("rb") if x.strip())
    print(f"Input: {args.input}")
    print(f"Records: {total}")
    print(f"Audio field: {args.audio_field}")
    print(f"Audio root: {args.audio_root if args.audio_root is not None else 'auto-detect'}")
    alignments = {}
    if args.phonetic_alignment:
        alignments = run_mfa_alignment(args)
        aligned_count = sum(x.get("status") == "aligned" for x in alignments.values())
        skipped_count = sum(x.get("status") == "skipped" for x in alignments.values())
        alignment_failed_count = sum(x.get("status") == "failed" for x in alignments.values())
        print(
            f"Alignment: {aligned_count} aligned, {skipped_count} skipped, "
            f"{alignment_failed_count} failed"
        )
    written = failed = skipped = 0
    with args.input.open(encoding="utf-8") as src, args.output.open("w", encoding="utf-8") as dst:
        for line_number, line in enumerate(tqdm(src, total=total), 1):
            if not line.strip():
                continue
            record = None
            try:
                record = json.loads(line)
                audio_path = resolve_audio_path(record, args)
                text = transcript(record, args)
                out = dict(id=short_id(record), tone=tone(record, args))
                out["features"] = extract_features(
                    audio_path,
                    text,
                    frame_ms=args.frame_ms,
                    hop_ms=args.hop_ms,
                    pitch_floor=args.pitch_floor,
                    pitch_ceiling=args.pitch_ceiling,
                    pause_min_ms=args.pause_min_ms,
                    voiced_min_ms=args.voiced_min_ms,
                )
                if args.phonetic_alignment:
                    out["alignment"] = alignments.get(
                        line_number, empty_alignment("failed", "alignment_result_missing")
                    )
            except Exception as e:
                failed += 1
                if args.skip_errors:
                    skipped += 1
                    print(f"line {line_number}: {e}", file=sys.stderr)
                    continue
                out = {
                    "id": record.get("id") if isinstance(record, dict) else None,
                    "source_line": line_number,
                    "error": str(e),
                }
            dst.write(json.dumps(out, ensure_ascii=False, allow_nan=False) + "\n")
            written += 1
    print(f"Done: {written} written, {failed} failed, {skipped} skipped")


if __name__ == "__main__":
    main()
