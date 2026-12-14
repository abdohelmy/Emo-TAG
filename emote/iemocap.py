"""IEMOCAP uses Sessions 1–4 for training and Session 5 for testing."""

import re


def session_split(identifier):
    """Read the session from a directory name or an utterance ID, including prefixed IDs."""
    match = re.search(r"(?:^|_)Ses(?:sion)?0?([1-5])(?=[FM_]|$)", str(identifier), re.IGNORECASE)
    if match:
        return "test" if match[1] == "5" else "train"
    return None


def record_partition(record):
    event = record.get("event") or {}
    return (
        session_split(record.get("id"))
        or session_split(record.get("session"))
        or session_split(event.get("session"))
        or record.get("split")
        or event.get("split")
    )


def select_records(records, split):
    """Old manifests may label all five sessions as train. The session takes precedence."""
    if split not in {"train", "test", "all"}:
        raise ValueError("IEMOCAP split must be train, test or all")
    for record in records:
        event = record.get("event") or {}
        actual = record_partition(record) or "all"
        if split != "all" and actual != split:
            continue
        record["split"] = actual
        if event:
            event["split"] = actual
        yield record
