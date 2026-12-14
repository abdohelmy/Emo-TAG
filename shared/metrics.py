"""Span geometry and classification metrics shared by the evaluators."""

import numpy as np

TIMESTAMP_IOU_THRESHOLD = 0.70


def precision_recall_f1_from_counts(tp, fp, fn):
    """Return precision, recall, and F1 from non-negative counts."""
    tp = float(tp)
    fp = float(fp)
    fn = float(fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def clean_span(span):
    """Return finite, ordered boundaries as floats or None for an invalid span."""
    if span is None or len(span) != 2:
        return None

    try:
        start = float(span[0])
        end = float(span[1])
    except Exception:
        return None

    if not np.isfinite(start) or not np.isfinite(end):
        return None
    if end <= start:
        return None

    return (start, end)


def span_overlap_and_iou(span_a, span_b):
    a_start, a_end = span_a
    b_start, b_end = span_b

    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    iou = overlap / union if union > 0 else 0.0
    return overlap, iou


def match_segments_by_time(gold_segments, pred_segments):
    """Gold-anchored, monotonic, one-to-one maximum-overlap matching.

    A predicted segment is eligible only when it has positive temporal overlap
    with a gold segment. Dynamic programming maximizes total overlap, then number
    of matches, total IoU, and finally minimizes boundary error.
    """
    gold_entries = [
        (segment["index"], segment["span"])
        for segment in gold_segments
        if segment["span"] is not None
    ]
    pred_entries = [
        (segment["index"], segment["span"])
        for segment in pred_segments
        if segment["span"] is not None
    ]

    gold_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))
    pred_entries.sort(key=lambda item: (item[1][0], item[1][1], item[0]))

    memo = {}

    def better(a, b):
        # total_overlap, num_matches, total_iou, total_boundary_error, pairs
        if abs(a[0] - b[0]) > 1e-12:
            return a if a[0] > b[0] else b
        if a[1] != b[1]:
            return a if a[1] > b[1] else b
        if abs(a[2] - b[2]) > 1e-12:
            return a if a[2] > b[2] else b
        if abs(a[3] - b[3]) > 1e-12:
            return a if a[3] < b[3] else b
        return a

    def solve(gold_pos, pred_pos):
        key = (gold_pos, pred_pos)
        if key in memo:
            return memo[key]

        if gold_pos >= len(gold_entries) or pred_pos >= len(pred_entries):
            result = (0.0, 0, 0.0, 0.0, ())
            memo[key] = result
            return result

        best = solve(gold_pos + 1, pred_pos)
        best = better(best, solve(gold_pos, pred_pos + 1))

        gold_idx, gold_span = gold_entries[gold_pos]
        pred_idx, pred_span = pred_entries[pred_pos]
        overlap, iou = span_overlap_and_iou(gold_span, pred_span)
        start_error = abs(pred_span[0] - gold_span[0])
        end_error = abs(pred_span[1] - gold_span[1])

        if overlap > 0.0:
            (
                next_overlap,
                next_matches,
                next_iou,
                next_boundary_error,
                next_pairs,
            ) = solve(gold_pos + 1, pred_pos + 1)
            matched = (
                next_overlap + overlap,
                next_matches + 1,
                next_iou + iou,
                next_boundary_error + start_error + end_error,
                ((gold_idx, pred_idx),) + next_pairs,
            )
            best = better(best, matched)

        memo[key] = best
        return best

    return list(solve(0, 0)[4])


def timestamp_overlap_metrics(
    gold_segments,
    pred_segments,
    matched_pairs,
    raw_gold_span_count,
    iou_threshold=TIMESTAMP_IOU_THRESHOLD,
):
    """Average over all gold spans, counting unmatched spans as zero overlap."""
    if iou_threshold is None:
        iou_threshold = TIMESTAMP_IOU_THRESHOLD
    gold_by_index = {segment["index"]: segment for segment in gold_segments}
    pred_by_index = {segment["index"]: segment for segment in pred_segments}

    iou_sum = 0.0
    hits_at_threshold = 0
    for gold_idx, pred_idx in matched_pairs:
        gold_span = gold_by_index[gold_idx].get("span")
        pred_span = pred_by_index[pred_idx].get("span")
        if gold_span is None or pred_span is None:
            continue
        _, iou = span_overlap_and_iou(gold_span, pred_span)
        iou_sum += float(iou)
        hits_at_threshold += int(iou >= float(iou_threshold))

    gold_count = int(raw_gold_span_count)
    return {
        "iou_sum": iou_sum,
        "hits_at_threshold": int(hits_at_threshold),
        "gold": gold_count,
        "mean_iou": iou_sum / gold_count if gold_count > 0 else 0.0,
        "iou_at_threshold": (
            hits_at_threshold / gold_count
            if gold_count > 0
            else 0.0
        ),
    }
