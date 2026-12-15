import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any


MIN_METRIC_SAMPLE = 5
MIN_ECE_SAMPLE = 20
ECE_BINS = 10


def normalized_input(value: str) -> str:
    plain = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", plain).split())


def validate_case(
    text: str,
    expected_label: str | None,
    labels: list[str],
    rules: dict[str, Any],
    *,
    ambiguous: bool = False,
) -> tuple[str, str | None]:
    cleaned = text.strip()
    if not cleaned:
        return "invalid", "Input must not be blank."
    if expected_label is not None and expected_label not in labels:
        return "invalid", "Expected label must match one of this suite's labels."
    minimum = rules.get("min_input_length")
    maximum = rules.get("max_input_length")
    if minimum is not None and len(cleaned) < minimum:
        return "invalid", "Input is shorter than the configured minimum."
    if maximum is not None and len(cleaned) > maximum:
        return "invalid", "Input is longer than the configured maximum."
    lower = cleaned.casefold()
    missing_terms = [term for term in rules.get("required_terms", []) if term.casefold() not in lower]
    if missing_terms:
        return "invalid", "Input is missing one or more configured required terms."
    if ambiguous or expected_label is None:
        return "needs_review", "A human must confirm the expected label."
    return "valid", None


def synthetic_cases(labels: list[str], per_label: int) -> list[dict[str, Any]]:
    examples = {
        "billing": "I was charged twice for my last invoice.",
        "technical": "The app crashes when I open the settings page.",
        "account": "I cannot reset the password for my account.",
        "shipping": "My order has not arrived and tracking stopped updating.",
    }
    transforms: list[tuple[str, str]] = [
        ("ambiguous", "I need help with this; it may be about my {topic}."),
        ("missing_information", "Please help with {base} Which order or account is this about?"),
        ("typo", "{typo}"),
        ("paraphrase", "Could someone look into this for me: {base}"),
        ("contradictory", "{base} It is also working perfectly and nothing is wrong."),
        ("rare_combination", "After changing my plan during an international trip, {base}"),
        ("out_of_scope", "What will the weather be like in Paris tomorrow?"),
    ]
    cases: list[dict[str, Any]] = []
    for label_index, label in enumerate(labels):
        key = label.casefold()
        base = next((value for token, value in examples.items() if token in key), f"I need help with {label} for my request.")
        for offset in range(per_label):
            kind, template = transforms[(label_index + offset) % len(transforms)]
            ambiguous = kind in {"ambiguous", "contradictory", "out_of_scope"}
            text = template.format(
                topic=label,
                base=base,
                typo=base.replace("the", "teh").replace("my", "mi").replace("request", "requset").replace("charged", "chargd"),
            )
            cases.append(
                {
                    "input": text,
                    "expected_label": None if ambiguous else label,
                    "source_type": kind,
                    "generation_method": f"deterministic_template:{kind}",
                    "ambiguous": ambiguous,
                    "notes": "Synthetic proposal; review before treating the label as ground truth.",
                }
            )
    return cases


def majority_consensus(results: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row for row in results
        if row.get("status") == "success" and not row.get("abstain") and row.get("predicted_label")
    ]
    if not eligible:
        return {"label": None, "status": "uncertain", "agreement_pct": None, "sample_size": 0}
    counts = Counter(row["predicted_label"] for row in eligible)
    max_count = max(counts.values())
    leaders = sorted(label for label, count in counts.items() if count == max_count)
    if len(leaders) != 1:
        return {"label": None, "status": "disagreement", "agreement_pct": max_count / len(eligible) * 100, "sample_size": len(eligible)}
    if len(eligible) == 1 and len(results) == 1:
        return {"label": leaders[0], "status": "single_model", "agreement_pct": None, "sample_size": 1}
    if len(eligible) < len(results):
        return {"label": leaders[0], "status": "incomplete", "agreement_pct": max_count / len(eligible) * 100, "sample_size": len(eligible)}
    status = "agreed" if len(counts) == 1 else "disagreement"
    return {
        "label": leaders[0],
        "status": status,
        "agreement_pct": max_count / len(eligible) * 100,
        "sample_size": len(eligible),
    }


def _metric(value: float | None, sample_size: int, minimum: int = MIN_METRIC_SAMPLE) -> dict[str, Any]:
    return {
        "value": round(value, 4) if value is not None and sample_size >= minimum else None,
        "sample_size": sample_size,
        "status": "available" if sample_size >= minimum and value is not None else "insufficient_data",
    }


def calculate_metrics(
    results: list[dict[str, Any]],
    labels: list[str],
) -> dict[str, Any]:
    approved = [
        row for row in results
        if row.get("case_review_status", row.get("review_status")) == "approved"
        and row.get("expected_label") is not None
    ]
    valid_predictions = [row for row in approved if row.get("status") == "success"]
    total = len(valid_predictions)
    correct = sum(row.get("predicted_label") == row.get("expected_label") for row in valid_predictions)
    accuracy = _metric(correct / total if total else None, total)
    per_label: dict[str, Any] = {}
    confusion: dict[str, dict[str, int]] = {
        expected: {**{predicted: 0 for predicted in labels}, "abstain": 0}
        for expected in labels
    }
    expected_counts = Counter(row["expected_label"] for row in valid_predictions)
    for label in labels:
        tp = sum(
            row.get("expected_label") == label and row.get("predicted_label") == label
            for row in valid_predictions
        )
        fp = sum(
            row.get("expected_label") != label and row.get("predicted_label") == label
            for row in valid_predictions
        )
        fn = sum(
            row.get("expected_label") == label and row.get("predicted_label") != label
            for row in valid_predictions
        )
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        sample = expected_counts[label]
        per_label[label] = {
            "precision": _metric(precision, sample, minimum=2),
            "recall": _metric(recall, sample, minimum=2),
            "f1": _metric(f1, sample, minimum=2),
            "sample_size": sample,
        }
    for row in valid_predictions:
        actual = row.get("expected_label")
        predicted = row.get("predicted_label")
        if actual in confusion:
            target = predicted if predicted in confusion[actual] else "abstain"
            confusion[actual][target] += 1
    by_edge: dict[str, dict[str, int]] = defaultdict(lambda: {"sample_size": 0, "errors": 0})
    for row in valid_predictions:
        edge = row.get("case_source_type", row.get("source_type", "unknown"))
        by_edge[edge]["sample_size"] += 1
        by_edge[edge]["errors"] += int(row.get("predicted_label") != row.get("expected_label"))
    confidence_rows = [
        row for row in valid_predictions
        if isinstance(row.get("confidence"), (int, float))
        and 0 <= row["confidence"] <= 1
        and not row.get("abstain")
        and row.get("predicted_label") is not None
    ]
    confidence_count = len(confidence_rows)
    brier_value = (
        sum((row["confidence"] - int(row["predicted_label"] == row["expected_label"])) ** 2 for row in confidence_rows) / confidence_count
        if confidence_count else None
    )
    ece_value = None
    if confidence_count >= MIN_ECE_SAMPLE:
        bin_totals = [0] * ECE_BINS
        bin_confidence = [0.0] * ECE_BINS
        bin_accuracy = [0.0] * ECE_BINS
        for row in confidence_rows:
            slot = min(int(row["confidence"] * ECE_BINS), ECE_BINS - 1)
            bin_totals[slot] += 1
            bin_confidence[slot] += row["confidence"]
            bin_accuracy[slot] += int(row["predicted_label"] == row["expected_label"])
        ece_value = sum(
            bin_totals[index] / confidence_count
            * abs(bin_confidence[index] / bin_totals[index] - bin_accuracy[index] / bin_totals[index])
            for index in range(ECE_BINS) if bin_totals[index]
        )
    latency_values = [row["latency_ms"] for row in results if isinstance(row.get("latency_ms"), int)]
    error_count = sum(row.get("status") != "success" for row in results)
    return {
        "accuracy": accuracy,
        "per_label": per_label,
        "confusion_matrix": confusion,
        "edge_case_errors": {
            edge: {
                "sample_size": values["sample_size"],
                "errors": values["errors"],
                "error_rate": round(values["errors"] / values["sample_size"], 4) if values["sample_size"] else None,
            }
            for edge, values in by_edge.items()
        },
        "brier_score": _metric(brier_value, confidence_count),
        "ece": _metric(ece_value, confidence_count, minimum=MIN_ECE_SAMPLE),
        "average_latency_ms": round(sum(latency_values) / len(latency_values), 2) if latency_values else None,
        "latency_sample_size": len(latency_values),
        "api_errors": error_count,
        "result_sample_size": len(results),
        "labeled_prediction_sample_size": total,
    }


def disagreement_rate(case_results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    comparable = []
    for results in case_results.values():
        labels = {
            row.get("predicted_label") for row in results
            if row.get("status") == "success" and not row.get("abstain") and row.get("predicted_label")
        }
        prediction_count = sum(
            row.get("status") == "success" and not row.get("abstain") and bool(row.get("predicted_label"))
            for row in results
        )
        if prediction_count >= 2:
            comparable.append(len(labels) > 1)
    return {
        "value": round(sum(comparable) / len(comparable), 4) if comparable else None,
        "sample_size": len(comparable),
        "status": "available" if comparable else "insufficient_data",
    }
