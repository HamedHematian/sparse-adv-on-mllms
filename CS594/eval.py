import re
from sklearn.metrics import precision_recall_fscore_support


def compute_attack_metrics(orig_answers, attacked_answers, true_labels):
    orig_answers = list(orig_answers)
    attacked_answers = list(attacked_answers)
    true_labels = list(true_labels)

    n = len(true_labels)

    def parse_answer(value, name, index):
        if isinstance(value, str):
            text = value.strip().lower()

            if text in ("0", "1"):
                return int(text)

            match = re.match(r"^(yes|no)\b", text)
            if match:
                return int(match.group(1) == "yes")

        elif value is not None:
            try:
                if value == 0:
                    return 0
                if value == 1:
                    return 1
            except (TypeError, ValueError):
                pass

        raise ValueError(
            f"Invalid {name}[{index}]={value!r}; expected yes/no or 0/1."
        )

    original = [
        parse_answer(a, "orig_answers", i)
        for i, a in enumerate(orig_answers)
    ]
    labels = [
        parse_answer(a, "true_labels", i)
        for i, a in enumerate(true_labels)
    ]
    attacked = [
        original[i] if a is None
        else parse_answer(a, "attacked_answers", i)
        for i, a in enumerate(attacked_answers)
    ]

    def classification_scores(predictions):
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": sum(
                p == y for p, y in zip(predictions, labels)
            ) / n,
        }

    clean_correct = [
        p == y for p, y in zip(original, labels)
    ]
    flipped = [
        before != after
        for before, after in zip(original, attacked)
    ]

    n_clean_correct = sum(clean_correct)
    n_successful = sum(
        correct and flip
        for correct, flip in zip(clean_correct, flipped)
    )

    original_scores = classification_scores(original)
    attacked_scores = classification_scores(attacked)

    drops = {
        metric: original_scores[metric] - attacked_scores[metric]
        for metric in ("recall", "accuracy", "precision", "f1")
    }

    return {
        "ASR": (
            n_successful / n_clean_correct
            if n_clean_correct else float("nan")
        ),
        "flip_rate": sum(flipped) / n,
        "original": original_scores,
        "attacked": attacked_scores,
        "drop": drops,
        "n_samples": n,
        "n_clean_correct": n_clean_correct,
        "n_successful_attacks": n_successful,
        "n_flipped": sum(flipped),
    }


import re


def answers_to_binary(answers):
    
    labels = []

    for i, answer in enumerate(answers):
        matches = set(re.findall(r"\b(yes|no)\b", answer.lower()))

        if matches == {"yes"}:
            labels.append(1)
        elif matches == {"no"}:
            labels.append(0)
        else:
            raise ValueError(
                f"Ambiguous or missing yes/no at index {i}: {answer!r}"
            )

    return labels