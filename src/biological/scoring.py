import math


GUIDE_LENGTH = 20

# Weights increase towards the PAM-proximal (3-prime) end.
DEFAULT_POSITION_WEIGHTS = tuple(
    1.0 + (position / (GUIDE_LENGTH - 1))
    for position in range(GUIDE_LENGTH)
)


def calculate_position_weighted_score(
    guide_sequence,
    protospacer_sequence,
    position_weights=None,
):
    """
    Calculate a position-weighted similarity score from 0 to 100.

    Higher mismatch penalties are applied near the PAM-proximal end.
    This is an initial MIT-inspired score, not an official MIT or CFD score.
    """
    if not isinstance(guide_sequence, str):
        raise ValueError("Guide sequence must be a string")

    if not isinstance(protospacer_sequence, str):
        raise ValueError("Protospacer sequence must be a string")

    guide_sequence = guide_sequence.upper().replace("U", "T")
    protospacer_sequence = protospacer_sequence.upper().replace("U", "T")

    valid_bases = set("ATGC")

    if set(guide_sequence) - valid_bases:
        raise ValueError("Guide sequence contains invalid DNA bases")

    if set(protospacer_sequence) - valid_bases:
        raise ValueError("Protospacer sequence contains invalid DNA bases")

    if len(guide_sequence) != GUIDE_LENGTH:
        raise ValueError("Guide sequence must contain exactly 20 bases")

    if len(protospacer_sequence) != GUIDE_LENGTH:
        raise ValueError("Protospacer sequence must contain exactly 20 bases")

    if position_weights is None:
        position_weights = DEFAULT_POSITION_WEIGHTS

    if not isinstance(position_weights, (list, tuple)):
        raise ValueError("Position weights must be a list or tuple")

    if len(position_weights) != GUIDE_LENGTH:
        raise ValueError("Exactly 20 position weights are required")

    for weight in position_weights:
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(
                "All position weights must be positive finite numbers"
            )

    total_weight = sum(position_weights)

    mismatch_penalty = sum(
        position_weights[index]
        for index, (guide_base, target_base) in enumerate(
            zip(guide_sequence, protospacer_sequence)
        )
        if guide_base != target_base
    )

    score = 100 * (1 - mismatch_penalty / total_weight)

    return round(max(0.0, min(100.0, score)), 2)


def classify_biological_risk(
    similarity_score,
    high_threshold=95.0,
    medium_threshold=90.0,
):
    """
    Classify biological off-target risk using a similarity score.

    HIGH: score >= high_threshold
    MEDIUM: medium_threshold <= score < high_threshold
    LOW: score < medium_threshold
    UNKNOWN: similarity score is unavailable.

    Thresholds are configurable project heuristics, not clinically
    validated biological risk thresholds.
    """
    if similarity_score is None:
        return "UNKNOWN"

    if (
        isinstance(similarity_score, bool)
        or not isinstance(similarity_score, (int, float))
        or not math.isfinite(similarity_score)
        or not 0 <= similarity_score <= 100
    ):
        raise ValueError("Similarity score must be a finite number from 0 to 100")

    if (
        isinstance(high_threshold, bool)
        or not isinstance(high_threshold, (int, float))
        or not math.isfinite(high_threshold)
        or isinstance(medium_threshold, bool)
        or not isinstance(medium_threshold, (int, float))
        or not math.isfinite(medium_threshold)
    ):
        raise ValueError("Risk thresholds must be finite numbers")

    if not 0 <= medium_threshold < high_threshold <= 100:
        raise ValueError(
            "Thresholds must satisfy 0 <= medium_threshold < high_threshold <= 100"
        )

    if similarity_score >= high_threshold:
        return "HIGH"

    if similarity_score >= medium_threshold:
        return "MEDIUM"

    return "LOW"