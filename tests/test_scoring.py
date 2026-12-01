import pytest

from src.biological.scoring import calculate_position_weighted_score


GUIDE = "A" * 20


def test_exact_match_scores_100():
    score = calculate_position_weighted_score(GUIDE, GUIDE)

    assert score == 100.0


def test_pam_proximal_mismatch_has_higher_penalty():
    distal_target = "C" + GUIDE[1:]
    proximal_target = GUIDE[:-1] + "C"

    distal_score = calculate_position_weighted_score(
        GUIDE, distal_target
    )
    proximal_score = calculate_position_weighted_score(
        GUIDE, proximal_target
    )

    assert proximal_score < distal_score


def test_multiple_mismatches_reduce_score():
    one_mismatch = "C" + GUIDE[1:]
    two_mismatches = "CC" + GUIDE[2:]

    one_score = calculate_position_weighted_score(
        GUIDE, one_mismatch
    )
    two_score = calculate_position_weighted_score(
        GUIDE, two_mismatches
    )

    assert two_score < one_score


def test_all_mismatches_score_zero():
    target = "C" * 20

    score = calculate_position_weighted_score(GUIDE, target)

    assert score == 0.0


def test_score_stays_within_zero_and_100():
    target = "C" + GUIDE[1:]

    score = calculate_position_weighted_score(GUIDE, target)

    assert 0 <= score <= 100


def test_custom_position_weights():
    custom_weights = [1.0] * 20
    target = "C" + GUIDE[1:]

    score = calculate_position_weighted_score(
        GUIDE,
        target,
        position_weights=custom_weights,
    )

    assert score == 95.0


def test_rejects_wrong_weight_count():
    with pytest.raises(ValueError):
        calculate_position_weighted_score(
            GUIDE,
            GUIDE,
            position_weights=[1.0, 2.0],
        )


def test_rejects_zero_weight():
    weights = [1.0] * 20
    weights[0] = 0

    with pytest.raises(ValueError):
        calculate_position_weighted_score(
            GUIDE,
            GUIDE,
            position_weights=weights,
        )



from src.biological.scoring import classify_biological_risk


@pytest.mark.parametrize(
    "score, expected",
    [
        (100, "HIGH"),
        (95, "HIGH"),
        (94.99, "MEDIUM"),
        (90, "MEDIUM"),
        (89.99, "LOW"),
        (50, "LOW"),
        (0, "LOW"),
    ],
)
def test_biological_risk_classification(score, expected):
    assert classify_biological_risk(score) == expected


def test_missing_similarity_score_returns_unknown():
    assert classify_biological_risk(None) == "UNKNOWN"


def test_custom_risk_thresholds():
    assert classify_biological_risk(
        85,
        high_threshold=90,
        medium_threshold=80,
    ) == "MEDIUM"


@pytest.mark.parametrize("score", [-1, 101, float("nan"), float("inf"), True])
def test_rejects_invalid_similarity_score(score):
    with pytest.raises(ValueError):
        classify_biological_risk(score)


def test_rejects_invalid_threshold_order():
    with pytest.raises(ValueError):
        classify_biological_risk(
            95,
            high_threshold=85,
            medium_threshold=90,
        )