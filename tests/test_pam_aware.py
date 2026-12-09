import pytest
from src.alignment.pam_aware import find_pam_aware_off_targets
from src.biological.pam import reverse_complement


GUIDE = "ATGCGTACGTAGCTAGCTAG"


def test_forward_strand_exact_match():
    sequences = [{
        "id": "Gene_A",
        "sequence": GUIDE + "AGG",
    }]

    results = find_pam_aware_off_targets(
        sequences, GUIDE, max_mismatches=0
    )

    assert len(results) == 1
    assert results[0]["strand"] == "+"
    assert results[0]["target"] == GUIDE
    assert results[0]["pam"] == "AGG"
    assert results[0]["mismatches"] == 0
    assert results[0]["protospacer_start"] == 0
    assert results[0]["protospacer_end"] == 20
    assert results[0]["pam_start"] == 20
    assert results[0]["pam_end"] == 23
    assert results[0]["similarity_score"] == 100.0
    assert results[0]["risk"] == "HIGH"


def test_reverse_strand_exact_match():
    sequences = [{
        "id": "Gene_B",
        "sequence": "CCA" + reverse_complement(GUIDE),
    }]

    results = find_pam_aware_off_targets(
        sequences, GUIDE, max_mismatches=0
    )

    assert len(results) == 1
    assert results[0]["strand"] == "-"
    assert results[0]["target"] == GUIDE
    assert results[0]["pam"] == "TGG"
    assert results[0]["mismatches"] == 0
    assert results[0]["pam_start"] == 0
    assert results[0]["pam_end"] == 3
    assert results[0]["protospacer_start"] == 3
    assert results[0]["protospacer_end"] == 23



def test_one_mismatch_in_protospacer():
    altered = GUIDE[:-1] + "C"

    sequences = [{
        "id": "Gene_C",
        "sequence": altered + "AGG",
    }]

    results = find_pam_aware_off_targets(
        sequences, GUIDE, max_mismatches=1
    )

    assert len(results) == 1
    assert results[0]["mismatches"] == 1
    assert results[0]["similarity_score"] == 93.33
    assert results[0]["risk"] == "MEDIUM"


def test_rejects_invalid_pam():
    sequences = [{
        "id": "Gene_D",
        "sequence": GUIDE + "AGA",
    }]

    results = find_pam_aware_off_targets(sequences, GUIDE)

    assert results == []


def test_mismatch_limit_excludes_candidate():
    altered = "C" + GUIDE[1:]

    sequences = [{
        "id": "Gene_E",
        "sequence": altered + "AGG",
    }]

    results = find_pam_aware_off_targets(
        sequences, GUIDE, max_mismatches=0
    )

    assert results == []


def test_guide_must_have_twenty_bases():
    sequences = [{
        "id": "Gene_F",
        "sequence": "ATGCGTACGTAG",
    }]

    with pytest.raises(ValueError, match="exactly 20 bases"):
        find_pam_aware_off_targets(
            sequences, "ATGCGTACGTAG"
        )


def test_custom_pam_pattern():
    sequences = [{
        "id": "Gene_G",
        "sequence": GUIDE + "TTT",
    }]

    results = find_pam_aware_off_targets(
        sequences,
        GUIDE,
        max_mismatches=0,
        pam_pattern="TTT",
    )

    assert len(results) == 1
    assert results[0]["pam"] == "TTT"
