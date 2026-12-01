
import pytest

from src.biological.pam import (
    reverse_complement,
    find_pam_sites,
    is_valid_pam,
    filter_pam_sites,
)


# --------------------------------------------------
# Basic PAM validation tests
# --------------------------------------------------

def test_valid_ngg_pam():
    assert is_valid_pam("AGG") is True


def test_invalid_ngg_pam():
    assert is_valid_pam("AGA") is False


def test_custom_pam_pattern():
    assert is_valid_pam("TTT", "TTT") is True


def test_lowercase_pam():
    assert is_valid_pam("agg") is True


def test_invalid_dna_base():
    assert is_valid_pam("AXG") is False


def test_pam_length_mismatch():
    assert is_valid_pam("AG", "NGG") is False


def test_empty_pam_pattern():
    with pytest.raises(ValueError):
        is_valid_pam("AGG", "")


def test_invalid_pattern_code():
    with pytest.raises(ValueError):
        is_valid_pam("AGG", "XYZ")


def test_non_string_input():
    with pytest.raises(ValueError):
        is_valid_pam(123)


# --------------------------------------------------
# Reverse complement tests
# --------------------------------------------------

def test_reverse_complement():
    assert reverse_complement("ATGC") == "GCAT"


def test_reverse_complement_invalid_base():
    with pytest.raises(ValueError):
        reverse_complement("ATGX")


# --------------------------------------------------
# PAM site detection tests
# --------------------------------------------------

def test_forward_strand_detection():
    sequence = "A" * 20 + "AGG"

    results = find_pam_sites(sequence)

    assert len(results) == 1
    assert results[0]["strand"] == "+"
    assert results[0]["pam"] == "AGG"
    assert results[0]["start"] == 0
    assert results[0]["end"] == 23


def test_reverse_strand_detection():
    sequence = "CCA" + "A" * 20

    results = find_pam_sites(sequence)

    assert len(results) == 1
    assert results[0]["strand"] == "-"
    assert results[0]["pam"] == "TGG"
    assert results[0]["start"] == 0
    assert results[0]["end"] == 23


def test_no_pam_found():
    sequence = "A" * 30

    results = find_pam_sites(sequence)

    assert results == []


def test_find_pam_invalid_dna():
    with pytest.raises(ValueError):
        find_pam_sites("ATGCXYZ")


def test_zero_protospacer_length():
    with pytest.raises(ValueError):
        find_pam_sites("ATGC", protospacer_length=0)


def test_invalid_protospacer_length():
    with pytest.raises(ValueError):
        find_pam_sites("ATGC", protospacer_length="20")


def test_custom_pam_scanning():
    sequence = "C" * 20 + "TTT"

    results = find_pam_sites(sequence, pam_pattern="TTT")

    assert len(results) == 1
    assert results[0]["strand"] == "+"
    assert results[0]["pam"] == "TTT"


# --------------------------------------------------
# IUPAC PAM pattern tests
# --------------------------------------------------

def test_full_iupac_pam_pattern_support():
    assert is_valid_pam("AAG", "RAG") is True
    assert is_valid_pam("GAG", "RAG") is True
    assert is_valid_pam("CAG", "RAG") is False


def test_unknown_genomic_base_is_not_valid_pam():
    assert is_valid_pam("NAG", "RAG") is False
    assert is_valid_pam("NGG", "NGG") is False


def test_iupac_reverse_complement():
    assert reverse_complement("R") == "Y"
    assert reverse_complement("Y") == "R"
    assert reverse_complement("S") == "S"
    assert reverse_complement("W") == "W"


def test_reverse_strand_custom_iupac_pam():
    guide = "ATGCGTACGTAGCTAGCTAG"
    sequence = "CTC" + reverse_complement(guide)

    results = find_pam_sites(
        sequence,
        pam_pattern="RAG",
        protospacer_length=20,
    )

    reverse_results = [
        site for site in results if site["strand"] == "-"
    ]

    assert len(reverse_results) == 1
    assert reverse_results[0]["protospacer"] == guide
    assert reverse_results[0]["pam"] == "GAG"


def test_unknown_base_does_not_create_confirmed_ngg_site():
    sequence = "A" * 20 + "NGG"

    results = find_pam_sites(sequence, pam_pattern="NGG")

    assert results == []


# --------------------------------------------------
# PAM filtering and biological scoring tests
# --------------------------------------------------

def test_filter_pam_sites_exceeds_mismatch_limit():
    sequence = "A" * 18 + "CC" + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="A" * 20,
        max_mismatches=1,
    )

    assert results == []


def test_filter_pam_sites_reverse_strand():
    sequence = "CCA" + "A" * 20

    results = filter_pam_sites(
        sequence,
        guide_sequence="T" * 20,
    )

    assert len(results) == 1
    assert results[0]["strand"] == "-"
    assert results[0]["mismatches"] == 0


def test_filter_pam_sites_accepts_rna_guide():
    sequence = "T" * 20 + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="U" * 20,
    )

    assert len(results) == 1


def test_filter_pam_sites_rejects_wrong_guide_length():
    with pytest.raises(ValueError):
        filter_pam_sites(
            "A" * 20 + "AGG",
            guide_sequence="A" * 19,
        )


def test_filter_pam_sites_rejects_invalid_guide():
    with pytest.raises(ValueError):
        filter_pam_sites(
            "A" * 20 + "AGG",
            guide_sequence="A" * 19 + "X",
        )


def test_filter_pam_sites_rejects_negative_mismatch_limit():
    with pytest.raises(ValueError):
        filter_pam_sites(
            "A" * 20 + "AGG",
            guide_sequence="A" * 20,
            max_mismatches=-1,
        )


def test_filter_pam_sites_returns_similarity_score():
    sequence = "A" * 20 + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="A" * 20,
    )

    assert len(results) == 1
    assert results[0]["similarity_score"] == 100.0
    assert results[0]["biological_risk"] == "HIGH"


def test_filter_pam_sites_similarity_score_with_mismatch():
    sequence = "A" * 19 + "C" + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="A" * 20,
        max_mismatches=1,
    )

    assert len(results) == 1
    assert 0 <= results[0]["similarity_score"] < 100
    assert results[0]["mismatches"] == 1
    assert results[0]["biological_risk"] == "MEDIUM"


def test_filter_pam_sites_with_ambiguous_guide_base():
    sequence = "A" * 20 + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="A" * 19 + "N",
        max_mismatches=1,
    )

    assert len(results) == 1
    assert results[0]["similarity_score"] is None
    assert results[0]["biological_risk"] == "UNKNOWN"


def test_filter_pam_sites_with_custom_protospacer_length():
    sequence = "A" * 19 + "AGG"

    results = filter_pam_sites(
        sequence,
        guide_sequence="A" * 19,
        protospacer_length=19,
    )

    assert len(results) == 1
    assert results[0]["similarity_score"] is None
