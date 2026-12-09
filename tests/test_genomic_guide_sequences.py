from pathlib import Path
from src.genomics.fasta_parser import parse_fasta
from src.alignment.pam_aware import find_pam_aware_off_targets


GUIDE = "ATGCGTACGTAGCTAGCTAG"


def test_guide_search_across_multiple_genes(tmp_path):
    altered_guide = GUIDE[:-1] + "C"

    fasta_file = tmp_path / "genomic_dataset.fasta"
    fasta_file.write_text(
        f">Gene_001 Exact match\n{GUIDE}AGG\n"
        f">Gene_002 One mismatch\n{altered_guide}AGG\n"
        f">Gene_003 Invalid PAM\n{GUIDE}AGA\n"
    )

    sequences = parse_fasta(fasta_file)

    results = find_pam_aware_off_targets(
        sequences,
        GUIDE,
        max_mismatches=1,
    )

    assert len(results) == 2

    gene_ids = {result["gene_id"] for result in results}
    assert gene_ids == {"Gene_001", "Gene_002"}

    exact_match = next(
        result for result in results
        if result["gene_id"] == "Gene_001"
    )

    mismatch_match = next(
        result for result in results
        if result["gene_id"] == "Gene_002"
    )

    assert exact_match["mismatches"] == 0
    assert mismatch_match["mismatches"] == 1
    assert all(result["pam"] == "AGG" for result in results)


def test_guide_search_excludes_genes_without_matching_sites(tmp_path):
    fasta_file = tmp_path / "no_match.fasta"
    fasta_file.write_text(
        ">Gene_004 Invalid PAM\n"
        f"{GUIDE}AGA\n"
    )

    sequences = parse_fasta(fasta_file)

    results = find_pam_aware_off_targets(
        sequences,
        GUIDE,
        max_mismatches=0,
    )

    assert results == []


def test_sample_fasta_with_different_guide_sequences():
    fasta_file = Path(__file__).resolve().parents[1] / "data" / "sample.fasta"
    sequences = parse_fasta(fasta_file)

    exact_guide = "ATGCGTACGTAGCTAGCTAG"
    altered_guide = "ATGCGTACGTAGCTAGCTAC"
    different_guide = "GCTAGCTAGCATCGATCGAT"

    exact_results = find_pam_aware_off_targets(
        sequences, exact_guide, max_mismatches=3
    )
    altered_results = find_pam_aware_off_targets(
        sequences, altered_guide, max_mismatches=3
    )
    different_results = find_pam_aware_off_targets(
        sequences, different_guide, max_mismatches=3
    )

    assert len(exact_results) == 1
    assert exact_results[0]["gene_id"] == "Gene_004"
    assert exact_results[0]["risk"] == "HIGH"

    assert len(altered_results) == 1
    assert altered_results[0]["mismatches"] == 1
    assert altered_results[0]["risk"] == "MEDIUM"

    assert different_results == []
