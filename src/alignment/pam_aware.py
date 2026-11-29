
from src.alignment.validation import (
    validate_guide_sequence,
    validate_max_mismatches,
    validate_gene_records,
)
from src.biological.pam import find_pam_sites


def find_pam_aware_off_targets(
    sequences,
    guide_sequence,
    max_mismatches=2,
    pam_pattern="NGG",
    protospacer_length=20,
):
    """
    Find PAM-compatible CRISPR off-target sites on both DNA strands.

    Coordinates are zero-based and end-exclusive, relative to the
    original reference DNA sequence.
    """

    guide_sequence = validate_guide_sequence(guide_sequence)
    max_mismatches = validate_max_mismatches(max_mismatches)
    sequences = validate_gene_records(sequences)

    if (
        not isinstance(protospacer_length, int)
        or isinstance(protospacer_length, bool)
        or protospacer_length <= 0
    ):
        raise ValueError("Protospacer length must be a positive integer")

    if len(guide_sequence) != protospacer_length:
        raise ValueError(
            f"Guide sequence must be exactly {protospacer_length} bases"
        )

    results = []

    for gene in sequences:
        dna = gene["sequence"]

        sites = find_pam_sites(
            dna,
            pam_pattern=pam_pattern,
            protospacer_length=protospacer_length,
        )

        for site in sites:
            target = site["protospacer"]

            mismatches = sum(
                guide_base != target_base
                for guide_base, target_base in zip(
                    guide_sequence, target
                )
            )

            if mismatches > max_mismatches:
                continue

            site_start = site["start"]
            site_end = site["end"]

            if site["strand"] == "+":
                protospacer_start = site_start
                protospacer_end = protospacer_start + protospacer_length
                pam_start = protospacer_end
                pam_end = site_end
            else:
                pam_start = site_start
                pam_end = pam_start + len(site["pam"])
                protospacer_start = pam_end
                protospacer_end = site_end

            results.append({
                "gene_id": gene["id"],
                "position": protospacer_start,
                "start": site_start,
                "end": site_end,
                "protospacer_start": protospacer_start,
                "protospacer_end": protospacer_end,
                "pam_start": pam_start,
                "pam_end": pam_end,
                "strand": site["strand"],
                "target": target,
                "pam": site["pam"],
                "mismatches": mismatches,
                "risk": (
                    "HIGH" if mismatches == 0
                    else "MEDIUM" if mismatches == 1
                    else "LOW"
                ),
            })

    return sorted(
        results,
        key=lambda result: (
            result["gene_id"],
            result["start"],
            result["strand"],
        ),
    )
