
# Standard IUPAC nucleotide codes.
# N is a wildcard in a PAM pattern, but never a confirmed genomic base.
IUPAC_BASES = {
    "A": set("A"),
    "T": set("T"),
    "G": set("G"),
    "C": set("C"),
    "R": set("AG"),
    "Y": set("CT"),
    "S": set("GC"),
    "W": set("AT"),
    "K": set("GT"),
    "M": set("AC"),
    "B": set("CGT"),
    "D": set("AGT"),
    "H": set("ACT"),
    "V": set("ACG"),
    "N": set("ATGC"),
}

IUPAC_COMPLEMENTS = {
    "A": "T",
    "T": "A",
    "G": "C",
    "C": "G",
    "R": "Y",
    "Y": "R",
    "S": "S",
    "W": "W",
    "K": "M",
    "M": "K",
    "B": "V",
    "V": "B",
    "D": "H",
    "H": "D",
    "N": "N",
}


def is_valid_pam(pam_sequence, pam_pattern="NGG"):
    """Check a definite genomic PAM against an IUPAC pattern."""
    if not isinstance(pam_sequence, str) or not isinstance(pam_pattern, str):
        raise ValueError("PAM sequence and pattern must be strings")

    pam_sequence = pam_sequence.upper()
    pam_pattern = pam_pattern.upper()

    if not pam_pattern:
        raise ValueError("PAM pattern cannot be empty")

    invalid_codes = set(pam_pattern) - set(IUPAC_BASES)
    if invalid_codes:
        raise ValueError(
            f"Unsupported PAM pattern code(s): {', '.join(sorted(invalid_codes))}"
        )

    if len(pam_sequence) != len(pam_pattern):
        return False

    # A reference PAM must contain definite bases, not ambiguity symbols.
    if set(pam_sequence) - set("ATGC"):
        return False

    return all(
        base in IUPAC_BASES[code]
        for base, code in zip(pam_sequence, pam_pattern)
    )


def reverse_complement(sequence):
    """Return the reverse complement of a DNA/IUPAC sequence."""
    if not isinstance(sequence, str):
        raise ValueError("DNA sequence must be a string")

    sequence = sequence.upper()

    invalid_codes = set(sequence) - set(IUPAC_COMPLEMENTS)
    if invalid_codes:
        raise ValueError("Invalid DNA/IUPAC sequence")

    return "".join(
        IUPAC_COMPLEMENTS[base]
        for base in reversed(sequence)
    )


def find_pam_sites(sequence, pam_pattern="NGG", protospacer_length=20):
    """
    Find PAM-compatible sites on both DNA strands.

    Coordinates are zero-based and end-exclusive, relative to
    the original reference sequence.
    """
    if not isinstance(sequence, str):
        raise ValueError("DNA sequence must be a string")

    if (
        not isinstance(protospacer_length, int)
        or isinstance(protospacer_length, bool)
    ):
        raise ValueError("Protospacer length must be an integer")

    if protospacer_length <= 0:
        raise ValueError("Protospacer length must be positive")

    sequence = sequence.upper()

    if set(sequence) - set("ATGCN"):
        raise ValueError("Invalid DNA sequence")

    if not isinstance(pam_pattern, str) or not pam_pattern:
        raise ValueError("PAM pattern must be a non-empty string")

    pam_pattern = pam_pattern.upper()

    if set(pam_pattern) - set(IUPAC_BASES):
        raise ValueError("Invalid PAM pattern")

    pam_length = len(pam_pattern)
    reverse_pattern = reverse_complement(pam_pattern)

    results = []

    # Forward strand: protospacer followed by PAM.
    for i in range(protospacer_length, len(sequence) - pam_length + 1):
        pam_start = i
        pam_end = i + pam_length
        pam = sequence[pam_start:pam_end]

        if is_valid_pam(pam, pam_pattern):
            results.append({
                "strand": "+",
                "protospacer": sequence[i - protospacer_length:i],
                "pam": pam,
                "start": i - protospacer_length,
                "end": pam_end,
            })

    # Reverse strand: genomic PAM followed by protospacer.
    for i in range(0, len(sequence) - pam_length - protospacer_length + 1):
        pam = sequence[i:i + pam_length]

        if is_valid_pam(pam, reverse_pattern):
            protospacer_start = i + pam_length
            protospacer_end = protospacer_start + protospacer_length

            results.append({
                "strand": "-",
                "protospacer": reverse_complement(
                    sequence[protospacer_start:protospacer_end]
                ),
                "pam": reverse_complement(pam),
                "start": i,
                "end": protospacer_end,
            })

    return sorted(results, key=lambda site: site["start"])
