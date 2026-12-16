import pytest

from src.genomics.fasta_parser import parse_fasta


def test_parse_multiple_gene_sequences(tmp_path):
    fasta_file = tmp_path / "multiple.fasta"
    fasta_file.write_text(
        ">Gene_001 Human gene\nATGCGT\n"
        ">Gene_002 Example gene\nGCTAGC\n"
    )

    result = parse_fasta(fasta_file)

    assert len(result) == 2
    assert result[0]["id"] == "Gene_001"
    assert result[0]["sequence"] == "ATGCGT"
    assert result[0]["length"] == 6
    assert result[1]["id"] == "Gene_002"


def test_parse_lowercase_sequence(tmp_path):
    fasta_file = tmp_path / "lowercase.fasta"
    fasta_file.write_text(">Gene_001\natgcgt\n")

    result = parse_fasta(fasta_file)

    assert result[0]["sequence"] == "ATGCGT"


def test_parse_sequence_with_n_base(tmp_path):
    fasta_file = tmp_path / "unknown_base.fasta"
    fasta_file.write_text(">Gene_001\nATGCN\n")

    result = parse_fasta(fasta_file)

    assert result[0]["sequence"] == "ATGCN"


def test_empty_sequence_raises_error(tmp_path):
    fasta_file = tmp_path / "empty_sequence.fasta"
    fasta_file.write_text(">Gene_001\n")

    with pytest.raises(ValueError, match="empty DNA sequence"):
        parse_fasta(fasta_file)


def test_invalid_base_raises_error(tmp_path):
    fasta_file = tmp_path / "invalid.fasta"
    fasta_file.write_text(">Gene_001\nATGX\n")

    with pytest.raises(ValueError, match="invalid DNA base"):
        parse_fasta(fasta_file)


def test_empty_fasta_file_raises_error(tmp_path):
    fasta_file = tmp_path / "empty.fasta"
    fasta_file.write_text("")

    with pytest.raises(ValueError, match="contains no sequences"):
        parse_fasta(fasta_file)


def test_missing_fasta_file_raises_error(tmp_path):
    fasta_file = tmp_path / "missing.fasta"

    with pytest.raises(FileNotFoundError):
        parse_fasta(fasta_file)


def test_malformed_fasta_file_raises_error(tmp_path):
    fasta_file = tmp_path / "malformed.fasta"
    fasta_file.write_text("This is not a FASTA file")

    with pytest.raises(ValueError):
        parse_fasta(fasta_file)
