import main

GUIDE = "ATGCGTACGTAGCTAGCTAG"


def test_main_pam_workflow_displays_exact_match(monkeypatch, capsys):
    inputs = iter([GUIDE, "0"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    sequences = [{"id": "Gene_A", "sequence": GUIDE + "AGG"}]

    main.run_pam_aware_analysis(sequences)

    output = capsys.readouterr().out

    assert "Gene ID: Gene_A" in output
    assert "Strand: +" in output
    assert "PAM: AGG" in output
    assert "Mismatches: 0" in output
    assert "Similarity score: 100.0" in output
    assert "Biological risk: HIGH" in output


def test_main_pam_workflow_handles_no_match(monkeypatch, capsys):
    inputs = iter(["CCCCCCCCCCCCCCCCCCCC", "0"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    sequences = [{"id": "Gene_A", "sequence": GUIDE + "AGG"}]

    main.run_pam_aware_analysis(sequences)

    output = capsys.readouterr().out

    assert "No potential off-target sites found." in output
    assert "Potential sites: 0" in output


def test_main_pam_workflow_rejects_negative_mismatches(monkeypatch, capsys):
    inputs = iter([GUIDE, "-1"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    main.run_pam_aware_analysis([])

    output = capsys.readouterr().out

    assert "Invalid mismatch count" in output


def test_main_pam_workflow_rejects_non_integer_mismatches(monkeypatch, capsys):
    inputs = iter([GUIDE, "abc"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    main.run_pam_aware_analysis([])

    output = capsys.readouterr().out

    assert "Invalid mismatch count" in output


def test_main_pam_workflow_rejects_invalid_guide_length(monkeypatch, capsys):
    inputs = iter(["ATGCGTACGTAG", "0"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    main.run_pam_aware_analysis([])

    output = capsys.readouterr().out

    assert "Input error:" in output
    assert "exactly 20 bases" in output
