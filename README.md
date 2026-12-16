# GeneWeaver

### GPU-Accelerated CRISPR Alignment Engine

GeneWeaver is a Python-based bioinformatics project designed to identify potential DNA sequence matches using computational alignment techniques. It includes PAM-aware CRISPR analysis and biological off-target scoring.

## Project Domain

- Bioinformatics
- High-Performance Computing
- Genomic Sequence Analysis

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| BioPython | FASTA sequence parsing |
| NumPy | Numerical computing |
| Pandas | Data processing |
| Streamlit | Web-based dashboard |
| Pytest | Automated testing |
| Numba CUDA | GPU acceleration |
| Dask | Distributed computing |

## Current Features

- FASTA genomic sequence parsing
- DNA sequence extraction and processing
- CPU-based sequence alignment
- Hamming distance mismatch detection
- PAM recognition on both DNA strands
- IUPAC nucleotide pattern support
- PAM-aware off-target detection
- RNA guide sequence support
- Position-weighted biological similarity scoring
- Biological risk classification
- CPU, Numba, CUDA and Dask engine support
- Performance benchmarking
- Automated unit testing

## Biological Processing

### PAM Recognition

- Support for all standard IUPAC nucleotide ambiguity codes (A, T, G, C, R, Y, S, W, K, M, B, D, H, V, N)

The biological PAM module (`src/biological/pam.py`) identifies PAM-compatible DNA sites.

Features include:

- Default PAM pattern: NGG
- Support for IUPAC nucleotide codes
- PAM detection on forward and reverse DNA strands
- Reverse-complement sequence handling
- Zero-based, end-exclusive genomic coordinates
- Configurable protospacer length
- Guide sequence filtering based on maximum allowed mismatches
- RNA guide support by converting U to T

### Biological Off-Target Scoring

- Scoring is available only for canonical 20-base DNA guide and protospacer sequences.
- Non-canonical or unavailable scoring results are classified as UNKNOWN.

The scoring module (`src/biological/scoring.py`) calculates a position-weighted similarity score between a guide sequence and a target protospacer.

The score ranges from 0 to 100.

The default scoring method applies increasing mismatch penalties towards the PAM-proximal end of the guide sequence.

- Matches contribute to a higher similarity score.
- Mismatches near the PAM-proximal end receive higher penalties.
- The default scoring weights increase from 1.0 to 2.0 across the 20-base sequence.
- Custom position weights can also be provided.

This is an initial MIT-inspired scoring approach. It is not an official MIT or CFD scoring implementation.

### Biological Risk Classification

Potential off-target matches are classified using their similarity scores.

| Similarity Score | Risk Classification |
|---|---|
| 95 to 100 | HIGH |
| 90 to below 95 | MEDIUM |
| Below 90 | LOW |
| Score unavailable | UNKNOWN |

The default thresholds are configurable project heuristics. They are not clinically validated biological risk thresholds.

## Project Structure

```text
GeneWeaver/
|-- data/
|   `-- sample.fasta
|-- src/
|   |-- alignment/
|   |-- biological/
|   |   |-- pam.py
|   |   `-- scoring.py
|   `-- genomics/
|       `-- fasta_parser.py
|-- benchmarks/
|   `-- benchmark.py
|-- tests/
|   |-- test_pam.py
|   |-- test_pam_aware.py
|   |-- test_scoring.py
|   |-- test_fasta_parser.py
|   |-- test_genomic_guide_sequences.py
|   `-- test_main_pam_workflow.py
|-- app.py
|-- main.py
|-- README.md
`-- requirements.txt

## Streamlit Web Dashboard

GeneWeaver includes a web-based dashboard built using Streamlit.

### Dashboard Features

- Upload genomic FASTA files.
- Enter a 20-base guide RNA sequence.
- Configure maximum mismatches.
- Configure PAM patterns.
- Run PAM-aware off-target analysis.
- View the number of genes analyzed and potential off-targets.
- Display biological risk classifications.
- View detailed off-target results in a table.
- Visualize risk distribution using a bar chart.
- Download analysis results as a CSV file.

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Run the Dashboard

Start the application using: python -m streamlit run app.py.

Open the local URL displayed in the terminal.

### Run Automated Tests

Run: python -m pytest -q.

### Project Limitations

- CUDA requires a compatible NVIDIA GPU and CUDA environment.
- CUDA tests may be skipped when a compatible GPU is unavailable.
- Biological scoring and risk classifications are experimental project heuristics, not clinically validated.
