\# GeneWeaver Benchmark Results



\*\*Date:\*\* December 9, 2026  

\*\*Branch:\*\* Ramya  

\*\*Benchmark:\*\* CPU vs Numba vs Dask vs CUDA



\## 1. Test Environment



\- Python: 3.14.3

\- Operating System: Windows

\- GPU: NVIDIA CUDA GPU not available

\- Iterations per engine: 20

\- Sequence length: 50,000 bases per gene

\- Dataset generation: Reproducible synthetic DNA sequences



\## 2. Dataset Sizes



| Dataset | Genes | Total DNA Bases |

|---|---:|---:|

| Small | 3 | 150,000 |

| Medium | 10 | 500,000 |

| Large | 25 | 1,250,000 |



\## 3. Benchmark Results



Execution times in milliseconds (ms).



| Dataset | Engine | Average | Median |

|---|---|---:|---:|

| Small | CPU | 265.69 | 262.11 |

| Small | Numba | 178.71 | 167.85 |

| Small | Dask | 292.15 | 283.06 |

| Medium | CPU | 944.02 | 898.35 |

| Medium | Numba | 738.33 | 721.97 |

| Medium | Dask | 1431.52 | 1187.20 |

| Large | CPU | 4349.11 | 2316.41 |

| Large | Numba | 1377.77 | 1339.89 |

| Large | Dask | 2359.79 | 2363.87 |



\## 4. Performance Analysis



\### Numba

\- Small dataset: 1.56x faster than CPU.

\- Medium dataset: 1.24x faster than CPU.

\- Large dataset: 1.73x faster than CPU.

\- Numba achieved the best median execution time in all three tests.



\### Dask

\- Small dataset: 1.08x slower than CPU.

\- Medium dataset: 1.32x slower than CPU.

\- Large dataset: 1.02x slower than CPU.

\- Dask overhead affected performance in these tested workloads.



\### CUDA

\- CUDA benchmarking was skipped because an NVIDIA CUDA GPU was unavailable on the local system.

\- CUDA performance requires testing on a compatible GPU.



\## 5. Correctness Validation



\- Warm-up and correctness checks passed for all available engines.

\- CPU, Numba, and Dask returned identical matching results.

\- Small dataset: 15 potential matches.

\- Medium dataset: 47 potential matches.

\- Large dataset: 110 potential matches.



\## 6. Conclusion



Numba performed better than the CPU baseline across all three dataset sizes. Its largest measured improvement was 1.73x on the large dataset.



Dask was slower than CPU in these experiments, indicating that parallel-processing overhead may outweigh its benefits for the tested workloads.



CUDA performance was not measured locally because the system did not have an available NVIDIA CUDA GPU.



These results are from local synthetic dataset experiments and should not be treated as real genomic performance measurements.

