# Joint continuity of the grapheur--graphon pairing

Zenodo: [doi:10.5281/zenodo.24718434](https://doi.org/10.5281/zenodo.24718434) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification scripts for *Joint continuity of the grapheur--graphon pairing*.

We prove joint continuity in law for the pairing $Q(\mathsf{M}, W)$ of symmetric loop-free grapheurs $\mathsf{M}$ and $[0,1]$-valued graphons $W$, settling Conjecture 3.11 of Levin and Chandrasekaran (arXiv:2512.23149v3; Conjecture 5.3.11 in Levin's dissertation). The $k$-th moment $\mathbb{E} Q(\mathsf{M}, W)^k$ equals the expectation of the simple graphon density $t(F(P_k(\mathsf{M})), W)$ over the endpoint equality partition $P_k(\mathsf{M})$ of $k$ sampled edges, with parallel edges collapsed. A finite random $q$-coloring controls the total variation distance of $P_k(\mathsf{M})$ from the grapheur metric (both directly and via a linear Neumann-inversion bound $L_k d(\mathsf{M}, \mathsf{N})$), yielding explicit moment and $W_1$ continuity bounds alongside exact second-moment identities, sharp lower bounds, and counterexamples ruling out total-variation output convergence and direct graphon-value atomic pairings.

## Repository contents

- `main.tex` / [`main.pdf`](main.pdf): Manuscript source and compiled PDF.
- `figures/`: Clean vector PDF figures (`fig1_endpoint_partition_decomposition.pdf`, `fig2_cut_norm_vs_l1_oscillation.pdf`, `fig3_finite_support_exact_audit.pdf`).
- `explore.py`: Exact rational and explicit numerical verification suite (5,918 assertions: 5,093 exact/symbolic, 825 numerical).
- `independent_audit.py`: Clean-room exact-rational verification suite checking oscillatory Hadamard/complement/macro graphons up to Fourier size 4,096, countably infinite tails, relabeling invariance, and negative controls (1,075 exact mathematical assertions).
- `make_figures.py`: Executes both verification suites and regenerates all three pure-vector PDF figures.

## Reproducibility

```bash
python3 make_figures.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
