# Sub-Byte Simplicial World Models in 34.5 KB

**Zero-Shot Visual Distractor Invariance and Real-Time ARM NEON Planning**

* **Author:** Andrés Sebastián Pirolo ([ORCID: 0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))
* **Release Date:** December 19, 2026 (Version 1.0)
* **Concept DOI:** [https://doi.org/10.5281/zenodo.25432472](https://doi.org/10.5281/zenodo.25432472)
* **Software License:** PolyForm Noncommercial License 1.0.0 International (`LICENSE.txt`)
* **Manuscript & Figures License:** CC BY-NC-ND 4.0 International (`LICENSE_MANUSCRIPT_CC_BY_NC_ND_4_0.txt`)

---

## Key Empirical Highlights

* **34.50 KB L1D-Resident Dynamics Predictor (`67.6x` smaller than Float32):** Unifies Macro-Simplicial **BSH v5.1** (`32 B/state`, quantile anti-collapse `92.0% -> 43.9%` State-3, `H = 1.878 bits`), full-rank 1-bit **NNS v3.0** (`2.50 KB`), and **Exact Affine 2-Bit Bit-Serial GEMV** (`32.00 KB`) with PyTorch-to-C++17 bit-exact parity (`median_diff = 7.45e-09`).
* **Six-Model Closed-Loop Falsification (N = 96 paired trials, 3 seeds x 32, Push-T @ 224x224):** Under live +/-25 RGB camera noise with **zero data augmentation**, `BSH-32B` achieves **`79.9 +/- 5.2 px`**, outperforming:
  * Standard `Float32` (`2.33 MB`): **`+33.7 px`** (p = 1.14e-9, Win `71.9%`)
  * Continuous `Soft-BSH` over identical 128 landmarks (`1.56 MB`): **`+14.4 px`** (p = 3.89e-4)
  * Discrete `SimHash+NNS+2b` (`64.5 KB`, `32 B`): **`+14.9 px`** (p = 0.0176; T-block `+8.1 px`, p = 0.00215)
  * Statistically ties the `2.33 MB` `Float32+NoiseAug` noisy-frame oracle (`78.5 +/- 6.3 px`, p = 0.755).
* **Official DINO-WM `pusht_noise` Split (224x224):** Retains `6.5x` more physical probe signal than `SimHash` at +/-35 RGB (`+0.2336` vs. `+0.0360`) and surpasses `Float32` at +/-20 RGB (`+0.2779` vs. `+0.2695`).
* **Real-Time ARM NEON 128-Bit Deployment (Samsung Galaxy Z Fold 8, no GPU):** Executes `4,608` imagined steps per CEM tick at **`34.3 Hz` sustained (`29.18 ms`)**, **`52.7 Hz` live CEM (`18.99 ms`)**, and **`94.0 Hz` peak burst (`10.64 ms`, `2.31 us/step`)** with **`0.00e+00`** SIMD discrepancy vs. scalar C++17.

---

## Archive Contents

| Path | Description | License |
|---|---|---|
| `SubByte_Simplicial_JEPA_v1_0.pdf` | Full manuscript (Version 1.0, compiled with vector figures & dual license notices) | CC BY-NC-ND 4.0 |
| `SubByte_Simplicial_JEPA_v1_0.tex` | LaTeX manuscript source (exclude from GitHub code repos so GitHub classifies the repo as C++/Python) | CC BY-NC-ND 4.0 |
| `figures/*.pdf` | Publication-grade vector figures (`fig1`, `fig2`, `fig3`) | CC BY-NC-ND 4.0 |
| `code/bsh_jepa_v7_neon_cxxdroid.cpp` | Standalone C++17 + 128-bit ARM NEON world model & CEM planner | PolyForm NC 1.0.0 |
| `code/BSH_NNS_2Bit_JEPA_PushT_v7_Falsification_iCEM.ipynb` | Full A100 training, QAT-STE parity, Known-Solution Probe, and 6-model N=96 falsification suite | PolyForm NC 1.0.0 |
| `code/BSH_NNS_2Bit_JEPA_PushT_v6_Official_224.ipynb` | Official DINO-WM `pusht_noise` (`gaoyuezhou/dino_wm`) + 224x224 validation | PolyForm NC 1.0.0 |
| `LICENSE.txt` | PolyForm Noncommercial License 1.0.0 + Prior Art Statement | — |
| `LICENSE_MANUSCRIPT_CC_BY_NC_ND_4_0.txt` | CC BY-NC-ND 4.0 notice for manuscript & figures | — |
| `DISCLAIMER_FORENSIC_AUDITING.txt` | Empirical verification & forensic auditing signatures | — |

---

## Quick Start (ARM64 / Android Cxxdroid)

```bash
g++ -O3 -std=c++17 -pthread code/bsh_jepa_v7_neon_cxxdroid.cpp -o bsh_jepa_neon
./bsh_jepa_neon bsh_jepa_v7_mobile.bin
```

If `bsh_jepa_v7_mobile.bin` is omitted, the binary runs in synthetic benchmark mode with the exact 34.50 KB architecture and verifies bit-exact NEON parity.

---

## AI Collaboration Disclosure

In accordance with COPE, ICMJE, and Nature Portfolio transparency guidelines, **Google Gemini** assisted as a technical engineering and editorial collaborator in adapting the author's original sub-byte geometric methods (BSH v5.1, NNS v3.0, Exact Affine 2-Bit GEMV) to the JEPA planning pipeline, C++17/ARM NEON SIMD kernels, statistical falsification scripts, and LaTeX formatting. All core concepts, experimental execution, hardware verification, and scientific claims are solely authored and verified by Andrés Sebastián Pirolo.

---

## Contact & Commercial Licensing

* Academic correspondence: `andrespirolo@gmail.com`
* Commercial licensing: `lctrnc1@gmail.com`
