# Sub-Byte Simplicial World Models in 34.5 KB (Version 1.5)

**Zero-Shot Visual Distractor Invariance across 2D Push-T and 3D MuJoCo FetchPush + Real-Time C++20 ARM NEON Planning**

* **Author:** Professor Andrés Sebastián Pirolo ([ORCID: 0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))
* **Release Date:** December 20, 2026 (**Version 1.5**)
* **Concept DOI:** [https://doi.org/10.5281/zenodo.25432472](https://doi.org/10.5281/zenodo.25432472)
* **Software License:** PolyForm Noncommercial License 1.0.0 International (`LICENSE.txt`)
* **Manuscript & Figures License:** CC BY-NC-ND 4.0 International (`LICENSE_MANUSCRIPT_CC_BY_NC_ND_4_0.txt`)

![Real on-device C++20 ARM NEON + SDL capture on Samsung Galaxy Z Fold 8](figures/fig4_sdl_live_capture.png)

---

## Key Empirical Highlights (2D + 3D)

* **Constant 34.50 KB L1D-Resident Dynamics Predictor across 2D and 3D (`67.6x–67.8x` smaller than Float32):** Unifies Macro-Simplicial **BSH v5.1** (`32 B/state`), full-rank 1-bit **NNS v3.0** (`2.50 KB`), and **Exact Affine 2-Bit Bit-Serial GEMV** (`32.00 KB`) with PyTorch-to-C++20 bit-exact parity (`median_diff = 7.45e-09` in 2D; `1.12e-08` in 3D).
* **2D Push-T Six-Model Falsification (N = 96 paired trials, 3 seeds x 32, 224x224):** Under live +/-25 RGB camera noise with **zero data augmentation**, `BSH-32B` achieves **`79.9 +/- 5.2 px`**, outperforming:
  * Standard `Float32` (`2.33 MB`): **`+33.7 px`** (p = 1.14e-9, Win `71.9%`)
  * Continuous `Soft-BSH` over identical 128 landmarks (`1.56 MB`): **`+14.4 px`** (p = 3.89e-4)
  * Discrete `SimHash+NNS+2b` (`64.5 KB`, `32 B`): **`+14.9 px`** (p = 0.0176; T-block `+8.1 px`, p = 0.00215)
  * Statistically ties the `2.33 MB` `Float32+NoiseAug` noisy-frame oracle (`78.5 +/- 6.3 px`, p = 0.755).
* **3D MuJoCo `FetchPush-v4` Six-Model Falsification (N = 96 paired trials, 7-DoF arm, visual goal hidden):** Under live +/-25 RGB camera noise with **zero data augmentation**, `BSH-32B` (`34.50 KB`) ranks **#1 among all unaugmented models (`18.97 +/- 1.17 cm`)**, outperforming:
  * Standard `Float32` (`2.34 MB`, collapses `+9.71 cm` to `23.70 cm`): **`+4.73 cm`** (Wilcoxon p = 3.92e-6, Win **`75.0%`**)
  * Continuous `Soft-BSH` (`1.57 MB`): **`+3.05 cm`** (Wilcoxon p = 1.40e-4, Win `64.6%`)
  * Discrete `SimHash+NNS+2b` (`64.5 KB`): **`+1.23 cm`** (Wilcoxon p = 0.00473, Win `62.5%`)
* **Official DINO-WM `pusht_noise` Split (224x224):** Retains `6.5x` more physical probe signal than `SimHash` at +/-35 RGB (`+0.2336` vs. `+0.0360`) and surpasses `Float32` at +/-20 RGB (`+0.2779` vs. `+0.2695`).
* **Real-Time C++20 ARM NEON 128-Bit + SDL Deployment (Samsung Galaxy Z Fold 8, no GPU):** Executes `4,608` imagined steps per CEM tick at **`34.3 Hz` sustained (`29.18 ms`)**, **`42.7 Hz` live SDL UI (`23.41 ms`)**, **`52.7 Hz` live CEM (`18.99 ms`)**, and **`94.0 Hz` peak burst (`10.64 ms`, `2.31 us/step`)** with **`0.00e+00`** SIMD discrepancy vs. scalar C++20.

---

## Package Contents (LaTeX `.tex` intentionally excluded)

| Path | Description | License |
|---|---|---|
| `SubByte_Simplicial_JEPA_v1_5.pdf` | Full Version 1.5 manuscript (2D + 3D + real SDL capture + dual license notices) | CC BY-NC-ND 4.0 Int. |
| `figures/*` | Vector plots (`fig1`, `fig2`, `fig3`, `fig5_3d_fetchpush.pdf`) + real Fold 8 capture (`fig4_sdl_live_capture.png`) | CC BY-NC-ND 4.0 Int. |
| `code/bsh_jepa_v1_5_sdl_neon_cpp20.cpp` | Standalone C++20 + 128-bit ARM NEON world model, CEM planner & interactive SDL3/SDL2 visualizer | PolyForm NC 1.0.0 Int. |
| `code/BSH_NNS_2Bit_JEPA_3D_FetchPush_v8.ipynb` | 3D MuJoCo `FetchPush-v4` six-model falsification (N=96 clean + N=96 noisy), MP4 capture & mobile export | PolyForm NC 1.0.0 Int. |
| `code/BSH_NNS_2Bit_JEPA_PushT_v7_Falsification_iCEM.ipynb` | 2D Push-T A100 training, QAT-STE parity, Known-Solution Probe, and 6-model N=96 falsification suite | PolyForm NC 1.0.0 Int. |
| `code/BSH_NNS_2Bit_JEPA_PushT_v6_Official_224.ipynb` | Official DINO-WM `pusht_noise` (`gaoyuezhou/dino_wm`) + 224x224 validation | PolyForm NC 1.0.0 Int. |
| `LICENSE.txt` | PolyForm Noncommercial License 1.0.0 International + Prior Art Statement | — |
| `LICENSE_MANUSCRIPT_CC_BY_NC_ND_4_0.txt` | CC BY-NC-ND 4.0 International notice for manuscript & figures | — |
| `DISCLAIMER_FORENSIC_AUDITING.txt` | Empirical verification & forensic auditing signatures (v1.5) | — |
| `NOTICE` & `.well-known/tdmrep.json` | EU CDSM Art. 4(3) / EU AI Act / W3C TDMRep no-AI-training reservation | — |

---

## Quick Start (C++20, ARM64 / Android Cxxdroid)

```bash
# SDL3 (or replace -lSDL3 with -lSDL2)
g++ -O3 -std=c++20 -pthread -lSDL3 code/bsh_jepa_v1_5_sdl_neon_cpp20.cpp -o bsh_jepa_sdl
./bsh_jepa_sdl bsh_jepa_v7_mobile.bin
```

---

## AI Collaboration Disclosure

In accordance with COPE, ICMJE, and Nature Portfolio transparency guidelines, **Google Gemini** assisted as an interactive technical collaborator in adapting the author's original sub-byte geometric primitives to the 2D/3D JEPA planning pipeline, C++20/ARM NEON + SDL kernels, statistical falsification scripts, and manuscript formatting. All core mathematical designs, experimental execution, hardware verification, and scientific claims are solely authored and verified by Professor Andrés Sebastián Pirolo.

---

## Contact & Commercial Licensing

* Academic correspondence: `andrespirolo@gmail.com`
* Commercial licensing: `lctrnc1@gmail.com`
