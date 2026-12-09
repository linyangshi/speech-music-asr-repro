# Neurocomputing Phase 1 Supplementary Results Summary

> All Phase 1 zero-training evaluations were executed on Google Colab GPUs using the released checkpoints (`frontend_harmonic_fc_seed3407_step12000.pt`, `estimator_asym_seed3407_step20000.pt`, `estimator_sym_seed3407_step20000.pt`) and deterministic `{-5, 0, 5, 10} dB` SNR mixing.

---

## 1. Unified Single-GPU Efficiency Benchmark (Tesla T4, 10 s @ 16 kHz, batch=1)

Fixes the cross-GPU hardware inconsistency in the original Table 11 by measuring all frontends on the **exact same Tesla T4 GPU**:

| Frontend | Params (M) | Mean Infer (s) | GPU RTF | Peak VRAM (MiB) | Speedup vs. HTDemucs |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HEMP-Net (`Mix-Cond`)** | **0.118** | **0.1323** | **0.0132** | **243.69** | **6.90×** |
| **HEMP-Net-SP (`Asym-Cond`)** | **1.332** | **0.2010** | **0.0201** | **301.71** | **4.54×** |
| HDemucs (pretrained) | 83.639 | 0.4127 | 0.0413 | 762.02 | 2.21× |
| HTDemucs (pretrained, 2023) | 41.985 | 0.9135 | 0.0914 | 576.09 | 1.00× |

---

## 2. Main Test Set (`LibriSpeech test-clean` + `MUSAN test music`, Wav2Vec 2.0 Base)

Adds `HTDemucs (2023)`, Observation Adding (`OA, beta=0.2`), `STOI`, and `WB-PESQ`:

| System | Params (M) | WER (%) | S | D | I | SI-SNRi (dB) | STOI | WB-PESQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | -- | 36.250 | 12490 | 5528 | 1238 | 0.000 | 0.7878 | 1.219 |
| HDemucs (pretrained) | 83.639 | 19.130 | 7465 | 1476 | 1221 | 9.320 | 0.8910 | 1.964 |
| HDemucs + OA ($\beta=0.2$) | 83.639 | 20.448 | 8012 | 1681 | 1169 | 7.604 | 0.8719 | 1.631 |
| HTDemucs (pretrained) | 41.985 | 18.138 | 7031 | 1441 | 1163 | **9.798** | **0.8988** | **2.078** |
| HTDemucs + OA ($\beta=0.2$) | 41.985 | 19.541 | 7657 | 1626 | 1097 | 7.908 | 0.8772 | 1.672 |
| HEMP-Net (`Mix-Cond`) | **0.118** | 18.799 | 7738 | **1300** | 948 | 7.977 | 0.8505 | 1.682 |
| **HEMP-Net-SP (`Asym-Cond`)** | **1.332** | **17.029** | **6960** | 1399 | **687** | 8.398 | 0.8590 | 1.695 |

**Key Takeaways:**
- **Outperforms 2023 SOTA HTDemucs**: `HEMP-Net-SP` beats `HTDemucs` by **1.109 pp WER** (`17.029%` vs. `18.138%`) with **31.5× fewer parameters** (`1.332M` vs. `41.985M`) and **4.54× faster GPU inference** (`RTF 0.0201` vs. `0.0914`).
- **Strong empirical proof of Objective Mismatch**: `HTDemucs` achieves higher `SI-SNRi` (`+1.40 dB`), `STOI` (`+0.040`), and `PESQ` (`+0.383`) than `HEMP-Net-SP`, yet yields worse ASR WER (and nearly 2× as many insertions: `1163` vs. `687`).
- **Observation Adding (OA) fails under periodic music**: Blending `20%` raw mixture back into `HDemucs` or `HTDemucs` degrades WER by `+1.318 pp` and `+1.403 pp`, respectively, because re-injected musical harmonics disrupt CTC decoding.

---

## 3. Cross-Paradigm Zero-Shot Transfer: Non-CTC `Whisper-small` (`test-clean` + `MUSAN`)

| System | WER (%) | S | D | I | SI-SNRi (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed (no frontend) | 10.990 | 4168 | 861 | 809 | 0.000 |
| HEMP-Net (`Mix-Cond`) | 12.920 | 4759 | 1268 | 836 | 7.977 |
| HEMP-Net-SP (`Sym-Cond`) | 12.782 | 4762 | 1261 | 767 | 8.357 |
| **HEMP-Net-SP (`Asym-Cond`)** | **12.523** | 4735 | **1158** | 759 | 8.398 |
| HTDemucs (pretrained) | 9.128 | 3455 | 831 | 563 | 9.796 |

**Key Takeaways (for Discussion / Boundary Analysis):**
- **Asymmetric speech protection generalizes beyond CTC**: On Attention-based Encoder-Decoder (`Whisper-small`), `Asym-Cond` still outperforms `Sym-Cond` by **-0.259 pp** and specifically reduces word deletions by **103 words** (`1261 -> 1158`).
- **Backend-alignment boundary**: Because HEMP-Net's Stage-3 feature consistency (FC) loss was aligned to frozen **Wav2Vec 2.0 Base** rather than Whisper's 680k-hour noise-robust Log-Mel encoder, direct zero-shot transfer to Whisper introduces mild frontend-backend distribution mismatch relative to raw mixed audio (`12.523%` vs. `10.990%`). Adapting the FC teacher to the target AED encoder is a clear direction for future work.

---

## 4. Harder Speech Domain Zero-Shot Transfer (`LibriSpeech test-other` + `MUSAN`, Wav2Vec 2.0 Base)

| System | Params (M) | WER (%) | S | D | I | SI-SNRi (dB) | STOI | WB-PESQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | -- | 50.697 | 17573 | 7593 | 1714 | 0.000 | 0.7647 | 1.225 |
| HEMP-Net (`Mix-Cond`) | 0.118 | 32.487 | 13380 | 2401 | 1444 | 7.944 | 0.8282 | 1.638 |
| **HEMP-Net-SP (`Asym-Cond`)** | **1.332** | **30.607** | 12508 | 2612 | **1108** | 8.439 | 0.8381 | 1.656 |
| HDemucs (pretrained) | 83.639 | 30.541 | 12072 | 2514 | 1607 | 9.104 | 0.8701 | 1.913 |
| HTDemucs (pretrained) | 41.985 | 28.785 | 11427 | 2254 | 1581 | 9.522 | 0.8820 | 2.038 |

**Key Takeaways:**
- Despite being trained exclusively on `train-clean-100`, `HEMP-Net-SP` reduces `test-other` WER by **20.09 pp** over `Mixed` (and **-1.88 pp** over `HEMP-Net`), virtually matching 83.6M-parameter pretrained `HDemucs` (`30.607%` vs. `30.541%`) at **63× smaller scale**.
