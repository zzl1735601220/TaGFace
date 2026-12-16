# TaG-Face: Trajectory-Aware Latent Diffusion with Geometric Guidance for Face Swapping

**Fan Cheng, Zhili Zhang, Mingsha Peng, Xianliang Wang, Fanjun Meng, Kaixuan Li, and Zhize Wu**

**Paper:** Coming Soon · **Code:** Coming Soon · **Checkpoints:** Coming Soon

<!-- Replace each release-status label with a verified link when the corresponding resource is available. -->

TaG-Face is a conditional latent diffusion framework for high-fidelity face swapping. It transfers the source identity to a target image while retaining target-specific attributes, such as pose, expression, illumination, and surrounding context. Our approach focuses on **progressive identity formation** through trajectory-aware supervision and **coordinated visual-geometric conditioning**.

## TODO List

- [x] Showcase qualitative and quantitative results.
- [ ] Release source code. — Coming Soon
- [ ] Release pretrained checkpoints. — Coming Soon
- [ ] Publish the paper link and official citation. — Coming Soon
- [ ] Provide installation, inference, and training instructions. — Coming Soon

## Highlights

- **Trajectory-aware Identity Loss (TA-ID):** directly supervises source identity at multiple DDIM predictions during training. Stage-dependent aggregation emphasizes later predictions while retaining supervision at earlier stages.
- **Complementary conditioning:** combines unified visual prompting, scale-dependent appearance modulation, and landmark-based spatial guidance.
- **High-fidelity face swapping:** achieves the lowest FID and highest Top-1 and Top-5 identity retrieval accuracy among the evaluated methods on both CelebA-HQ and FFHQ.
- **Inference efficiency:** takes 4.90 s per image under the reported single-GPU, 50-step DDIM evaluation setting.

| Dataset | FID ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Expression error ↓ | Pose error ↓ |
| :-- | --: | --: | --: | --: | --: |
| CelebA-HQ | **10.1** | **95.53** | **97.32** | 3.26 | 2.21 |
| FFHQ (cross-dataset evaluation) | **9.3** | **91.50** | **95.50** | 4.04 | 2.15 |

[TODO List](#todo-list) · [Method](#method) · [Visual results](#visual-results) · [Quantitative results](#quantitative-results) · [Ablation studies](#ablation-studies) · [Code and checkpoints](#code-and-checkpoints) · [Paper and citation](#paper-and-citation)

## Method

<p align="center">
  <img src="assets/framework.png" alt="Overview of the TaG-Face architecture and conditioning modules" width="100%">
</p>

TaG-Face integrates three complementary conditioning components into a latent inpainting diffusion backbone:

| Component | Role |
| :-- | :-- |
| Visual Prompt Encoder (VPE) | Fuses ArcFace identity cues, CLIP source semantics, and Swin target appearance features into a unified visual prompt for cross-attention. |
| Appearance Injection Module (AIM) | Modulates selected U-Net cross-attention value branches with scale-dependent, gated target appearance residuals. The residuals are spatially shared at each layer. |
| Geometry Adapter | Encodes target facial landmarks into multi-scale spatial features and injects them into U-Net downsampling blocks for geometric guidance. |

### Training strategy

1. **Stage I — Self-augmented reconstruction.** The source is augmented from the same image as the target. The standard noise prediction objective establishes conditional inpainting capability.
2. **Stage II — Joint reconstruction and cross-identity supervision.** The reconstruction branch retains the self-augmented pairs, while the swapping branch reassigns source references within a mini-batch. A four-step DDIM trajectory starts from a noisy target-derived latent. TA-ID supervises three selected clean predictions using weights of 0.1, 0.3, and 0.6; MS-LPIPS regularizes target-oriented perceptual similarity at three image resolutions.
3. **Geometry Adapter post-training.** The adapter is trained after the two-stage backbone training to provide target landmark-based spatial guidance.

TA-ID and MS-LPIPS provide complementary but potentially competing supervision in identity-sensitive facial regions. The ablations below characterize this trade-off rather than assume the objectives are fully compatible.

## Visual results

### CelebA-HQ

<p align="center">
  <img src="assets/celebahq.png" alt="Qualitative face swapping comparison on CelebA-HQ" width="100%">
</p>

### FFHQ

<p align="center">
  <img src="assets/ffhq.png" alt="Qualitative face swapping comparison on FFHQ" width="100%">
</p>

The FFHQ evaluation uses the CelebA-HQ-trained model without additional fine-tuning.

<details>
<summary><b>Additional qualitative results on FaceForensics++</b></summary>

<br>

**Individual frames**

<p align="center">
  <img src="assets/ffpp_frames.png" alt="Qualitative face swapping comparison on individual FaceForensics++ frames" width="75%">
</p>

**Successive video frames**

<p align="center">
  <img src="assets/ffpp_sequence.png" alt="Frame-wise face swapping comparison across successive FaceForensics++ video frames" width="75%">
</p>

These examples illustrate frame-wise generalization under changes in facial appearance and motion. They are qualitative observations, not evidence of an explicitly trained temporal model or a quantitative temporal-consistency comparison.

</details>

## Quantitative results

We train on CelebA-HQ (28,000 training images and 2,000 evaluation images) at a resolution of 512 × 512. The evaluation forms 1,000 source–target pairs from the held-out split. The FFHQ experiment evaluates cross-dataset generalization without further fine-tuning.

The primary evaluation metrics are FID, identity retrieval accuracy (Top-1/Top-5), expression error, and pose error. TaG-Face leads FID and identity retrieval in the evaluated comparison sets while maintaining competitive pose and expression errors.

<details>
<summary><b>Full comparison on CelebA-HQ</b></summary>

| Method | FID ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Exp. ↓ | Pose ↓ |
| :-- | --: | --: | --: | --: | --: |
| MegaFS | 24.8 | 73.90 | 80.30 | 4.68 | 2.42 |
| HiFiFace | 14.5 | 88.30 | 94.30 | 3.01 | 2.29 |
| E4S | 18.5 | 83.70 | 90.40 | 3.98 | 2.18 |
| FaceSwapper | 23.0 | 79.40 | 89.17 | 3.40 | 2.54 |
| CSCS | 15.2 | 91.42 | 96.40 | 3.53 | 2.21 |
| CanonSwap | 19.8 | 91.80 | 95.60 | 3.22 | 2.28 |
| AlphaFace | 13.6 | 90.68 | 95.10 | **2.90** | 2.21 |
| DiffSwap | 14.9 | 76.30 | 90.90 | 4.43 | 2.61 |
| Face-Adapter | 19.3 | 86.46 | 91.62 | 4.64 | 2.21 |
| DiffFace | 15.2 | 89.10 | 93.70 | 4.91 | **2.15** |
| VividFace | 23.6 | 75.90 | 90.30 | 4.21 | 2.46 |
| **TaG-Face (Ours)** | **10.1** | **95.53** | **97.32** | 3.26 | 2.21 |

</details>

<details>
<summary><b>Full comparison on FFHQ</b></summary>

| Method | FID ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Exp. ↓ | Pose ↓ |
| :-- | --: | --: | --: | --: | --: |
| MegaFS | 22.9 | 69.60 | 84.10 | 4.86 | 2.26 |
| HiFiFace | 12.0 | 75.30 | 87.10 | 3.43 | 2.37 |
| E4S | 13.4 | 69.00 | 80.30 | 4.40 | **2.11** |
| FaceSwapper | 26.4 | 74.78 | 86.48 | 3.97 | 2.64 |
| CSCS | 13.2 | 77.40 | 89.50 | 3.87 | 2.25 |
| CanonSwap | 13.7 | 78.10 | 91.70 | 3.14 | 2.38 |
| AlphaFace | 13.3 | 77.60 | 87.60 | **3.07** | 2.21 |
| DiffSwap | 11.4 | 89.93 | 93.72 | 3.86 | 2.27 |
| Face-Adapter | 13.1 | 85.70 | 89.10 | 5.17 | 2.15 |
| DiffFace | 11.6 | 81.30 | 92.40 | 5.83 | 2.18 |
| VividFace | 19.6 | 77.10 | 91.40 | 4.21 | 2.48 |
| **TaG-Face (Ours)** | **9.3** | **91.50** | **95.50** | 4.04 | 2.15 |

</details>

CanonSwap and VividFace are evaluated in their image-based inference modes.

### Model size and inference efficiency

The following measurements are reported on a single NVIDIA GeForce RTX 4090 D (24 GB), with batch size 1 and 50-step DDIM sampling.

| Method | Params (M) ↓ | Peak memory (GB) ↓ | Time (s) ↓ |
| :-- | --: | --: | --: |
| DiffSwap | **530.16** | **5.12** | 9.40 |
| Face-Adapter | 2090.82 | 9.60 | 58.00 |
| DiffFace | 619.88 | 8.59 | 11.00 |
| VividFace | 2672.20 | 21.53 | 7.20 |
| **TaG-Face (Ours)** | 2048.40 | 9.37 | **4.90** |

TaG-Face has the lowest measured latency among these methods under the reported settings. This is an empirical runtime comparison, not a claim of the smallest model or equivalent computational operations per sampling step. Real-time use would require additional acceleration.

## Ablation studies

### Progressive ablation on CelebA-HQ

All variants use the same conditional inpainting backbone and a standard diffusion reconstruction objective. The Baseline uses the same four-step DDIM training trajectory as TA-ID but applies identity loss only to the last prediction.

| Variant | Configuration | FID ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Exp. ↓ | Pose ↓ |
| :-- | :-- | --: | --: | --: | --: | --: |
| Baseline | Final-ID | 30.9 | 78.76 | 85.00 | 6.63 | 2.62 |
| A1 | TA-ID (uniform aggregation) | 16.3 | 85.15 | 93.04 | 4.54 | 2.25 |
| A2 | + Stage-dependent weighting | 15.8 | 87.95 | 92.07 | 4.24 | 2.28 |
| A3 | + MS-LPIPS | 13.4 | 91.44 | 94.96 | 4.09 | 2.24 |
| **Full model** | + Geometry Adapter | **10.1** | **95.53** | **97.32** | **3.26** | **2.21** |

### Trajectory-aware identity analysis

<p align="center">
  <img src="assets/trajectory.png" alt="Source identity similarity and LPIPS transition distance during 50-step denoising" width="90%">
</p>

The trajectory analysis shows an early-stage source identity similarity advantage for TA-ID, lower cross-sample variation, and generally smaller perceptual transition distances. The identity similarity gap narrows at later stages, suggesting that the primary benefit concerns earlier identity formation and smoother refinement rather than a uniform advantage at every step.

<details>
<summary><b>Stage-dependent trajectory comparison</b></summary>

<p align="center">
  <img src="assets/trajectory_advantage.png" alt="Relative stage-dependent advantages of TA-ID and Final-ID" width="75%">
</p>

</details>

### Identity–perception trade-off

<p align="center">
  <img src="assets/ms_lpips_tradeoff.png" alt="A3 minus A2 changes in source and target identity similarity and sample-wise identity margin" width="90%">
</p>

Adding MS-LPIPS improves the aggregate metrics in the progressive ablation table, including FID and identity retrieval accuracy. The paired A3-versus-A2 analysis nevertheless shows increased target identity similarity in later predictions and a reduction in relative identity margin for a subset of samples. Here, identity margin is source identity similarity minus target identity similarity. The analysis indicates a sample-dependent trade-off rather than a direct measurement of gradient conflict.

## Code and checkpoints

| Resource | Status |
| :-- | :-- |
| Source code | Coming Soon |
| Pretrained checkpoints | Coming Soon |
| Installation guide | Coming Soon |
| Inference instructions | Coming Soon |
| Training instructions | Coming Soon |

<!-- Add verified links and tested commands after the corresponding resources are released. -->

## Paper and citation

**Coming Soon.**

<!-- Add the verified paper link and official BibTeX when available. -->

## Responsible use

TaG-Face is presented for research and authorized visual editing. Use only images and identities for which the necessary permission has been obtained. Do not use face-swapping outputs for impersonation, fraud, non-consensual intimate imagery, harassment, or misleading representations. Respect dataset, model, and image licensing requirements and disclose synthetic content where appropriate.
