# Can fake MRI scans help AI find ovaries?

**Synthetic DDPM augmentation for ovary segmentation on UT-EndoMRI**

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mri-dark.png">
  <img src="assets/mri-light.png" width="100%" alt="Two bars. What I got: a gain of 0.04. The smallest gain my test can reliably see: about 0.14.">
</picture>
</p>

Code, metrics and figures for my MSc Data Science dissertation, *Synthetic Pelvic MRI Data
Augmentation for Downstream Segmentation Tasks* (University of Sheffield, August 2026). It was marked
88% and was joint winner of the TPXimpact Data and Insights Prize. A paper from it is under review at
MIDL 2027.

**Does label-conditioned diffusion-model (DDPM) synthetic data improve ovary segmentation on
pelvic MRI when only ~30 real training subjects are available?**

Short answer: **not detectably.** No generator configuration in this study moved the downstream
segmenter outside the run-to-run noise of a real-data-only baseline. The repo documents how that
was established, the bugs found along the way, and the metrics that did and did not track
downstream usefulness.

<p align="center">
  <img src="figures/fig_v14_dsc_forest.png" width="760"
       alt="Forest plot of ovary DSC for the recreated baseline and five synthetic-augmentation arms">
</p>

---

## At a glance

| | |
|---|---|
| **Task** | Ovary segmentation on T2-weighted fat-suppressed (T2FS) pelvic MRI |
| **Data** | [UT-EndoMRI](https://doi.org/10.1038/s41597-025-05623-3) (Liang et al., 2025), cohort D2; 30 training / 8 held-out test subjects |
| **Segmenter** | Re-implementation of RAovSeg (ResClass slice classifier → Attention U-Net → post-processing) |
| **Generators** | 2D conditional DDPMs (MONAI Generative) conditioned on per-organ label maps: concat vs SPADE conditioning, ± conditional PatchGAN, plus a cross-domain T2 → T2FS variant |
| **Evaluation** | Ovary Dice (DSC) on the 8 test subjects, 3–5 training seeds per arm; FID, LPIPS-NN, histogram KL and two task-specific metrics (CLR, in-window fraction) on the synthetic data |
| **Compute** | ~10 GPU-days on Sheffield's Stanage HPC (A100 80 GB) |

## Results

Ovary DSC on the 8 held-out subjects (mean across training seeds):

| Training data for the segmenter | Seeds | Ovary DSC |
|---|---|---|
| Published RAovSeg (Liang et al., 2025) — reference only, different split | — | 0.290 |
| **Real only — in-house recreation (anchor)** | 5 | **0.189 ± 0.068** |
| + synthetic, concat conditioning + PatchGAN | 3 | 0.202 ± 0.025 |
| + synthetic, SPADE conditioning + PatchGAN | 3 | 0.226 ± 0.012 |
| + synthetic, cross-domain (T2 → T2FS), λ_adv = 0.01 | 3 | 0.188 |
| + synthetic, cross-domain, λ_adv = 0.05 | 3 | 0.173 |
| + synthetic, cross-domain, λ_adv = 0.50 | 3 | 0.158 |

What this supports:

- **No arm is distinguishable from the anchor.** The best arm (SPADE) has a difference interval
  of [−0.047, +0.121] DSC against the recreation. With 8 test subjects and 3–5 seeds, the design
  can only resolve effects of roughly 0.14 DSC, so modest gains are *undetected rather than
  excluded*.
- **Distributional realism metrics did not predict usefulness.** FID, LPIPS and histogram KL did
  not track downstream DSC; metrics tied to the segmenter's own preprocessing (in-window fraction,
  ovary intensity) did, on a small number of variants.
- **Realism and utility can diverge.** Once the adversarial loss was actually training, generators
  produced visually rougher but downstream-more-useful slices.
- **The cross-domain discriminator did not help.** DSC fell monotonically as its weight increased.

The full argument, statistics and limitations are in the dissertation; working drafts are in
[`dissertation_docs/`](dissertation_docs/).

## ⚠️ Read before reusing numbers from this repo

Partway through the project I found that the PatchGAN's adversarial gradient was being severed
during training (one misplaced `.detach()` meant `∇(λ·L_adv) = 0` on every step). Every
PatchGAN and cross-domain generator was retrained after the fix. Consequences:

- Files and configs with a **`_fixed`** suffix are the corrected runs. The unsuffixed equivalents
  are the pre-fix runs, kept for the record.
- **Pre-fix numbers still appear** in [`docs_archive/`](docs_archive/),
  [`figures/table_master_results.csv`](figures/table_master_results.csv) and the earlier sections
  of some `dissertation_docs/` chapters (each chapter ends with a dated "post-fix corrections"
  section). Claims such as "concat is architecturally locked out" and "Phase 2 collapses to
  DSC 0.020" were **retracted**.
- The full diagnosis is in [`LAMBDA_ABLATION_COLLAPSE.md`](LAMBDA_ABLATION_COLLAPSE.md) and
  [`PATCHGAN_FIX_AND_UTILITY_VS_REALISM.md`](PATCHGAN_FIX_AND_UTILITY_VS_REALISM.md).

Two further caveats from the dissertation: some inference and preprocessing settings (guidance
scale, ovary target intensity) were chosen while looking at test-set performance, which biases
point estimates upward; and every result is conditional on a single 30/8 split.

## Repository layout

```
src/
  RaovSeg_recreation/   RAovSeg re-implementation: preprocess, ResClass, AttUSeg, evaluate,
                        threshold/post-processing sweeps, and the figure scripts
  Generator/            Conditional DDPM: data prep, model (concat / SPADE), PatchGAN,
                        training, synthetic-volume assembly, quality metrics, explainability
                        (CLR / OSI), plus one YAML config per experiment
  analysis/             Metric–DSC correlation, bootstrap / Wilcoxon tests, detection vs
                        delineation, inter-slice consistency, histogram KL
scripts/                SLURM jobs for Stanage: generator training, synthetic assembly, and
                        augmented RAovSeg runs (one script per arm × seed)
metrics/                Per-subject / per-seed DSC CSVs and per-run JSON summaries
figures/                Every figure and table used in the dissertation
notebooks/              make_dissertation_figures.ipynb
sweep/                  Optuna study databases for the generator tuning sweep
dissertation_docs/      Chapter drafts (Markdown)
docs_archive/           Earlier design notes and experiment summaries (pre-fix; see above)
*.md (root)             Investigation write-ups: ovary-intensity issue, λ collapse, PatchGAN
                        fix, metric–DSC correlation, side-experiment design
```

## Experiments

Generator configs live in `src/Generator/*.yaml`:

| Config | Conditioning | PatchGAN | Training data |
|---|---|---|---|
| `exp1a` | concat | no | D2 T2FS |
| `exp1b` | SPADE | no | D2 T2FS |
| `exp1c_concat_fixed` | concat | yes | D2 T2FS |
| `exp1c_spade_fixed` | SPADE | yes | D2 T2FS |
| `exp2_fixed`, `exp2_lam05_fixed`, `exp2_lam50_fixed` | SPADE | yes, λ = 0.01 / 0.05 / 0.50 | D1 T2 generator, D2 T2FS discriminator |

Each generator produces one synthetic volume per real training subject. Those are added to the
real training pool, and RAovSeg is retrained from scratch and evaluated on the same 8 test
subjects.

## Getting started

### 1. Data and external code (not included)

- **UT-EndoMRI** is distributed under a non-commercial licence and is not redistributed here.
  Download it from the source given in the
  [data descriptor](https://doi.org/10.1038/s41597-025-05623-3) and place it at `./UT-EndoMRI/`
  (the scripts expect `UT-EndoMRI/D2_TCPW/`).
- **RAovSeg helpers.** The recreation imports `RAovSeg_tools` from the authors' repository. Clone
  it into the project root:

  ```bash
  git clone https://github.com/xlianguth/RAovSeg.git RAovSeg
  ```

### 2. Environment

Python 3.10+ with a CUDA build of PyTorch.

```bash
conda create -n synth_mri python=3.10 && conda activate synth_mri
pip install -r requirements.txt
pip install monai-generative optuna pandas pyyaml tqdm   # also required; not yet in requirements.txt
```

### 3. Pipeline

All commands run from the repo root. The `scripts/*.sh` files wrap the same commands for SLURM
(they `cd` into Stanage paths under `/mnt/parscratch/users/$USER/...` and set my email for job
notifications, so edit those lines before submitting).

```bash
# a) Real-only baseline: preprocessing also writes data/processed/manifest.csv,
#    which fixes the 30/8 split used everywhere else
python src/RaovSeg_recreation/preprocess.py
python src/RaovSeg_recreation/train_resclass.py --seed 0
python src/RaovSeg_recreation/train_attuseg.py  --seed 0
python src/RaovSeg_recreation/evaluate.py

# b) Generator data prep: split + multi-channel labels, no ovary enhancement
python -m src.Generator.build_generator_split --manifest data/processed/manifest.csv \
       --raw_root UT-EndoMRI --out_file data/splits/d2_generator_split.json
python -m src.Generator.preprocess_for_generator --raw_root UT-EndoMRI \
       --out_root data/processed_generator --split_file data/splits/d2_generator_split.json \
       --manifest data/processed/manifest.csv

# c) Train a generator (~10–12 h on an A100) and assemble synthetic volumes
python -m src.Generator.train --config src/Generator/exp1c_spade_fixed.yaml
python -m src.Generator.assemble_synthetic_volumes \
       --config src/Generator/exp1c_spade_fixed.yaml --ckpt <run_dir>/ckpt/step_100000.pt \
       --gen-preprocessed-root data/processed_generator/D2 \
       --gen-split-file data/splits/d2_generator_split.json \
       --raw-data-dir UT-EndoMRI/D2_TCPW --out-dir synth_volumes/exp1c_spade_fixed

# d) Retrain RAovSeg on real + synthetic and evaluate on the same 8 test subjects
python src/RaovSeg_recreation/preprocess.py --data-dir UT-EndoMRI/D2_TCPW \
       --extra-train-dir synth_volumes/exp1c_spade_fixed --output-dir runs/aug_spade/processed
python src/RaovSeg_recreation/train_resclass.py --data-dir runs/aug_spade/processed/train_val \
       --output-dir runs/aug_spade/models --seed 0
python src/RaovSeg_recreation/train_attuseg.py  --data-dir runs/aug_spade/processed/train_val \
       --output-dir runs/aug_spade/models --seed 0
python src/RaovSeg_recreation/evaluate.py --test-dir runs/aug_spade/processed/test \
       --models-dir runs/aug_spade/models --output-dir runs/aug_spade/predictions
```

Check `scripts/` for the exact assembly flags used for each reported arm (ISCS α, ovary target
intensity, guidance scale). Run `python -m src.Generator.smoke_test --config <yaml>` first for a
five-minute check that the generator pipeline is wired correctly.

### 4. Figures and statistics

- Figures: `notebooks/make_dissertation_figures.ipynb` and the `make_*.py` scripts in
  `src/RaovSeg_recreation/`.
- Statistics: `src/analysis/` reads the CSVs in `metrics/` (for example
  `data1_per_subject_per_seed_ovary_dsc.csv`), so these run without a GPU or the raw data.

## Citation

If you use this code, please cite the dissertation and the dataset:

```bibtex
@mastersthesis{garduno2026synthaug,
  author = {Garduno Roqueni, Lorenzo},
  title  = {Synthetic Pelvic {MRI} Data Augmentation for Downstream Segmentation Tasks:
            Why Conditional-{DDPM} Augmentation Does Not Measurably Improve on a
            Real-Only Baseline in a Low-Data Regime (n = 30)},
  school = {University of Sheffield},
  year   = {2026},
  type   = {MSc dissertation}
}
```

UT-EndoMRI and RAovSeg: Liang et al. (2025), *Scientific Data*,
[doi:10.1038/s41597-025-05623-3](https://doi.org/10.1038/s41597-025-05623-3).

## Acknowledgements

Liang et al. for releasing UT-EndoMRI and the RAovSeg code; the University of Sheffield for
Stanage HPC access; and the MONAI Generative Models project.

This repository used to include two dissertations by other students, along with the module's marking
guidance. I used them as guidelines for formatting and style. They have been removed.

## Licence

No licence has been chosen yet, so all rights are reserved by default. The UT-EndoMRI data and the
RAovSeg code remain under their own terms.
