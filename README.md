# Not All Components Forget Alike

Code for **"Not All Components Forget Alike: Component-Level Intervention Profiles in Continual Pretraining"** (Findings of EMNLP 2026).

The paper asks *which Transformer component can be intervened on to selectively recover an earlier domain* after sequential continual pretraining, and answers it with three intervention families — post-hoc **weight rollback**, training-time **freezing**, and inference-time **activation transplantation** — applied to Q, K, V, O, and MLP.

Main finding: the three component groups have sharply different intervention profiles. V/O recovers the prior domain with little new-domain cost, MLP recovers it only by damaging new domains, and Q/K does not recover it at all.

## What is in this repository

| | |
|---|---|
| `src/` | Continual-pretraining engine: data streaming, per-component freezing, EWC, LoRA, evaluation, logging |
| `scripts/train/` | Run scripts for the 360M main experiments, the 1.7B multi-seed replication, and the LoRA regime |
| `scripts/rollback/` | Weight-rollback interventions and their controls |
| `scripts/activation/` | Inter-checkpoint activation transplantation |
| `scripts/ewc/` | Fisher estimation, EWC training variants, and the EWC-vs-freeze comparison |
| `scripts/eval/` | Zero-shot and domain-matched MMLU evaluation |
| `scripts/representation/` | Hidden-state vs. output drift measurement (Section 4.1) |
| `scripts/figures/` | Figure generation |
| `cpt_env.py` | Path configuration shared by all scripts (see **Configuration**) |

Not included: model checkpoints and raw corpora (both are large and reconstructible — see **Data**), and exploratory analyses from earlier hypotheses that no longer appear in the paper.

Two gaps worth stating plainly:

- The **linear-probe and token-rank analyses in Appendix A** were run ad hoc and were not preserved as reusable scripts. Appendix A reports what they measured (probe accuracy at L13/L20/L29 before and after forgetting, and the median-rank shift of the correct token), but this repository does not reproduce them. The same applies to the **layer-band rollback conditions of Section 4.1** (L31 and middle-layer rollback) and the **per-component weight-change norms** behind `results/weight_delta_norms.json`: the numbers are reported (and the latter's aggregate is included under `results/`), but the one-off scripts that produced them were not preserved. Both are straightforward to re-derive from the boundary checkpoints — the rollback scripts show the checkpoint-loading pattern, and the weight-change norm is a Frobenius norm over each component's parameter difference — but we state plainly that the exact scripts are not here.
- The **EWC scripts** (`scripts/ewc/`) resolve their Wiki anchor checkpoint by a literal run-directory name from our runs (`forgetting_end_pubmed_stress_layers32_seed42_...`). Point `--anchor-path` / `--ckpt-path` at your own run directory, or rename accordingly.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Experiments were run on a single NVIDIA RTX 3090 (24 GB) with CUDA 12.x. The 360M experiments fit comfortably; the 1.7B runs use gradient accumulation.

## Configuration

Scripts read their paths from environment variables so nothing is machine-specific:

| Variable | Meaning | Default |
|---|---|---|
| `CPT_EXPERIMENTS_DIR` | where runs (checkpoints, logs, result JSON) are written and read | `./experiments` |
| `CPT_OUTPUT_DIR` | where analysis scripts write JSON output | `./outputs` |
| `CPT_CACHE_DIR` | HuggingFace datasets cache | `./data/hf_cache` |
| `CPT_RAW_DATA_ROOT` | raw per-domain corpora | `./data/raw` |

`CPT_EXPERIMENTS_DIR` is worth pointing at a large disk: one 6-domain 360M run with boundary checkpoints is roughly 10 GB.

## Data

All six domains come from public HuggingFace datasets, streamed and truncated to 15M tokens each. The domain sequence used in the paper (the "stress order") is:

```
Wiki -> Law -> Math -> Patent -> ArXiv -> PubMed
```

Domain identifiers and their source datasets are defined in `src/phase2_domains.py`; that file is the authoritative description of the corpora. The swap-order control used for the reported three-seed robustness check is `Wiki, Patent, Math, Law, ArXiv, PubMed` (see the corrections note at the end of this file). No proprietary or licensed data is required.

## Quick start

Reproduce the headline comparison (baseline vs. V/O freeze, one seed):

```bash
export CPT_EXPERIMENTS_DIR=/path/to/large/disk/experiments

# baseline: no intervention, save domain-boundary checkpoints for later rollback
SMOLLM_SEED=42 SMOLLM_CKPT_SAVE_TASK_BOUNDARIES=1 \
  bash scripts/train/run_phase2_stress.sh

# V/O freeze: same run with V and O projections frozen from the start
SMOLLM_SEED=42 SMOLLM_FREEZE_PATTERN='(v_proj|o_proj)' \
  bash scripts/train/run_phase2_stress.sh
```

Then compare prior-domain (Wiki) perplexity at the PubMed endpoint in each run's `results_multitask.json`.

## Reproducing specific results

| Paper | Result | Script |
|---|---|---|
| §4.1 | Hidden-vs-output drift ratio at L31 (5.17×) | `scripts/representation/extract_checkpoint_hidden_output.py` → `run_readout_vs_representation.py` |
| §4.1 | L31 rollback does not recover Wiki | script not preserved (see the gaps note above) |
| §4.2, Table 1 | V+O vs. MLP rollback, per domain | `scripts/rollback/compute_vo_rollback_all_domains_v2.py` |
| §4.2, Table 2 | Q/K/V/O individual rollback | `scripts/rollback/compute_qk_rollback_all_domains.py`, `compute_vo_individual_rollback.py` |
| §4.3 | V/O freeze, $-2.98 \pm 0.13$ Wiki PPL | `scripts/train/run_phase2_stress.sh` with `SMOLLM_FREEZE_PATTERN='(v_proj\|o_proj)'` |
| §4.4 | Same-parameter-count Q/K freeze (opposite sign) | same, with `SMOLLM_FREEZE_PATTERN='(q_proj\|k_proj)'` |
| §4.4 | Random attention-subset freeze | same, with a random 64-tensor pattern |
| §4.5 | Bidirectional activation transplantation | `scripts/activation/activation_patch_vo.py` |
| §4.5 | Random-subset patching control | `scripts/activation/activation_patch_random_subset.py` |
| §4.6, App C.2 | 1.7B multi-seed replication (after the data-shuffle fix) | `scripts/train/run_1.7B_multiseed_shuffle.sh` |
| §4.7, App F | Zero-shot and MMLU evaluation | `scripts/eval/run_downstream_eval.py`, `run_mmlu_domain_eval.py` |
| App E | EWC variants and the freeze+EWC stack | `scripts/ewc/phase0_fisher_analysis.py` → `phase1_ewc_train.py` → `analyze_full_ewc_vs_vo_freeze.py` |
| App I | LoRA-regime replication of the V/O vs. Q/K asymmetry | `scripts/train/run_lora_360M.sh`, `run_lora_360M_all9.sh` |
| App J.1 | Per-domain anchor rollback (5 anchors × V/O and Q/K) | `scripts/rollback/compute_rollback_all_anchors.py` |
| App J.2 | Rollback to original pretrained weights | `scripts/rollback/compute_vo_rollback_orig_weights.py` |
| App K | MLP gate/up/down decomposed rollback | `scripts/rollback/compute_mlp_decomposed_rollback.py` |
| Figures | All main-paper figures | `scripts/figures/generate_figures.py` |

The rollback and activation scripts read domain-boundary checkpoints produced by a training run with `SMOLLM_CKPT_SAVE_TASK_BOUNDARIES=1`, so run the baseline first.

## Trainer environment variables

The engine is configured entirely through `SMOLLM_*` variables; unset variables fall back to the settings used for the reported runs (AdamW, lr $5\times10^{-4}$, a linear schedule with 100 warmup steps, sequence length 256, micro-batch 4 with gradient accumulation 2, 15M tokens per domain). Section 3 of the published paper states some of these values incorrectly; see the corrections note at the end of this file.

| Variable | Purpose |
|---|---|
| `SMOLLM_SEED` | random seed (paper uses 42, 1, 7) |
| `SMOLLM_MODEL_NAME` | HF model id (default SmolLM2-360M) |
| `SMOLLM_DOMAIN_NAMES` | comma-separated domain order |
| `SMOLLM_TRAIN_TOKENS` | tokens per domain (paper: 15000000) |
| `SMOLLM_FREEZE_PATTERN` | **regex over parameter names**; matching parameters get `requires_grad=False` |
| `SMOLLM_FREEZE_AFTER_STEP` | freeze only after this global step (freeze-timing study, App B) |
| `SMOLLM_CKPT_SAVE_TASK_BOUNDARIES` | save a checkpoint at each domain boundary (required for rollback) |
| `SMOLLM_EWC_LAMBDA`, `SMOLLM_EWC_FISHER_PATH`, `SMOLLM_EWC_ANCHOR_PATH`, `SMOLLM_EWC_TARGET_PATTERN` | EWC; inactive unless λ > 0 and both paths are set |
| `SMOLLM_USE_LORA`, `SMOLLM_LORA_TARGETS`, `SMOLLM_LORA_R`, `SMOLLM_LORA_ALPHA`, `SMOLLM_LORA_DROPOUT` | LoRA regime (App I); `peft` is not imported unless `SMOLLM_USE_LORA=1` |
| `SMOLLM_HF_SHUFFLE_SEED`, `SMOLLM_HF_SHUFFLE_BUFFER` | explicit dataset shuffling; **off by default** so the paper's original runs reproduce byte-exactly (see below) |

### A note on the 1.7B data-shuffle fix

In the submitted version of the paper we reported that 1.7B training produced bit-exact identical trajectories regardless of seed, and attributed it to numerical determinism. That explanation was wrong. The actual cause is the deterministic iteration order of the streaming dataset, which dominates the trajectory at that configuration. Setting `SMOLLM_HF_SHUFFLE_SEED` restores seed diversity, and the paper's App C.2 reports the resulting 3-seed replication.

The fix is off by default so that every result produced before it reproduces exactly. Enable it for new multi-seed runs.

Relatedly, `src/phase2_train.py` constructs a seeded `torch.Generator` for the `DataLoader`. For the `IterableDataset` used here PyTorch never builds a sampler, so that generator has no effect on data order; it is retained only because the paper's runs were produced with it present. The shuffle variables above are the ones that actually control ordering.

## Compute

| Run | Cost |
|---|---|
| One 6-domain 360M run | ~6 GPU-hours (RTX 3090) |
| One 6-domain 1.7B run | ~28 GPU-hours |
| All 360M experiments in the main paper | ~250 GPU-hours |
| OLMo-2-1B pilot | ~65 GPU-hours |
| Rollback / activation analyses | minutes each (evaluation only, no training) |

The rollback and activation-patching analyses require no training — they load existing checkpoints and evaluate — so the appendix control experiments are cheap to re-run once the baseline checkpoints exist.

## Citation

```bibtex
@inproceedings{baek2026notall,
  title     = {Not All Components Forget Alike: Component-Level Intervention Profiles in Continual Pretraining},
  author    = {Baek, Sangyeol and Lee, Suan},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```

## License

MIT — see `LICENSE`.

## Corrections to the published paper

*Added 2026-09-12.*

While preparing follow-up work we cross-checked the paper against this repository and
found that several descriptive statements do not match the runs that produced the
reported numbers. **No result, table, or figure is affected** — every number we
re-derived from the raw run outputs matched the published values. The issues below are
in the descriptions.

We have asked the EMNLP 2026 program chairs whether an omitted funding acknowledgment
can still be added to the camera-ready. The corrections below are **not** part of that request; we are
preparing them for the ACL Anthology revision process after publication. Until then this
note is the authoritative description of what was actually run.

### Section 3 (Setup)

| Paper states | Actually used |
|---|---|
| cosine schedule | linear schedule, 100 warmup optimizer updates, restarted per domain |
| batch 16 | micro-batch x gradient accumulation: 4x2 (SmolLM2-360M), 2x4 (SmolLM2-1.7B), 3x2 (OLMo-2-1B, Gemma3-1B) |
| training sequence length 1024 | 256 |
| 1k-3k held-out sequences per domain | 300 loaded per domain; the first 60 evaluation batches are scored |
| evaluation sequence length 1024 | 256 |
| stride 512 | no strided or sliding-window evaluation exists; perplexity is computed over independent padded sequences |
| swap order `Wiki, PubMed, ArXiv, Patent, Math, Law` | the reported three-seed control used `Wiki, Patent, Math, Law, ArXiv, PubMed`. The order printed in the paper belongs to a separate single-seed exploratory run |

The Wiki-only held-out split of 457 sequences, also stated in Section 3, is correct: that
is the size of the split after the `min_token_ratio` filter.

### Other reporting issues

- **Table 2.** The means are perplexity differences from baseline, but the printed `±`
  values are standard deviations of the absolute post-intervention perplexity across
  seeds, not of the paired differences. They should not be read as the variability of
  the reported differences. The direction and mean of every entry are unaffected.
- **Section 4.7.** "the forgotten Wiki-end checkpoint" is inconsistent with the paper's
  own definition, under which the Wiki-end checkpoint is the pre-forgetting state. The
  checkpoint actually used for the probe analysis could not be verified from the
  preserved artifacts (see the note on unpreserved scripts above).
- **Limitations.** The statement that the component-targeted EWC variants are seed 42
  only is incorrect: the V/O-targeted variant at lambda=50000 has three-seed results in
  Appendix E.4. The Q/K- and MLP-targeted variants are seed 42 only.
- **Limitations and Appendix M.** The wording implies that activation-patched models were
  evaluated on downstream benchmarks. They were not. The MMLU-Medicine comparison uses
  the baseline and the training-time V/O freeze checkpoints
  (`scripts/eval/run_mmlu_domain_eval.py`); it says nothing about activation-patched
  models.

### What is unchanged

The released code, result files, and checkpoints are unchanged. We did not alter any
artifact to match the paper's text. The compute figures reported in the paper are not
corrected here: they were computed as elapsed wall-clock time multiplied by the number
of GPUs allocated, and we have not re-derived them under a single definition.
