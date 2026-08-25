# Cached result summaries

These are the aggregated outputs behind the paper's tables, included so the
reported numbers can be checked without re-running any training. Each file is
produced by the script listed below; re-running that script overwrites an
equivalent file under `$CPT_OUTPUT_DIR`.

Per-domain perplexities are stored per seed; the paper reports mean ± std over
seeds 42, 1, and 7 unless stated otherwise. A negative PPL difference means
recovery of the prior domain.

| File | Paper | Produced by |
|---|---|---|
| `vo_rollback_all_domains.json` | §4.2, Table 1 (V+O and MLP rollback, per domain) | `scripts/rollback/compute_vo_rollback_all_domains_v2.py` |
| `qk_rollback_all_domains.json` | §4.2, Table 2 (Q-only, K-only rollback) | `scripts/rollback/compute_qk_rollback_all_domains.py` |
| `vo_individual_rollback_all_domains.json` | §4.2, Table 2 (V-only, O-only rollback) | `scripts/rollback/compute_vo_individual_rollback.py` |
| `rollback_3seed_stats.json` | §4.2 (3-seed aggregation, bootstrap CI) | aggregation over the three files above |
| `weight_delta_norms.json` | §4.2 (per-component weight-change magnitude: V/O drifts *less* than Q/K) | one-off script, not preserved (see main README, "gaps") |
| `rollback_all_anchors.json` | App J.1 (per-domain anchor rollback, 5 anchors × V/O and Q/K) | `scripts/rollback/compute_rollback_all_anchors.py` |
| `vo_rollback_orig_vs_wiki.json` | App J.2 (rollback to original pretrained weights vs. Wiki-end) | `scripts/rollback/compute_vo_rollback_orig_weights.py` |
| `mlp_decomposed_rollback.json` | App K (gate/up/down decomposed rollback) | `scripts/rollback/compute_mlp_decomposed_rollback.py` |
| `1.7B_multiseed_summary.txt` | §4.6, App C.2 (1.7B 3-seed replication after the data-shuffle fix) | `scripts/train/run_1.7B_multiseed_shuffle.sh` |
| `lora_360M_summary.txt` | App I (LoRA-regime V/O vs. Q/K asymmetry) | `scripts/train/run_lora_360M_all9.sh` |

`vo_rollback_orig_vs_wiki.json` additionally contains a `pretrained_ref` entry:
the perplexity of the unmodified pretrained model on the same evaluation splits,
which is the reference point for reading the original-weight rollback result.
