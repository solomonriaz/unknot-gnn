# unknot-gnn

**Can a neural network tell if a tangled loop is really unknotted?**

Mostly. On knot types it never saw in training it scores 0.999 ROC-AUC, and 0.968 on drawings with more crossings than it trained on. It still fails on one hard unknot, a loop with 9 crossings that can be untangled but gives no easy first move.

The knots come from an exact engine, so every label is known to be right. A baseline that only sees simple counts, such as the number of crossings, shows how much of the score is a shortcut.

![CI](https://github.com/solomonriaz/unknot-gnn/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)

<p align="center">
  <img src="assets/unknotting_demo.gif" alt="Best-first R1/R2/R3 search unraveling the 9-crossing hard unknot down to 1 crossing" width="680">
</p>

---

## Key Findings

1. **Exact algebraic knot engine verified against textbook invariants.** Every knot in the zoo (`0_1`, `3_1`, `4_1`, `5_1`, `5_2`, `6_1`, `6_2`, `6_3`, `7_1`, `7_3`, `7_5`, `8_19`, granny `3_1#3_1`, square `3_1#-3_1`, `3_1#4_1`, and a 9-crossing greedy-trapping `hard_unknot`) passes exact reduced-Burau Alexander polynomial and determinant checks—including proving `3_1#3_1` and `3_1#-3_1` share $\Delta(t) = (t^2-t+1)^2$ while differing in their Kauffman/Jones polynomial. All 8 mixed-sign Artin R3 relations are verified algebraically and tested for exact Alexander/Jones invariance.
2. **Contrastive Reidemeister invariance yields 36–55× tighter topological embeddings and strong OOD generalization.**
   - **`ood_knot_types` (7 unseen prime & composite knots):** `R-GNN` hits **`0.999` ROC-AUC** (`VanillaGNN = 0.997`, `Shortcut MLP = 0.882`), lifting embedding cosine similarity between equivalent scrambled views from `0.914 → 0.998`.
   - **`ood_crossings` (12–17 crossings, never seen in training):** `R-GNN` reaches **`0.968` ROC-AUC** vs. `VanillaGNN = 0.941` (+2.7 pts) and `Shortcut MLP = 0.860`, with equivalent-view cosine similarity jumping `0.857 → 0.997`.
3. **Honest hard-unknot & heuristic-search findings.**
   - On the 9-crossing `hard_unknot` (0 R1 destabilizations, 0 R2 cancellations), **greedy R1/R2 simplification solves `0%` (0/30 scrambled variants)**, permanently trapped at `9.03` mean crossings.
   - However, **both `R-GNN` and `best_first_rgnn` expose clear limitations**: `R-GNN` misclassifies the out-of-distribution `hard_unknot` (`p(0_1) = 2.5e-6`, fooled by zero immediate R1/R2 cancellations!), and while `best_first_rgnn` solves `100%` (30/30), plain crossing-count best-first search solves them in slightly fewer expansions (**median `18` vs. `22`**, random walk `26`).
4. **Honest shortcut audit.** Even after crossing-count matching, `unknot` scrambles averaged `8.17` crossings vs. `9.20` for nontrivial knots—giving a non-topological `Shortcut MLP` (crossing count, writhe, strand stats, R1/R2 counts) **`0.927` ID / `0.860` OOD-crossings ROC-AUC**. Reporting this baseline honestly is essential: a strong AUC alone does not prove pure topological reasoning.

---

## Visual Results

<p align="center">
  <img src="assets/benchmark_summary.png" alt="Shortcut-controlled unknot classification, Reidemeister stability, and hard-unknot search" width="100%">
</p>

<p align="center">
  <img src="assets/knot_gallery.png" alt="Canonical braid diagrams with exact over/under crossings and R-GNN scores" width="98%">
</p>

---

## Verified Benchmark Summary ([`results/benchmark.json`](results/benchmark.json))

### Classification & Topological Stability (`train = 2,400`, `id_test = 400`, `ood_crossings = 320`, `ood_knot_types = 320`)

| Split | Model | ROC-AUC ↑ | Acc ↑ | Equiv-View Cosine ↑ | Label Flip % ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| `id_test` (4–11 cross) | `shortcut_mlp` | 0.927 | 0.858 | — | — |
| `id_test` | `vanilla_gnn` | 0.991 | 0.955 | 0.920 | 4.25% |
| `id_test` | **`r_gnn` (ours)** | **0.994** | **0.960** | **0.998** | **4.00%** |
| `id_test` | `alexander_oracle` | 1.000 | 1.000 | — | 0.00% |
| `ood_crossings` (12–17) | `shortcut_mlp` | 0.860 | 0.778 | — | — |
| `ood_crossings` | `vanilla_gnn` | 0.941 | 0.878 | 0.857 | **9.38%** |
| `ood_crossings` | **`r_gnn` (ours)** | **0.968** | **0.903** | **0.997** | 12.19% |
| `ood_crossings` | `alexander_oracle` | 1.000 | 1.000 | — | 0.00% |
| `ood_knot_types` (7 unseen) | `shortcut_mlp` | 0.882 | 0.794 | — | — |
| `ood_knot_types` | `vanilla_gnn` | 0.997 | 0.972 | 0.914 | 6.25% |
| `ood_knot_types` | **`r_gnn` (ours)** | **0.999** | **0.984** | **0.998** | **5.63%** |
| `ood_knot_types` | `alexander_oracle` | 1.000 | 1.000 | — | 0.00% |

### Hard Unknot Search (30 Scrambled Variants of `hard_unknot`, budget = 250 expansions)

| Method | Solve Rate ↑ | Median Expansions ↓ | Mean Min Crossings ↓ |
| --- | ---: | ---: | ---: |
| `greedy_r1_r2` | 0.0% | — | 9.03 |
| `random_walk` | **100.0%** | 26.0 | **0.00** |
| **`best_first_crossings`** | **100.0%** | **18.0** | 1.00 |
| `best_first_rgnn` | **100.0%** | 22.0 | 1.00 |

## Limitations

- **Adversarial hard unknots fool the GNN.** Training on randomly scrambled unknots leaves `R-GNN` overly reliant on local cancellation motifs (`p(0_1) = 2.5e-6` on the R1/R2-free `hard_unknot`). Adding hard-negative mining over R1/R2-free diagrams is the natural next step.
- **Residual crossing-count imbalance.** Unknot scrambles averaged `8.17` crossings vs. `9.20` for nontrivial knots, letting the `Shortcut MLP` reach `0.927` ID AUC.
- **Flip-rate tradeoff on OOD crossings.** While embedding cosine jumps `0.857 → 0.997` on 12–17 crossings, label flip rate is slightly higher (`12.2%` vs. `9.4%`) because `R-GNN`'s representations cluster tighter near the decision boundary on shifted crossing counts.
- **Exact Alexander beats learned classifiers here.** For these small braid knots, exact reduced-Burau $\Delta(t)$ is `1.000` AUC—learned models only matter when algebraic invariants fail (e.g., $\Delta \equiv 1$ nontrivial knots such as Kinoshita–Terasaka `11n42`) or for guiding unknotting search over massive diagrams where exact invariants are slow.

## Quickstart

```bash
git clone https://github.com/solomonriaz/unknot-gnn.git
cd unknot-gnn
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

pytest -v
ruff check src tests
unknot-gnn benchmark --out-json results/benchmark.json
unknot-gnn plot --report-json results/benchmark.json --ckpt artifacts/r_gnn.pt --assets-dir assets
```

## License

MIT — see [LICENSE](LICENSE).
