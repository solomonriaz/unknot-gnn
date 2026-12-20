"""Dataset generation, training (Shortcut MLP, Vanilla GNN, Reidemeister-Invariant R-GNN), and benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from unknot_gnn.knots import (
    KNOT_ZOO,
    BraidKnot,
    crossing_stats_features,
    is_alexander_trivial,
    random_scramble,
)
from unknot_gnn.models import CrossingGNN, ShortcutStatsMLP, collate_braids
from unknot_gnn.search import best_first_unknot, greedy_simplify, random_walk_unknot

TRAIN_NONTRIVIAL = ("3_1", "4_1", "5_1", "5_2", "6_1", "7_3", "7_5")
OOD_KNOT_TYPES = ("6_2", "6_3", "7_1", "8_19", "3_1#3_1", "3_1#-3_1", "3_1#4_1")


def _sample_balanced_split(
    n_pairs: int,
    nontrivial_names: tuple[str, ...],
    c_min: int,
    c_max: int,
    seed: int,
    n_moves_range: tuple[int, int] = (8, 22),
) -> tuple[list[BraidKnot], list[BraidKnot], np.ndarray, list[str]]:
    """Generate crossing-count-matched (braid, reidemeister_equiv_view, is_unknot, name) tuples.

    Crucial shortcut-removal step: for each nontrivial knot diagram of crossing count `c`,
    we rejection-sample/scramble an unknot (`0_1`) matching the *exact* same crossing count
    window so naive crossing-count shortcuts cannot succeed!
    """
    rng = np.random.default_rng(seed)
    braids: list[BraidKnot] = []
    views: list[BraidKnot] = []
    labels: list[int] = []
    names: list[str] = []

    unknot_base = KNOT_ZOO["0_1"]
    target_counts: list[int] = []

    # 1. Nontrivial knots in [c_min, c_max]
    for _ in range(n_pairs):
        kname = str(rng.choice(nontrivial_names))
        base = KNOT_ZOO[kname]
        picked = None
        for _attempt in range(25):
            moves = int(rng.integers(n_moves_range[0], n_moves_range[1] + 1))
            sc = random_scramble(base, rng, n_moves=moves, max_strands=5, max_crossings=c_max)
            if c_min <= sc.n_crossings <= c_max:
                picked = sc
                break
        if picked is None:
            # Pad with random R2 pairs to land cleanly inside [c_min, c_max].
            picked = base
            while picked.n_crossings + 2 <= c_min:
                pos = int(rng.integers(0, picked.n_crossings + 1))
                g = int(rng.integers(1, picked.n_strands))
                picked = BraidKnot(picked.n_strands, picked.word[:pos] + (g, -g) + picked.word[pos:])
            picked = random_scramble(picked, rng, n_moves=6, max_strands=5, max_crossings=c_max)
        # Positive contrastive view: another Reidemeister-equivalent diagram of SAME knot!
        view = random_scramble(picked, rng, n_moves=int(rng.integers(4, 10)), max_strands=5, max_crossings=c_max + 2)
        braids.append(picked)
        views.append(view)
        labels.append(0)
        names.append(kname)
        target_counts.append(picked.n_crossings)

    # 2. Unknots matched EXACTLY to the nontrivial crossing counts!
    for tc in target_counts:
        picked_u = None
        for _attempt in range(30):
            # Grow quickly to tc via R2/R1 then mix with R3 moves (keeps exact knot type 0_1!).
            cur = unknot_base
            while cur.n_crossings < tc:
                if cur.n_crossings + 2 <= tc and (cur.n_strands >= 4 or rng.random() < 0.65):
                    pos = int(rng.integers(0, cur.n_crossings + 1))
                    g = int(rng.integers(1, cur.n_strands))
                    sgn = 1 if rng.random() < 0.5 else -1
                    cur = BraidKnot(cur.n_strands, cur.word[:pos] + (sgn * g, -sgn * g) + cur.word[pos:])
                elif cur.n_strands < 5:
                    pos = int(rng.integers(0, cur.n_crossings + 1))
                    sgn = 1 if rng.random() < 0.5 else -1
                    cur = BraidKnot(cur.n_strands + 1, cur.word[:pos] + (sgn * cur.n_strands,) + cur.word[pos:])
                else:
                    break
            if cur.n_crossings == tc:
                # Apply crossing-preserving R3/commute/cyclic shuffling so R2 pairs are thoroughly buried!
                cur = random_scramble(cur, rng, n_moves=int(rng.integers(10, 20)), max_strands=5, max_crossings=tc)
                if cur.n_crossings >= max(c_min, tc - 2):
                    picked_u = cur
                    break
        if picked_u is None:
            cur = unknot_base
            while cur.n_crossings + 2 <= tc:
                pos = int(rng.integers(0, cur.n_crossings + 1))
                g = int(rng.integers(1, cur.n_strands))
                cur = BraidKnot(cur.n_strands, cur.word[:pos] + (g, -g) + cur.word[pos:])
            picked_u = random_scramble(cur, rng, n_moves=8, max_strands=5, max_crossings=tc)
        view_u = random_scramble(picked_u, rng, n_moves=int(rng.integers(4, 10)), max_strands=5, max_crossings=c_max + 2)
        braids.append(picked_u)
        views.append(view_u)
        labels.append(1)
        names.append("0_1")

    perm = rng.permutation(len(braids))
    return (
        [braids[i] for i in perm],
        [views[i] for i in perm],
        np.array([labels[i] for i in perm], dtype=np.float32),
        [names[i] for i in perm],
    )


def _eval_cls(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = (probs >= 0.5).astype(np.float32)
    acc = float(np.mean(preds == labels))
    # ROC-AUC via rank statistic (exact, zero sklearn dependency!)
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    if len(pos) > 0 and len(neg) > 0:
        auc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    else:
        auc = float("nan")
    return {"acc": acc, "roc_auc": auc}


def _train_mlp(
    tr_b: list[BraidKnot],
    tr_y: np.ndarray,
    epochs: int = 35,
    seed: int = 0,
) -> ShortcutStatsMLP:
    torch.manual_seed(seed)
    x = torch.from_numpy(np.stack([crossing_stats_features(b) for b in tr_b], axis=0))
    y = torch.from_numpy(tr_y)
    model = ShortcutStatsMLP(in_dim=8, hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(tr_b))
        for s in range(0, len(tr_b), 64):
            idx = perm[s : s + 64]
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def _train_gnn(
    tr_b: list[BraidKnot],
    tr_v: list[BraidKnot],
    tr_y: np.ndarray,
    inv_weight: float = 0.0,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[CrossingGNN, list[dict[str, float]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CrossingGNN(in_dim=7, d=96, n_layers=4, emb_dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    y_t = torch.from_numpy(tr_y)
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_b))
        loss_sum = 0.0
        n_b = 0
        for s in range(0, len(tr_b), batch_size):
            idx = perm[s : s + batch_size]
            bg1 = collate_braids([tr_b[int(i)] for i in idx])
            yb = y_t[idx]
            logits1, z1 = model(bg1)
            loss = F.binary_cross_entropy_with_logits(logits1, yb)
            if inv_weight > 0.0:
                bg2 = collate_braids([tr_v[int(i)] for i in idx])
                logits2, z2 = model(bg2)
                loss_cls = 0.5 * (loss + F.binary_cross_entropy_with_logits(logits2, yb))
                # Exact Reidemeister invariance consistency: cosine align equivalent diagrams + logit consistency!
                loss_inv = (1.0 - (z1 * z2).sum(dim=-1)).mean() + 0.25 * F.mse_loss(
                    torch.sigmoid(logits1), torch.sigmoid(logits2)
                )
                loss = loss_cls + inv_weight * loss_inv
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"    [gnn inv={inv_weight:.1f}] ep {ep:2d}/{epochs} | loss={loss_sum/n_b:.4f}")
        hist.append({"epoch": ep, "loss": loss_sum / max(n_b, 1)})
    model.eval()
    return model, hist


@torch.no_grad()
def _predict_gnn(model: CrossingGNN, braids: list[BraidKnot]) -> tuple[np.ndarray, np.ndarray]:
    probs = []
    embs = []
    for s in range(0, len(braids), 128):
        bg = collate_braids(braids[s : s + 128])
        logits, z = model(bg)
        probs.append(torch.sigmoid(logits).numpy())
        embs.append(z.numpy())
    return np.concatenate(probs), np.concatenate(embs, axis=0)


def _measure_reidemeister_stability(
    model: CrossingGNN, braids: list[BraidKnot], views: list[BraidKnot]
) -> dict[str, float]:
    p1, z1 = _predict_gnn(model, braids)
    p2, z2 = _predict_gnn(model, views)
    cos_sim = float(np.mean(np.sum(z1 * z2, axis=1)))
    flip_rate = float(np.mean((p1 >= 0.5) != (p2 >= 0.5)))
    prob_mae = float(np.mean(np.abs(p1 - p2)))
    return {"cosine_sim": cos_sim, "flip_rate": flip_rate, "prob_mae": prob_mae}


def run_full_benchmark(out_json: str | Path = "results/benchmark.json", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[unknot] 1/4 generating shortcut-controlled knot splits...")
    tr_b, tr_v, tr_y, _ = _sample_balanced_split(1200, TRAIN_NONTRIVIAL, c_min=4, c_max=11, seed=seed)
    id_b, id_v, id_y, _ = _sample_balanced_split(200, TRAIN_NONTRIVIAL, c_min=4, c_max=11, seed=seed + 100)
    ood_c_b, ood_c_v, ood_c_y, _ = _sample_balanced_split(160, TRAIN_NONTRIVIAL, c_min=12, c_max=17, seed=seed + 200)
    ood_k_b, ood_k_v, ood_k_y, _ = _sample_balanced_split(160, OOD_KNOT_TYPES, c_min=6, c_max=14, seed=seed + 300)

    print(f"  train={len(tr_b)}, id_test={len(id_b)}, ood_crossings={len(ood_c_b)}, ood_knots={len(ood_k_b)}")

    # Print shortcut audit mean crossing count difference!
    c_u = float(np.mean([b.n_crossings for b, y in zip(tr_b, tr_y, strict=True) if y == 1]))
    c_k = float(np.mean([b.n_crossings for b, y in zip(tr_b, tr_y, strict=True) if y == 0]))
    print(f"  crossing-count balance check: unknot={c_u:.2f}, nontrivial={c_k:.2f}")

    print("[unknot] 2/4 training ShortcutStatsMLP, Vanilla GNN, and R-GNN (Reidemeister-invariant)...")
    mlp = _train_mlp(tr_b, tr_y, epochs=40, seed=seed)
    gnn_vanilla, _ = _train_gnn(tr_b, tr_v, tr_y, inv_weight=0.0, epochs=28, seed=seed)
    gnn_inv, inv_hist = _train_gnn(tr_b, tr_v, tr_y, inv_weight=0.75, epochs=28, seed=seed)

    # Save R-GNN checkpoint for CLI & viz
    Path("artifacts").mkdir(exist_ok=True)
    torch.save(gnn_inv.state_dict(), "artifacts/r_gnn.pt")

    print("[unknot] 3/4 evaluating classification, OOD generalization, and invariance stability...")
    splits = {
        "id_test": (id_b, id_v, id_y),
        "ood_crossings": (ood_c_b, ood_c_v, ood_c_y),
        "ood_knot_types": (ood_k_b, ood_k_v, ood_k_y),
    }
    eval_out: dict[str, Any] = {}
    for sp_name, (bs, vs, ys) in splits.items():
        with torch.no_grad():
            p_mlp = torch.sigmoid(mlp(torch.from_numpy(np.stack([crossing_stats_features(b) for b in bs])))).numpy()
        p_van, _ = _predict_gnn(gnn_vanilla, bs)
        p_inv, _ = _predict_gnn(gnn_inv, bs)
        p_alex = np.array([1.0 if is_alexander_trivial(b) else 0.0 for b in bs], dtype=np.float32)

        eval_out[sp_name] = {
            "n": len(bs),
            "shortcut_mlp": _eval_cls(p_mlp, ys),
            "vanilla_gnn": {**_eval_cls(p_van, ys), "stability": _measure_reidemeister_stability(gnn_vanilla, bs, vs)},
            "r_gnn": {**_eval_cls(p_inv, ys), "stability": _measure_reidemeister_stability(gnn_inv, bs, vs)},
            "alexander_oracle": _eval_cls(p_alex, ys),
        }
        e = eval_out[sp_name]
        print(
            f"  [{sp_name:14s}] AUC: MLP={e['shortcut_mlp']['roc_auc']:.3f} | "
            f"VanillaGNN={e['vanilla_gnn']['roc_auc']:.3f} (flip {e['vanilla_gnn']['stability']['flip_rate']*100:.1f}%) | "
            f"R-GNN={e['r_gnn']['roc_auc']:.3f} (flip {e['r_gnn']['stability']['flip_rate']*100:.1f}%) | "
            f"Alex={e['alexander_oracle']['roc_auc']:.3f}"
        )

    print("[unknot] 4/4 benchmarking unknotting search (Greedy vs Random vs Best-First vs R-GNN Guided)...")
    # Construct 30 hard scrambled unknots (no immediate greedy R1/R2 trap subset + general scrambled!).
    rng_s = np.random.default_rng(999)
    hard_instances = [KNOT_ZOO["hard_unknot"]]
    for _ in range(29):
        u_sc = random_scramble(KNOT_ZOO["hard_unknot"], rng_s, n_moves=int(rng_s.integers(3, 9)), max_strands=5, max_crossings=14)
        hard_instances.append(u_sc)

    def _score_rgnn(cands: list[BraidKnot]) -> np.ndarray:
        probs, _ = _predict_gnn(gnn_inv, cands)
        return probs

    search_out: dict[str, Any] = {}
    for s_name in ("greedy_r1_r2", "random_walk", "best_first_crossings", "best_first_rgnn"):
        solved = 0
        expansions = []
        min_cs = []
        for idx_i, inst in enumerate(hard_instances):
            if s_name == "greedy_r1_r2":
                r = greedy_simplify(inst)
            elif s_name == "random_walk":
                r = random_walk_unknot(inst, max_expanded=250, seed=idx_i)
            elif s_name == "best_first_crossings":
                r = best_first_unknot(inst, max_expanded=250, score_fn=None, gnn_weight=0.0)
            else:
                r = best_first_unknot(inst, max_expanded=250, score_fn=_score_rgnn, gnn_weight=2.2)
            if r.solved:
                solved += 1
                expansions.append(r.n_expanded)
            min_cs.append(r.min_crossings)
        search_out[s_name] = {
            "n_instances": len(hard_instances),
            "solve_rate": solved / len(hard_instances),
            "median_expanded_solved": float(np.median(expansions)) if expansions else float("nan"),
            "mean_expanded_solved": float(np.mean(expansions)) if expansions else float("nan"),
            "mean_min_crossings": float(np.mean(min_cs)),
        }
        so = search_out[s_name]
        print(
            f"  [{s_name:22s}] solved={so['solve_rate']*100:5.1f}% | "
            f"med_exp={so['median_expanded_solved']:.1f} | mean_min_c={so['mean_min_crossings']:.2f}"
        )

    # Probe exact unknot-vs-nontrivial score on famous zoo examples (including granny vs square!).
    zoo_probes = {}
    z_names = ["0_1", "hard_unknot", "3_1", "4_1", "6_2", "8_19", "3_1#3_1", "3_1#-3_1"]
    p_z, _ = _predict_gnn(gnn_inv, [KNOT_ZOO[n] for n in z_names])
    for n, p in zip(z_names, p_z, strict=True):
        zoo_probes[n] = {"r_gnn_p_unknot": float(p), "alex_trivial": bool(is_alexander_trivial(KNOT_ZOO[n]))}

    report = {
        "meta": {
            "n_train": len(tr_b),
            "train_mean_crossings_unknot": c_u,
            "train_mean_crossings_nontrivial": c_k,
            "elapsed_seconds": time.perf_counter() - t0,
        },
        "splits": eval_out,
        "search": search_out,
        "zoo_probes": zoo_probes,
        "r_gnn_history": inv_hist,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[unknot] saved benchmark -> {out_p} ({report['meta']['elapsed_seconds']:.1f}s)")
    return report
