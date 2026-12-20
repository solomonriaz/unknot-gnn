"""Tests for exact knot invariants, all 8 mixed-sign R3 moves, hard unknot, GNN, and search."""

from __future__ import annotations

import numpy as np
import torch

from unknot_gnn.knots import (
    KNOT_ZOO,
    alexander_poly,
    kauffman_bracket_jones,
    knot_determinant,
    r1_destabilize,
    r2_cancel,
    random_scramble,
)
from unknot_gnn.models import CrossingGNN, collate_braids
from unknot_gnn.search import best_first_unknot, greedy_simplify


def test_knot_zoo_exact_invariants_and_single_component() -> None:
    expected_alex = {
        "0_1": (1,),
        "3_1": (1, -1, 1),
        "4_1": (1, -3, 1),
        "5_1": (1, -1, 1, -1, 1),
        "5_2": (2, -3, 2),
        "6_1": (2, -5, 2),
        "7_1": (1, -1, 1, -1, 1, -1, 1),
        "hard_unknot": (1,),
    }
    for name, bk in KNOT_ZOO.items():
        assert bk.is_knot(), f"{name} is not a single-component knot!"
        if name in expected_alex:
            assert alexander_poly(bk) == expected_alex[name], name
    assert knot_determinant(KNOT_ZOO["3_1"]) == 3
    assert knot_determinant(KNOT_ZOO["4_1"]) == 5
    # Granny and square share Alexander polynomial but differ in Jones!
    assert alexander_poly(KNOT_ZOO["3_1#3_1"]) == alexander_poly(KNOT_ZOO["3_1#-3_1"])
    assert kauffman_bracket_jones(KNOT_ZOO["3_1#3_1"], 10) != kauffman_bracket_jones(KNOT_ZOO["3_1#-3_1"], 10)


def test_reidemeister_moves_preserve_alexander_and_jones() -> None:
    rng = np.random.default_rng(7)
    for name in ("0_1", "3_1", "4_1", "5_2", "7_3", "7_5", "8_19", "hard_unknot"):
        bk = KNOT_ZOO[name]
        ap0 = alexander_poly(bk)
        for _ in range(10):
            sc = random_scramble(bk, rng, n_moves=18, max_strands=5, max_crossings=18)
            assert sc.is_knot()
            assert alexander_poly(sc) == ap0, f"{name} failed invariance: {sc}"
            if sc.n_crossings <= 9:
                assert kauffman_bracket_jones(sc, 9) == kauffman_bracket_jones(bk, 9)


def test_hard_unknot_traps_greedy_but_search_solves() -> None:
    hu = KNOT_ZOO["hard_unknot"]
    assert len(r1_destabilize(hu)) == 0
    assert len(r2_cancel(hu)) == 0
    assert not greedy_simplify(hu).solved
    res = best_first_unknot(hu, max_expanded=400)
    assert res.solved


def test_crossing_gnn_forward() -> None:
    bg = collate_braids([KNOT_ZOO["0_1"], KNOT_ZOO["3_1"], KNOT_ZOO["hard_unknot"]])
    model = CrossingGNN(d=32, n_layers=2, emb_dim=16)
    logits, z = model(bg)
    assert logits.shape == (3,)
    assert z.shape == (3, 16)
    assert torch.isfinite(logits).all()
