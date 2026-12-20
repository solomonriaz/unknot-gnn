"""Unknotting search algorithms: Greedy R1/R2, Random Walk, Heuristic Best-First, and R-GNN Guided Search."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from unknot_gnn.knots import BraidKnot, r1_destabilize, r2_cancel, r3_and_commute_neighbors


@dataclass
class SearchResult:
    solved: bool
    n_expanded: int
    min_crossings: int
    final_crossings: int
    path: list[BraidKnot]


def _is_unknotted_base(b: BraidKnot) -> bool:
    return b.n_crossings <= 1 or b.n_strands <= 1


def greedy_simplify(start: BraidKnot, max_steps: int = 40) -> SearchResult:
    """Strictly crossing-reducing R1/R2 greedy baseline (gets trapped on hard unknots)."""
    cur = start
    path = [cur]
    for _ in range(max_steps):
        if _is_unknotted_base(cur):
            return SearchResult(True, len(path), cur.n_crossings, cur.n_crossings, path)
        cands = r2_cancel(cur) + r1_destabilize(cur)
        if not cands:
            break
        cur = min(cands, key=lambda b: (b.n_crossings, b.n_strands))
        path.append(cur)
    return SearchResult(
        _is_unknotted_base(cur), len(path), min(b.n_crossings for b in path), cur.n_crossings, path
    )


def random_walk_unknot(
    start: BraidKnot,
    max_expanded: int = 250,
    seed: int = 0,
) -> SearchResult:
    """Random R1/R2/R3/commute walk (always taking reducing moves when available)."""
    rng = np.random.default_rng(seed)
    cur = start
    path = [cur]
    min_c = cur.n_crossings
    for _ in range(max_expanded):
        if _is_unknotted_base(cur):
            return SearchResult(True, len(path), 0, cur.n_crossings, path)
        red = r2_cancel(cur) + r1_destabilize(cur)
        if red:
            cur = red[int(rng.integers(0, len(red)))]
        else:
            lat = r3_and_commute_neighbors(cur, include_commute=True)
            if not lat:
                break
            cur = lat[int(rng.integers(0, len(lat)))]
        min_c = min(min_c, cur.n_crossings)
        path.append(cur)
    return SearchResult(_is_unknotted_base(cur), len(path), min_c, cur.n_crossings, path)


def best_first_unknot(
    start: BraidKnot,
    max_expanded: int = 250,
    score_fn: Callable[[list[BraidKnot]], np.ndarray] | None = None,
    gnn_weight: float = 0.0,
) -> SearchResult:
    """Best-first search over exact planar R1/R2/R3/far-commutation moves.

    When score_fn is None (or gnn_weight == 0), uses crossing/strand heuristic only.
    When score_fn is provided (R-GNN unknot probability), prioritizes R3/commute states
    with higher learned unknot score and lower crossing count.
    """
    visited: set[BraidKnot] = {start}
    parent: dict[BraidKnot, BraidKnot | None] = {start: None}
    counter = 0
    # Lower priority pops first: (priority, counter, knot)
    pq: list[tuple[float, int, BraidKnot]] = [(float(start.n_crossings), counter, start)]
    expanded = 0
    best_node = start

    while pq and expanded < max_expanded:
        _, _, cur = heapq.heappop(pq)
        expanded += 1
        if cur.n_crossings < best_node.n_crossings:
            best_node = cur
        if _is_unknotted_base(cur):
            # Reconstruct exact move path!
            path = []
            node: BraidKnot | None = cur
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return SearchResult(True, expanded, cur.n_crossings, cur.n_crossings, path)

        neighbors = r2_cancel(cur) + r1_destabilize(cur) + r3_and_commute_neighbors(cur, include_commute=True)
        fresh = [nb for nb in neighbors if nb not in visited]
        if not fresh:
            continue
        if score_fn is not None and gnn_weight > 0.0:
            probs = score_fn(fresh)
        else:
            probs = np.zeros(len(fresh), dtype=np.float32)

        for nb, p_unknot in zip(fresh, probs, strict=True):
            visited.add(nb)
            parent[nb] = cur
            counter += 1
            # Slight bonus for reducing crossings/strands, minus R-GNN unknot probability bonus.
            prio = float(nb.n_crossings) + 0.15 * float(nb.n_strands) - gnn_weight * float(p_unknot)
            heapq.heappush(pq, (prio, counter, nb))

    path = []
    node = best_node
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return SearchResult(False, expanded, best_node.n_crossings, best_node.n_crossings, path)
