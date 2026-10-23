"""
Complementary pair of DAGs on the fixed node order X0, X1, ..., X{N-1}.

  graph_a : parents(Xi) = {Xj : j < i, (i - j) odd}
  graph_b : parents(Xi) = {Xj : j < i, (i - j) even}

Every earlier node is a parent of Xi in exactly one of the two graphs, so the
column-wise union of parents over the pair is the fully-connected DAG used by
the naive baseline. A model that applies one fixed parent set per column (without
identifying the graph from the context) can therefore do no better than naive.

Templates are built directly in index order instead of through
compile_template_from_structure: its LIFO Kahn sort would reorder the two
disconnected chains of graph_b, breaking the column alignment between the graphs.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .bn_template import BNTemplate
from .binary_bn import BNError


COMPLEMENTARY_PAIR_NAMES = ["graph_a", "graph_b"]


def _template_from_parent_sets(parent_sets: Sequence[Sequence[int]]) -> BNTemplate:
    """Build a BNTemplate whose columns are X0..X{N-1} in index order."""
    parent_idx: List[np.ndarray] = []
    for i, parents in enumerate(parent_sets):
        arr = np.asarray(sorted(parents), dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= i):
            raise BNError(f"Parents of X{i} must be in [0, {i}), got {arr.tolist()}")
        parent_idx.append(arr)
    n = len(parent_sets)
    return BNTemplate(
        topo_nodes=[f"X{i}" for i in range(n)],
        parent_idx=parent_idx,
        num_nodes=n,
    )


def get_complementary_pair_templates(num_nodes: int) -> List[BNTemplate]:
    """Return [graph_a, graph_b] templates (see module docstring)."""
    if num_nodes < 2:
        raise BNError(f"num_nodes must be >= 2, got {num_nodes}")
    odd = [[j for j in range(i) if (i - j) % 2 == 1] for i in range(num_nodes)]
    even = [[j for j in range(i) if (i - j) % 2 == 0] for i in range(num_nodes)]
    templates = [_template_from_parent_sets(odd), _template_from_parent_sets(even)]

    for i in range(num_nodes):
        a = set(templates[0].parent_idx[i].tolist())
        b = set(templates[1].parent_idx[i].tolist())
        if a & b or (a | b) != set(range(i)):
            raise BNError(f"Pair is not complementary at X{i}: A={sorted(a)}, B={sorted(b)}")
    return templates


def get_complementary_pair_names() -> List[str]:
    return list(COMPLEMENTARY_PAIR_NAMES)
