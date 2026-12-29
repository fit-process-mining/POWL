from __future__ import annotations

import itertools
import random
from string import ascii_uppercase
from typing import Iterator, Optional

import networkx as nx

from powl.objects.tagged_powl.activity import Activity
from powl.objects.tagged_powl.base import TaggedPOWL
from powl.objects.tagged_powl.choice_graph import ChoiceGraph
from powl.objects.tagged_powl.partial_order import PartialOrder


def _iter_activity_labels() -> Iterator[str]:
    """Yield activity labels: A, B, ..., Z, AA, AB, ..."""
    for length in itertools.count(1):
        for chars in itertools.product(ascii_uppercase, repeat=length):
            yield "".join(chars)


def _validate_probability(name: str, value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}.")


def _sample_freqs(
    rng: random.Random,
    skippable_prob: float,
    repeatable_prob: float,
) -> tuple[int, Optional[int]]:
    min_freq = 0 if rng.random() < skippable_prob else 1
    max_freq = None if rng.random() < repeatable_prob else 1
    return min_freq, max_freq


def _partition_budget(
    rng: random.Random,
    total: int,
    parts: int,
) -> list[int]:
    """Randomly split ``total`` into ``parts`` positive integers summing to ``total``."""
    cuts = sorted(rng.sample(range(1, total), parts - 1))
    bounds = [0, *cuts, total]
    return [bounds[i + 1] - bounds[i] for i in range(parts)]


def _build_partial_order(
    children: list[TaggedPOWL],
    *,
    parallelism_prob: float,
    min_freq: int,
    max_freq: Optional[int],
    rng: random.Random,
) -> PartialOrder:
    order_prob = 1.0 - parallelism_prob
    edges: list[tuple[TaggedPOWL, TaggedPOWL]] = []
    for i in range(len(children)):
        for j in range(i + 1, len(children)):
            if rng.random() < order_prob:
                edges.append((children[i], children[j]))

    model = PartialOrder(
        nodes=children,
        edges=edges,
        min_freq=min_freq,
        max_freq=max_freq,
    )
    model.validate_and_remove_transitive_edges()
    return model


def _build_choice_graph(
    children: list[TaggedPOWL],
    *,
    choice_merge_prob: float,
    choice_cycle_prob: float,
    min_freq: int,
    max_freq: Optional[int],
    rng: random.Random,
) -> ChoiceGraph:
    dag = nx.DiGraph()
    dag.add_nodes_from(children)

    forward_edges: list[tuple[TaggedPOWL, TaggedPOWL]] = []
    for i in range(len(children)):
        for j in range(i + 1, len(children)):
            if rng.random() < choice_merge_prob:
                edge = (children[i], children[j])
                forward_edges.append(edge)
                dag.add_edge(*edge)

    edges: list[tuple[TaggedPOWL, TaggedPOWL]] = list(forward_edges)

    if forward_edges:
        start_nodes = [c for c in children if dag.in_degree(c) == 0]
        end_nodes = [c for c in children if dag.out_degree(c) == 0]

        if choice_cycle_prob > 0.0:
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    if nx.has_path(dag, children[i], children[j]) and rng.random() < choice_cycle_prob:
                        edges.append((children[j], children[i]))

        # Avoid a degenerate single deterministic chain with no choice or cycle.
        has_cycle = len(edges) > len(forward_edges)
        is_single_chain = (
            not has_cycle
            and len(start_nodes) == 1
            and len(end_nodes) == 1
            and all(dag.in_degree(c) <= 1 and dag.out_degree(c) <= 1 for c in children)
        )
        if is_single_chain:
            if rng.random() < 0.5:
                candidates = [c for c in children if c not in end_nodes]
                end_nodes.append(rng.choice(candidates))
            else:
                candidates = [c for c in children if c not in start_nodes]
                start_nodes.append(rng.choice(candidates))
    elif choice_cycle_prob > 0.0 and rng.random() < choice_cycle_prob:
        # Build a do-redo loop structure when no forward merging edges were added.
        do_node = children[0]
        for redo_node in children[1:]:
            edges.append((do_node, redo_node))
            edges.append((redo_node, do_node))
        start_nodes = [do_node]
        end_nodes = [do_node]
    else:
        # Pure exclusive choice (XOR).
        start_nodes = list(children)
        end_nodes = list(children)

    model = ChoiceGraph(
        nodes=children,
        edges=edges,
        start_nodes=start_nodes,
        end_nodes=end_nodes,
        min_freq=min_freq,
        max_freq=max_freq,
    )
    model.validate_connectivity()
    return model


def generate_powl(
    min_activities: int = 4,
    max_activities: int = 12,
    max_depth: int = 3,
    choice_prob: float = 0.4,
    choice_merge_prob: float = 0.5,
    choice_cycle_prob: float = 0.15,
    parallelism_prob: float = 0.5,
    skippable_prob: float = 0.15,
    repeatable_prob: float = 0.1,
    duplicate_prob: float = 0.0,
    min_children: int = 2,
    max_children: int = 4,
    seed: Optional[int] = None,
) -> TaggedPOWL:
    """Generate a random, structurally valid POWL model with tunable parameters.

    Parameters
    ----------
    min_activities : int, default=4
        Minimum number of activity leaves in the generated model (>= 1).
    max_activities : int, default=12
        Maximum number of activity leaves in the generated model (>= min_activities).
    max_depth : int, default=3
        Maximum nesting depth (>= 0). Depth 0 produces a single ``Activity``;
        depth 1 produces a single composite node over activities, and so on.
    choice_prob : float, default=0.4
        Probability in [0, 1] that a composite node is a ``ChoiceGraph`` rather
        than a ``PartialOrder``.
    choice_merge_prob : float, default=0.5
        Probability in [0, 1] of adding internal directed edges (merging or
        chaining paths) between nodes inside a ``ChoiceGraph``. ``0.0`` produces
        pure XOR choices (unless ``choice_cycle_prob > 0``).
    choice_cycle_prob : float, default=0.15
        Probability in [0, 1] of adding cycle/back-edges inside a ``ChoiceGraph``.
        ``0.0`` produces acyclic choice graphs.
    parallelism_prob : float, default=0.5
        Probability in [0, 1] that a pair of children in a ``PartialOrder`` is
        concurrent rather than ordered. ``0.0`` produces pure sequences; ``1.0``
        produces fully parallel blocks.
    skippable_prob : float, default=0.15
        Probability in [0, 1] that a generated node is skippable (``min_freq=0``).
    repeatable_prob : float, default=0.1
        Probability in [0, 1] that a generated node is repeatable (``max_freq=None``).
    duplicate_prob : float, default=0.0
        Probability in [0, 1] of reusing an already-generated activity label.
    min_children : int, default=2
        Minimum number of children per composite node (>= 2).
    max_children : int, default=4
        Maximum preferred number of children per composite node (>= min_children).
        May be exceeded at the final nesting level if needed to fit the activity budget.
    seed : int or None, default=None
        Optional random seed for reproducible generation.

    Returns
    -------
    TaggedPOWL
        A randomly generated POWL model (``Activity``, ``PartialOrder``, or ``ChoiceGraph``).
    """
    if min_activities < 1:
        raise ValueError(f"min_activities must be >= 1, got {min_activities!r}.")
    if max_activities < min_activities:
        raise ValueError(
            f"max_activities ({max_activities}) must be >= min_activities ({min_activities})."
        )
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth!r}.")
    if max_depth == 0 and min_activities > 1:
        raise ValueError(
            "max_depth=0 can only generate a single Activity (min_activities must be 1)."
        )
    if min_children < 2:
        raise ValueError(f"min_children must be >= 2, got {min_children!r}.")
    if max_children < min_children:
        raise ValueError(
            f"max_children ({max_children}) must be >= min_children ({min_children})."
        )

    for name, prob in (
        ("choice_prob", choice_prob),
        ("choice_merge_prob", choice_merge_prob),
        ("choice_cycle_prob", choice_cycle_prob),
        ("parallelism_prob", parallelism_prob),
        ("skippable_prob", skippable_prob),
        ("repeatable_prob", repeatable_prob),
        ("duplicate_prob", duplicate_prob),
    ):
        _validate_probability(name, prob)

    rng = random.Random(seed)
    labels = _iter_activity_labels()
    used_labels: list[str] = []

    upper_activities = 1 if max_depth == 0 else max_activities
    num_activities = rng.randint(min_activities, upper_activities)

    def _next_label() -> str:
        if used_labels and rng.random() < duplicate_prob:
            return rng.choice(used_labels)
        label = next(labels)
        used_labels.append(label)
        return label

    def _build(n_activities: int, remaining_depth: int) -> TaggedPOWL:
        min_freq, max_freq = _sample_freqs(rng, skippable_prob, repeatable_prob)

        if n_activities == 1 or remaining_depth == 0:
            return Activity(label=_next_label(), min_freq=min_freq, max_freq=max_freq)

        if remaining_depth == 1:
            budgets = [1] * n_activities
        else:
            low = min(min_children, n_activities)
            high = min(max_children, n_activities)
            num_children = rng.randint(low, high)
            budgets = _partition_budget(rng, n_activities, num_children)

        children = [_build(budget, remaining_depth - 1) for budget in budgets]

        if rng.random() < choice_prob:
            return _build_choice_graph(
                children,
                choice_merge_prob=choice_merge_prob,
                choice_cycle_prob=choice_cycle_prob,
                min_freq=min_freq,
                max_freq=max_freq,
                rng=rng,
            )
        return _build_partial_order(
            children,
            parallelism_prob=parallelism_prob,
            min_freq=min_freq,
            max_freq=max_freq,
            rng=rng,
        )

    return _build(num_activities, max_depth)
