from __future__ import annotations

import itertools
import random
from numbers import Integral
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


def _as_count(name: str, value: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    return int(value)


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
    # Child indices give a topological order. Reduction preserves reachability,
    # including precedence implied by paths of two or more edges.
    order_prob = 1.0 - parallelism_prob
    edges = [pair for pair in itertools.combinations(children, 2) if rng.random() < order_prob]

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

    for source, target in itertools.combinations(children, 2):
        if rng.random() < choice_merge_prob:
            dag.add_edge(source, target)

    edges = list(dag.edges)
    if edges:
        start_nodes = [c for c in children if dag.in_degree(c) == 0]
        end_nodes = [c for c in children if dag.out_degree(c) == 0]

        if choice_cycle_prob > 0.0:
            for i, source in enumerate(children):
                reachable = nx.descendants(dag, source)
                # Sample in child order so the seed is independent of set iteration.
                for target in children[i + 1 :]:
                    if target in reachable and rng.random() < choice_cycle_prob:
                        edges.append((target, source))

        # Avoid a degenerate single deterministic chain with no choice or cycle.
        has_cycle = len(edges) > dag.number_of_edges()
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
        Maximum nesting depth (>= 0). Depth 0 allows only a single ``Activity``.
        At depth 1, all children of a composite are activities.
    choice_prob : float, default=0.4
        Probability in [0, 1] that a composite node is a ``ChoiceGraph`` rather
        than a ``PartialOrder``.
    choice_merge_prob : float, default=0.5
        Probability in [0, 1] of adding internal directed edges (merging or
        chaining paths) between nodes inside a ``ChoiceGraph``. ``0.0`` produces
        pure XOR choices (unless ``choice_cycle_prob > 0``).
    choice_cycle_prob : float, default=0.15
        Probability of adding a back-edge for each pair connected by a forward
        path. With no forward edges, this is the probability of a do-redo loop
        instead of an exclusive choice. ``0.0`` produces acyclic choice graphs.
    parallelism_prob : float, default=0.5
        Probability of omitting each candidate forward edge before transitive
        reduction. An indirect path still orders the pair, so the fraction of
        concurrent pairs can be lower. ``0.0`` produces a sequence and ``1.0``
        produces a fully parallel block.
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

    Raises
    ------
    TypeError
        If an activity count, child count or depth is not an integer.
    ValueError
        If the bounds or probabilities are invalid or no activity count in
        the requested range satisfies the branching and depth constraints.
    """
    min_activities = _as_count("min_activities", min_activities)
    max_activities = _as_count("max_activities", max_activities)
    max_depth = _as_count("max_depth", max_depth)
    min_children = _as_count("min_children", min_children)
    max_children = _as_count("max_children", max_children)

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

    def _can_expand(extra: int, depth: int) -> bool:
        # Replacing a leaf with k children adds k - 1 leaves. If we can
        # reach the final level along one branch, its last split can absorb
        # any surplus. Otherwise every split must also obey max_children.
        max_splits = extra // (min_children - 1)
        return max_splits >= depth or extra <= max_splits * (max_children - 1)

    if max_depth == 0 or min_children == 2:
        num_activities = rng.randint(min_activities, 1 if max_depth == 0 else max_activities)
    else:
        feasible = [
            n
            for n in range(min_activities, max_activities + 1)
            if _can_expand(n - 1, max_depth)
        ]
        if not feasible:
            raise ValueError(
                "No activity count in the requested range satisfies "
                "min_children, max_children and max_depth."
            )
        num_activities = rng.choice(feasible)

    def _child_budgets(total: int, depth: int) -> list[int]:
        if depth == 1:
            return [1] * total
        high = min(max_children, total)
        if min_children == 2:
            # Every positive partition works when two children suffice.
            return _partition_budget(rng, total, rng.randint(min_children, high))

        # Reserve one leaf per child. Any feasible remainder can go to
        # one child, so each choice below leaves a valid completion.
        counts = [k for k in range(min_children, high + 1) if _can_expand(total - k, depth - 1)]
        count = rng.choice(counts)
        extra = total - count
        budgets = []
        for _ in range(count - 1):
            shares = [
                n
                for n in range(extra + 1)
                if _can_expand(n, depth - 1) and _can_expand(extra - n, depth - 1)
            ]
            share = rng.choice(shares)
            budgets.append(1 + share)
            extra -= share
        budgets.append(1 + extra)
        rng.shuffle(budgets)
        return budgets

    def _next_label() -> str:
        if used_labels and rng.random() < duplicate_prob:
            return rng.choice(used_labels)
        label = next(labels)
        used_labels.append(label)
        return label

    def _build(n_activities: int, remaining_depth: int) -> TaggedPOWL:
        min_freq, max_freq = _sample_freqs(rng, skippable_prob, repeatable_prob)

        if n_activities == 1:
            return Activity(label=_next_label(), min_freq=min_freq, max_freq=max_freq)

        budgets = _child_budgets(n_activities, remaining_depth)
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
