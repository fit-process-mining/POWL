import networkx as nx
import pytest

import powl
from powl.conversion.variants.to_bpmn import apply as to_bpmn
from powl.general_utils import generate_powl
from powl.io.powl_json import dumps_powl_json, loads_powl_json
from powl.objects import Activity, ChoiceGraph, PartialOrder, TaggedPOWL
from powl.visualization.powl import visualizer as powl_visualizer


def _count_activities(model: TaggedPOWL) -> int:
    if isinstance(model, Activity):
        return 1
    return sum(_count_activities(child) for child in model.children)


def _collect_activities(model: TaggedPOWL) -> list[Activity]:
    if isinstance(model, Activity):
        return [model]
    out: list[Activity] = []
    for child in model.children:
        out.extend(_collect_activities(child))
    return out


def _collect_nodes(model: TaggedPOWL) -> list[TaggedPOWL]:
    if isinstance(model, Activity):
        return [model]
    out: list[TaggedPOWL] = [model]
    for child in model.children:
        out.extend(_collect_nodes(child))
    return out


def _model_depth(model: TaggedPOWL) -> int:
    if isinstance(model, Activity):
        return 0
    return 1 + max(_model_depth(child) for child in model.children)


def _assert_valid_powl(model: TaggedPOWL) -> None:
    if isinstance(model, Activity):
        assert model.min_freq in (0, 1)
        assert model.max_freq in (1, None)
        return

    assert len(model.children) >= 2
    if isinstance(model, PartialOrder):
        model.validate()
        reduced = model.transitive_reduction()
        assert set(model.get_edges()) == set(reduced.edges())
    elif isinstance(model, ChoiceGraph):
        model.validate_connectivity()
        assert len(model.start_nodes()) >= 1
        assert len(model.end_nodes()) >= 1
        for u, v in model.get_edges():
            assert u is not v
    else:
        pytest.fail(f"Unexpected node type: {type(model).__name__}")

    for child in model.children:
        _assert_valid_powl(child)


def test_generate_powl_is_reproducible_with_seed():
    model_a = generate_powl(seed=42)
    model_b = generate_powl(seed=42)

    assert model_a.same_structure(model_b)
    _assert_valid_powl(model_a)


def test_generate_powl_respects_activity_bounds_and_depth():
    for seed in range(25):
        model = generate_powl(
            min_activities=5,
            max_activities=9,
            max_depth=2,
            seed=seed,
        )
        _assert_valid_powl(model)
        assert 5 <= _count_activities(model) <= 9
        assert _model_depth(model) <= 2


def test_generate_powl_reserves_enough_leaves_for_every_composite():
    # Five leaves require a split of 1 + 1 + 3. A fourth child would
    # leave only two leaves for the nested composite.
    for seed in range(25):
        model = generate_powl(5, 5, min_children=3, max_children=4, seed=seed)
        assert sorted(_count_activities(child) for child in model.children) == [1, 1, 3]
        assert _model_depth(model) == 2
        _assert_valid_powl(model)


@pytest.mark.parametrize("depth", [1, 2, 3, 5])
def test_generate_powl_enforces_child_bounds_recursively(depth):
    def check_children(node, remaining):
        if isinstance(node, Activity):
            return
        assert remaining > 0
        assert len(node.children) >= 4
        if remaining > 1:
            assert len(node.children) <= 5
        for child in node.children:
            check_children(child, remaining - 1)

    for seed in range(20):
        model = generate_powl(14, 23, max_depth=depth, min_children=4, max_children=5, seed=seed)
        assert 14 <= _count_activities(model) <= 23
        check_children(model, depth)
        _assert_valid_powl(model)


def test_generate_powl_skips_impossible_activity_counts_in_a_range():
    for seed in range(10):
        single = generate_powl(1, 2, min_children=3, seed=seed)
        assert isinstance(single, Activity)
        # With ternary branching, 4 and 6 leaves are both impossible at
        # depth 3. A third expansion would need at least 7 leaves.
        model = generate_powl(4, 6, max_depth=3, min_children=3, max_children=3, seed=seed)
        assert _count_activities(model) == 5
        assert len(model.children) == 3


def test_generate_powl_allows_overflow_only_at_the_last_level():
    model = generate_powl(6, 6, max_depth=2, min_children=3, max_children=3, seed=0)
    assert sorted(_count_activities(child) for child in model.children) == [1, 1, 4]
    assert _model_depth(model) == 2


def test_generate_powl_depth_zero_produces_single_activity():
    model = generate_powl(min_activities=1, max_activities=5, max_depth=0, seed=7)

    assert isinstance(model, Activity)
    assert model.label == "A"
    assert _model_depth(model) == 0


def test_generate_powl_depth_one_places_all_activities_directly_under_root():
    model = generate_powl(min_activities=7, max_activities=7, max_depth=1, seed=3)

    assert not isinstance(model, Activity)
    assert _model_depth(model) == 1
    assert _count_activities(model) == 7
    assert all(isinstance(child, Activity) for child in model.children)


def test_generate_powl_choice_prob_extremes():
    po_only = generate_powl(
        min_activities=8,
        max_activities=8,
        max_depth=3,
        choice_prob=0.0,
        seed=11,
    )
    po_composites = [n for n in _collect_nodes(po_only) if not isinstance(n, Activity)]
    assert po_composites
    assert all(isinstance(n, PartialOrder) for n in po_composites)

    cg_only = generate_powl(
        min_activities=8,
        max_activities=8,
        max_depth=3,
        choice_prob=1.0,
        seed=11,
    )
    cg_composites = [n for n in _collect_nodes(cg_only) if not isinstance(n, Activity)]
    assert cg_composites
    assert all(isinstance(n, ChoiceGraph) for n in cg_composites)


def test_generate_powl_parallelism_prob_extremes():
    # parallelism_prob = 1.0 -> all PartialOrders have zero edges (fully parallel)
    parallel_model = generate_powl(
        min_activities=8,
        max_activities=8,
        max_depth=2,
        choice_prob=0.0,
        parallelism_prob=1.0,
        seed=5,
    )
    for node in _collect_nodes(parallel_model):
        if isinstance(node, PartialOrder):
            assert len(node.get_edges()) == 0

    # parallelism_prob = 0.0 -> all PartialOrders are strict total-order sequences
    seq_model = generate_powl(
        min_activities=8,
        max_activities=8,
        max_depth=2,
        choice_prob=0.0,
        parallelism_prob=0.0,
        seed=5,
    )
    for node in _collect_nodes(seq_model):
        if isinstance(node, PartialOrder):
            assert len(node.get_edges()) == len(node.children) - 1
            assert len(list(nx.dag_longest_path(node.graph))) == len(node.children)


def test_generate_powl_partial_orders_preserve_indirect_precedence():
    model = generate_powl(3, 3, max_depth=1, choice_prob=0, parallelism_prob=0, seed=0)
    a, b, c = model.children
    assert model.get_edges() == {(a, b), (b, c)}
    assert model.get_transitive_closure().has_edge(a, c)

    for seed in range(10):
        model = generate_powl(12, 12, max_depth=1, choice_prob=0, parallelism_prob=0.5, seed=seed)
        _assert_valid_powl(model)
        closure = model.get_transitive_closure()
        positions = {child: i for i, child in enumerate(model.children)}
        assert all(positions[u] < positions[v] for u, v in closure.edges)
        assert set(nx.transitive_reduction(closure).edges) == model.get_edges()


def test_generate_powl_choice_merge_and_cycle_controls():
    # Pure XOR: no internal edges, every child is both start and end
    xor_model = generate_powl(
        min_activities=8,
        max_activities=8,
        max_depth=2,
        choice_prob=1.0,
        choice_merge_prob=0.0,
        choice_cycle_prob=0.0,
        seed=9,
    )
    for node in _collect_nodes(xor_model):
        if isinstance(node, ChoiceGraph):
            assert len(node.get_edges()) == 0
            assert node.start_nodes() == node.get_nodes()
            assert node.end_nodes() == node.get_nodes()

    # Merging choice graphs without cycles: acyclic with internal edges
    merged_edges_total = 0
    for seed in range(10):
        merged_model = generate_powl(
            min_activities=6,
            max_activities=8,
            max_depth=2,
            choice_prob=1.0,
            choice_merge_prob=0.8,
            choice_cycle_prob=0.0,
            seed=seed,
        )
        for node in _collect_nodes(merged_model):
            if isinstance(node, ChoiceGraph):
                _assert_valid_powl(node)
                assert nx.is_directed_acyclic_graph(node.graph)
                merged_edges_total += len(node.get_edges())
    assert merged_edges_total > 0

    # A cycle is guaranteed, including the do-redo fallback without merges.
    for merge_prob in (0.0, 0.5, 1.0):
        cyclic_model = generate_powl(
            min_activities=6,
            max_activities=8,
            max_depth=2,
            choice_prob=1.0,
            choice_merge_prob=merge_prob,
            choice_cycle_prob=1.0,
            seed=0,
        )
        for node in _collect_nodes(cyclic_model):
            if isinstance(node, ChoiceGraph):
                _assert_valid_powl(node)
                assert not nx.is_directed_acyclic_graph(node.graph)


def test_generate_powl_frequency_tags_and_duplicates():
    plain = generate_powl(
        min_activities=8,
        max_activities=8,
        skippable_prob=0.0,
        repeatable_prob=0.0,
        duplicate_prob=0.0,
        seed=1,
    )
    assert all(n.min_freq == 1 and n.max_freq == 1 for n in _collect_nodes(plain))
    labels = [a.label for a in _collect_activities(plain)]
    assert len(labels) == len(set(labels))

    tagged = generate_powl(
        min_activities=8,
        max_activities=8,
        skippable_prob=1.0,
        repeatable_prob=1.0,
        duplicate_prob=1.0,
        seed=1,
    )
    assert all(n.min_freq == 0 and n.max_freq is None for n in _collect_nodes(tagged))
    dup_labels = [a.label for a in _collect_activities(tagged)]
    assert len(dup_labels) == 8
    assert set(dup_labels) == {"A"}


def test_generate_powl_dense_cyclic_choice_converts_to_bpmn():
    size = 13
    model = generate_powl(
        min_activities=size,
        max_activities=size,
        max_depth=1,
        choice_prob=1.0,
        choice_merge_prob=1.0,
        choice_cycle_prob=1.0,
        skippable_prob=0.0,
        repeatable_prob=0.0,
        seed=8,
    )
    # Each child can transition to every other child. The resulting symmetry
    # makes testing graph isomorphism during gateway cleanup very expensive.
    assert len(model.get_edges()) == size * (size - 1)
    bpmn, graph, _ = to_bpmn(model)
    assert {node.name for node in bpmn.get_nodes() if node.name} == {
        child.label for child in model.children
    }
    # One join and one split per activity, plus the start and end events.
    assert len(graph) == 3 * size + 2
    assert len(bpmn.get_flows()) == len(model.get_edges()) + 2 * size + 2


def test_generate_powl_integrates_with_json_petri_net_bpmn_and_visualization():
    for seed in range(15):
        model = generate_powl(
            min_activities=4,
            max_activities=10,
            max_depth=3,
            choice_prob=0.5,
            choice_merge_prob=0.5,
            choice_cycle_prob=0.25,
            parallelism_prob=0.5,
            skippable_prob=0.2,
            repeatable_prob=0.15,
            seed=seed,
        )
        _assert_valid_powl(model)

        # POWL JSON round-trip
        encoded = dumps_powl_json(model)
        decoded = loads_powl_json(encoded)
        assert decoded.same_structure(model)

        # Petri net conversion
        net, im, fm = powl.convert_to_petri_net(model)
        assert len(net.places) > 0
        assert len(im) == 1
        assert len(fm) == 1

        # BPMN conversion
        bpmn = powl.convert_to_bpmn(model)
        assert len(bpmn.get_nodes()) > 0
        assert len(bpmn.get_flows()) > 0

        assert "<svg" in powl_visualizer.apply(model)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_activities": 0},
        {"min_activities": 6, "max_activities": 4},
        {"max_depth": -1},
        {"min_activities": 2, "max_depth": 0},
        {"min_children": 1},
        {"min_children": 4, "max_children": 2},
        {"min_activities": 2, "max_activities": 3, "min_children": 4},
        {"min_activities": 6, "max_activities": 6, "min_children": 3, "max_children": 3},
        {"choice_prob": -0.1},
        {"choice_prob": 1.1},
        {"choice_merge_prob": 1.5},
        {"choice_cycle_prob": -0.2},
        {"parallelism_prob": 2.0},
        {"skippable_prob": -0.01},
        {"repeatable_prob": 1.01},
        {"duplicate_prob": -1.0},
    ],
)
def test_generate_powl_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_powl(**kwargs)


@pytest.mark.parametrize(
    "name", ["min_activities", "max_activities", "max_depth", "min_children", "max_children"]
)
def test_generate_powl_rejects_fractional_counts(name):
    with pytest.raises(TypeError, match=name):
        generate_powl(**{name: 2.5})
