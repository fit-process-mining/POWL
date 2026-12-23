import pandas as pd
import pytest
from pm4py.objects.ocel.obj import OCEL

import powl
from powl.discovery.object_centric.algorithm import Variants
from powl.discovery.object_centric.variants.oc_powl.utils.divergence_free_graph import (
    get_divergence_free_graph,
)
from powl.discovery.object_centric.variants.oc_powl.utils.interaction_properties import (
    get_interaction_patterns,
)


def make_log(rows):
    relations = pd.DataFrame(
        rows, columns=["ocel:eid", "ocel:activity", "ocel:oid", "ocel:type"]
    )
    relations["ocel:timestamp"] = pd.Timestamp("2026-01-01", tz="UTC")
    return OCEL(
        events=relations[["ocel:eid", "ocel:activity", "ocel:timestamp"]].drop_duplicates(),
        objects=relations[["ocel:oid", "ocel:type"]].drop_duplicates(),
        relations=relations,
    )


@pytest.mark.parametrize("threshold, variable", [(0.8, False), (1.0, True)])
def test_flattening_counts_participating_events_and_uses_strict_threshold(threshold, variable):
    rows = [(str(i), "pack", str(i), "item") for i in range(5)]
    rows += [("0", "pack", "extra", "item"), ("5", "pack", "box", "package")]
    result = powl.discover_petri_net_from_ocel(
        make_log(rows), variant=Variants.FLATTENING, parameters={"double_arc_threshold": threshold}
    )
    assert result["double_arcs_on_activity"] == {
        "item": {"pack": variable},
        "package": {"pack": False},
    }


def test_ocel_discovery_does_not_open_a_viewer(monkeypatch):
    monkeypatch.setattr(powl, "view", lambda *_: pytest.fail("unexpected viewer"))
    result = powl.discover_petri_net_from_ocel(make_log([("1", "pack", "a", "item")]))
    assert result["activities"] == {"pack"}


def test_public_oc_powl_respects_miner_variant():
    log = make_log([
        (f"{i}-{j}", label, str(i), "order")
        for i, trace in enumerate(["ac", "ad", "bd"])
        for j, label in enumerate(trace)
    ])
    graph = powl.discover_petri_net_from_ocel(log)
    tree = powl.discover_petri_net_from_ocel(
        log, parameters={"powl_miner_variant": powl.POWLDiscoveryVariant.TREE}
    )
    # A choice graph preserves the dependency between the two decisions.
    assert not accepts(graph["petri_nets"]["order"], "bc")
    assert accepts(tree["petri_nets"]["order"], "bc")


@pytest.mark.parametrize("coverage, expected", [(2 / 3, {"a"}), (0.95, {"a", "b"})])
def test_public_oc_powl_coverage_counts_distinct_events(coverage, expected):
    log = make_log([
        ("1", "a", "x", "order"), ("2", "a", "y", "order"),
        ("3", "b", "x", "order"), ("3", "b", "y", "order"),
    ])
    result = powl.discover_petri_net_from_ocel(
        log, parameters={"activity_coverage_threshold": coverage}
    )
    assert result["activities"] == expected


def test_public_oc_powl_rejects_zero_coverage():
    log = make_log([("1", "a", "x", "order")])
    with pytest.raises(ValueError, match="coverage"):
        powl.discover_petri_net_from_ocel(log, parameters={"activity_coverage_threshold": 0})


def test_dfg_breaks_timestamp_ties_by_event_id_and_counts_each_object_once():
    log = make_log([("2", "b", "o", "order"), ("1", "a", "o", "order"),
                    ("1", "a", "o", "order")])
    dfg, _ = get_divergence_free_graph(log.relations, {"a": set(), "b": set()},
                                       {"a": {"order"}, "b": {"order"}})
    assert dfg.graph == {("a", "b"): 1}
    assert dfg.start_activities == {"a": 1}
    assert dfg.end_activities == {"b": 1}


def test_interactions_use_distinct_object_sets_even_for_reserved_column_names():
    log = make_log([
        ("1", "a", "o", "activity"), ("1", "a", "i", "all"),
        ("2", "a", "o", "activity"), ("2", "a", "j", "all"),
        ("2", "a", "k", "all"), ("3", "a", "o", "activity"),
        ("4", "b", "o", "activity"), ("4", "b", "o", "activity"),
    ])
    div, con, rel, deficient = get_interaction_patterns(log.relations)
    assert rel == {"a": {"activity", "all"}, "b": {"activity"}}
    assert div == {"a": {"activity"}, "b": set()}
    assert con == deficient == {"a": {"all"}, "b": set()}


def test_flattening_orders_ties_before_mining(monkeypatch):
    from powl.discovery.object_centric.variants.flattening import miner

    def check_trace(log, variant, time_ordering):
        assert list(log["concept:name"]) == ["a", "b"]
        assert variant == powl.POWLDiscoveryVariant.DECISION_GRAPH_CYCLIC
        assert not time_ordering
        return powl.sequence([powl.Activity("a"), powl.Activity("b")])

    monkeypatch.setattr(miner, "powl_miner", check_trace)
    log = make_log([("2", "b", "o", "order"), ("1", "a", "o", "order")])
    miner.apply(log, parameters={"powl_miner_variant": powl.POWLDiscoveryVariant.DECISION_GRAPH_CYCLIC})


def annotated(model, labels, divergent=(), deficient=()):
    from powl.objects.oc_powl import load_oc_powl

    return load_oc_powl(
        model,
        {a: {"item", "order"} if a in deficient else {"order"} for a in labels},
        {a: {"order"} if a in divergent else set() for a in labels},
        {a: set() for a in labels},
        {a: {"item"} if a in deficient else set() for a in labels},
    )


def test_optional_repetition_survives_projection_and_deficiency():
    from powl.discovery.object_centric.variants.oc_powl.utils.ocpn_conversion import (
        handle_deficiency, project_oc_powl,
    )

    for deficient in [set(), {"a"}]:
        model = annotated(powl.Activity("a", min_freq=0, max_freq=None), ["a"], deficient=deficient)
        expanded, _ = handle_deficiency(model)
        projection = project_oc_powl(expanded, "order", set())
        assert projection.freq_range() == (0, None)


def test_silent_branches_are_local_and_have_no_interaction_annotations():
    model = annotated(powl.xor([powl.Activity("a"), powl.Activity(None)]), ["a"])
    assert model.oc_children[1].get_object_types() == set()


def test_deficient_variants_keep_divergence_neighbors_and_original_labels():
    from powl.discovery.object_centric.variants.oc_powl.utils.ocpn_conversion import (
        convert_ocpowl_to_ocpn,
    )

    # Both variants of a and b must be in a single repeatable region before c.
    a = "allocate<|>priority"
    collision = a + "<|>['order']"
    labels = [a, "b", collision]
    model = annotated(powl.sequence([powl.Activity(x) for x in labels]), labels,
                      divergent={a, "b"}, deficient={a})
    result = convert_ocpowl_to_ocpn(model, {"order": {frozenset((a, "b"))}, "item": set()})
    net, _, _ = result["petri_nets_with_duplicates"]["order"]
    visible = [t.label for t in net.transitions if t.label is not None]
    assert sorted(visible) == sorted([a, a, "b", collision])
    assert len(result["activities"]) == 4
    assert accepts(result["petri_nets_with_duplicates"]["order"], ["b", a, "b", collision])


def accepts(workflow, trace):
    from pm4py.objects.petri_net import semantics

    net, initial, final = workflow
    todo, seen = [(initial, 0)], set()
    while todo:
        marking, i = todo.pop()
        if (marking, i) in seen:
            continue
        seen.add((marking, i))
        if i == len(trace) and marking == final:
            return True
        for t in semantics.enabled_transitions(net, marking):
            if t.label is None or (i < len(trace) and t.label == trace[i]):
                todo.append((semantics.execute(t, net, marking), i + (t.label is not None)))
    return False


def test_flower_contraction_keeps_only_shared_order_constraints():
    from powl.discovery.object_centric.variants.oc_powl.utils.ocpn_conversion import (
        convert_ocpowl_to_ocpn,
    )
    from powl.objects.tagged_powl.partial_order import PartialOrder

    a, b, x, y, z = [powl.Activity(label) for label in "abxyz"]
    # Contracting x and y must not invent a < b from a < x and y < b.
    po = PartialOrder([a, b, x, y, z], [(a, x), (y, b), (x, z), (y, z)])
    model = annotated(po, "abxyz", divergent={"x", "y"})
    result = convert_ocpowl_to_ocpn(model, {"order": {frozenset(("x", "y"))}})
    workflow = result["petri_nets"]["order"]
    assert accepts(workflow, "ybaxz")
    assert not accepts(workflow, "abzxy")
