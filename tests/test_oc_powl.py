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
