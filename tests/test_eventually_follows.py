from collections import Counter
from itertools import product

from pm4py.algo.discovery.inductive.dtypes.im_ds import IMDataStructureUVCL
from pm4py.statistics.eventually_follows.uvcl.get import apply as reference

from powl.general_utils.efg_frequency_filtering import to_efg


def test_eventually_follows_matches_pm4py_for_repeated_and_weighted_traces():
    traces = [t for n in range(6) for t in product("abc", repeat=n)]
    log = IMDataStructureUVCL(Counter({t: i + 1 for i, t in enumerate(traces)}))
    assert to_efg(log) == reference(log)


def test_long_single_activity_object_trace():
    log = IMDataStructureUVCL(Counter({("a",) * 20000: 3}))
    assert to_efg(log) == {("a", "a"): 3 * 20000 * 19999 // 2}
