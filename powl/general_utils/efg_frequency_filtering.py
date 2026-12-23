from collections import Counter

from pm4py.algo.discovery.inductive.dtypes.im_ds import IMDataStructureUVCL
from pm4py.objects.dfg import util as dfu

from powl.discovery.total_order_based.inductive.dtypes.partial_order import IMDataStructurePOT


def to_efg(obj: IMDataStructureUVCL):
    """Count all ordered pairs without enumerating repeated positions."""
    counts = Counter()
    for trace, frequency in obj.data_structure.items():
        seen = Counter()
        for activity in trace:
            for earlier, occurrences in seen.items():
                counts[earlier, activity] += occurrences * frequency
            seen[activity] += 1
    return dict(counts)


def filter_efg_based_on_filtered_dfg(obj, alphabet, dfg, filtering_threshold):
    efg = obj.efg if isinstance(obj, IMDataStructurePOT) else to_efg(obj)
    if filtering_threshold is None:
        return efg
    filtered_efg = {}
    transitive_predecessors, transitive_successors = dfu.get_transitive_relations(
        dfg
    )
    for a in alphabet:
        for b in alphabet:
            if (a, b) in efg:
                if b in transitive_successors[a]:
                    filtered_efg[(a, b)] = efg[(a, b)]
    return filtered_efg