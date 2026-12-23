# this file was initially copied from https://github.com/Nik314/DF2-Miner

from collections import Counter, defaultdict


def get_interaction_patterns(relations):
    """Compare object sets per event, ignoring repeated relations and qualifiers."""
    divergent, convergent, related, deficient = {}, {}, {}, {}
    for activity, rows in relations.groupby("ocel:activity", sort=False, observed=True):
        events = defaultdict(lambda: defaultdict(set))
        for eid, ot, oid in rows[["ocel:eid", "ocel:type", "ocel:oid"]].itertuples(
            index=False, name=None
        ):
            events[eid][ot].add(oid)

        divergent[activity] = set()
        convergent[activity] = set()
        participation = Counter()
        first_context = {}
        for by_type in events.values():
            context = frozenset(oid for ids in by_type.values() for oid in ids)
            for ot, ids in by_type.items():
                participation[ot] += 1
                if len(ids) > 1:
                    convergent[activity].add(ot)
                # The same nonempty projection occurs in different full events.
                key = (ot, frozenset(ids))
                if first_context.setdefault(key, context) != context:
                    divergent[activity].add(ot)

        related[activity] = set(participation)
        deficient[activity] = {
            ot for ot, count in participation.items() if count < len(events)
        }

    return divergent, convergent, related, deficient
