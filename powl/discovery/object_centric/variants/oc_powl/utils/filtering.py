# this file was initially copied from https://github.com/Nik314/DF2-Miner


def keep_most_frequent_activities(relations, coverage=1.0):

    if not 0 < coverage <= 1:
        raise ValueError("Activity coverage must be in (0, 1].")
    if coverage == 1 or relations.empty:
        return relations

    counts = relations.groupby("ocel:activity", observed=True)["ocel:eid"].nunique()
    # Keep the existing descending label tie-breaker, including the last
    # activity when no smaller prefix reaches the requested coverage.
    counts = counts.sort_index(ascending=False).sort_values(ascending=False, kind="stable")
    cumulative = counts.cumsum() / counts.sum()
    size = cumulative.searchsorted(coverage) + 1
    return relations[relations["ocel:activity"].isin(counts.index[:size])]
