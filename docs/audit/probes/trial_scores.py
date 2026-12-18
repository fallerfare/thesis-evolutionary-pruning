"""Match the accepted parent to checkpoint stage caches before comparing re-scores."""


def parent_scores(trial, checkpoint):
    from evohybrid.checkpoints import decode

    state = checkpoint["search"]
    key = decode(state["parent"]).key().hex()
    if (state["history"] != trial["history"]
            or state["records"] != trial["stage_records"]
            or state["caches"][state["stage"]].get(key) != trial["best"]["fitness"]):
        raise ValueError("Trial and checkpoint disagree")
    result = {}
    for block, cache in zip(trial["blocks"], state["caches"], strict=True):
        name = block["name"]
        score = cache.get(key)
        replay = trial["finalist_fitness_by_stage"][name]
        result[name] = dict(search=score, verification=replay,
                            absolute_delta=None if score is None else abs(score - replay))
    return result
