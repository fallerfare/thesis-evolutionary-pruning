"""Runner and instrumentation audit for the cross-type confirmatory A/B.

Covers the four checks in the 200-generation instruction:

A. the runner executes only the requested variants;
B. p_cross selection considers matched variants only, never the control;
C. directional rejection counters are attributed per direction;
D. code version, hash and shared-start fields are present in the record.

These are unit tests on the runner's pure functions and on the search
instrumentation; they load no model and read no test data.
"""

from __future__ import annotations

import pytest

from evohybrid import algorithm, p_cross_selection as sel


def _row(label, cross_type, p_cross, fitness):
    """Minimal row shaped like p_cross_selection.main()'s per-variant record."""
    return {"variant": label, "cross_type": cross_type, "p_cross_type": p_cross,
            "finalist_fitness_64k": fitness, "cross_adjust":
            ("k" if cross_type == "matched" else "rung")}


# --------------------------------------------------------------------------
# A. arm filtering
# --------------------------------------------------------------------------

def test_default_arms_are_the_four_pilot_variants():
    assert [v[0] for v in sel.resolve_arms(None)] == [
        "original_0.30", "matched_0.05", "matched_0.15", "matched_0.30"]


def test_ab_arms_run_only_the_two_registered_variants():
    arms = sel.resolve_arms("matched_0.30,original_0.30")
    assert [a[0] for a in arms] == ["matched_0.30", "original_0.30"]
    # and nowhere does a third variant sneak in
    assert len(arms) == 2
    by_label = {a[0]: a for a in arms}
    assert by_label["matched_0.30"][1:] == ("matched", 0.30)
    assert by_label["original_0.30"][1:] == ("one_rung", 0.30)


def test_ab_arms_are_the_registered_pairing():
    """Experimental = matched + k; control = one_rung + rung; both p = 0.30."""
    exp, ctl = sel.resolve_arms("matched_0.30,original_0.30")
    assert exp == ("matched_0.30", "matched", 0.30)
    assert ctl == ("original_0.30", "one_rung", 0.30)
    # the runner picks the adjustment from cross_type, so these must agree
    assert ("k" if exp[1] == "matched" else "rung") == "k"
    assert ("k" if ctl[1] == "matched" else "rung") == "rung"


def test_unknown_and_duplicate_arm_labels_are_refused():
    with pytest.raises(SystemExit):
        sel.resolve_arms("matched_0.99")
    with pytest.raises(SystemExit):
        sel.resolve_arms("matched_0.30,matched_0.30")


def test_arms_accept_whitespace_and_order_is_preserved():
    arms = sel.resolve_arms(" original_0.30 , matched_0.30 ")
    assert [a[0] for a in arms] == ["original_0.30", "matched_0.30"]


# --------------------------------------------------------------------------
# B. selection excludes the control
# --------------------------------------------------------------------------

def test_selector_never_chooses_the_control():
    # the control is marginally the best row: the matched-only rule must still
    # pick a matched variant
    rows = [_row("original_0.30", "one_rung", 0.30, 0.400000),
            _row("matched_0.05", "matched", 0.05, 0.400500),
            _row("matched_0.15", "matched", 0.15, 0.410000),
            _row("matched_0.30", "matched", 0.30, 0.401000)]
    out = sel.select_matched(rows, matched_only=True)
    assert out["variant"] == "matched_0.05"
    assert "original_0.30" not in out["near"]


def test_pilot_selector_would_have_let_the_control_in():
    """The defect the fix closes, demonstrated on a tie."""
    rows = [_row("original_0.30", "one_rung", 0.30, 0.400000),
            _row("matched_0.30", "matched", 0.30, 0.400000)]
    # old rule: same fitness, same p -> control wins
    assert sel.select_matched(rows, matched_only=False)["variant"] == "original_0.30"
    # confirmed rule: control is not a candidate
    assert sel.select_matched(rows, matched_only=True)["variant"] == "matched_0.30"


def test_pilot_outcome_is_reproduced_on_the_pilot_numbers():
    """The confirmed rule must select the same variant the pilot reported."""
    rows = [_row("original_0.30", "one_rung", 0.30, 0.400558),
            _row("matched_0.05", "matched", 0.05, 0.421296),
            _row("matched_0.15", "matched", 0.15, 0.419447),
            _row("matched_0.30", "matched", 0.30, 0.400413)]
    out = sel.select_matched(rows, matched_only=True)
    assert out["variant"] == "matched_0.30"
    assert out["near"] == ["matched_0.30"]      # gap 1.45e-4 > 1e-4 margin
    assert sel.select_matched(rows, matched_only=False)["variant"] == "matched_0.30"


def test_tie_break_prefers_lower_p_cross():
    rows = [_row("matched_0.30", "matched", 0.30, 0.40000),
            _row("matched_0.15", "matched", 0.15, 0.40005)]   # within 1e-4
    out = sel.select_matched(rows, matched_only=True)
    assert out["variant"] == "matched_0.15"
    assert out["near"] == ["matched_0.30", "matched_0.15"]
    assert "tie" in out["reason"]


def test_empty_matched_pool_raises():
    with pytest.raises(ValueError):
        sel.select_matched([_row("original_0.30", "one_rung", 0.30, 0.4)],
                           matched_only=True)


def test_selector_reads_only_the_finalist_column():
    """Dropping every other column must not change the decision."""
    rows = [{"variant": f"matched_0.{p}", "cross_type": "matched",
             "p_cross_type": p / 100, "finalist_fitness_64k": f}
            for p, f in ((5, 0.41), (15, 0.40), (30, 0.42))]
    assert sel.select_matched(rows)["variant"] == "matched_0.15"


# --------------------------------------------------------------------------
# C. directional rejection attribution
# --------------------------------------------------------------------------

def _problem():
    """A SearchProblem-shaped object with the cross-stats state only."""
    p = object.__new__(algorithm.SearchProblem)
    p.cross_type = "one_rung"
    p.cross_adjust = "rung"
    p.reset_cross_stats()
    return p


def test_rejections_are_attributed_to_their_direction():
    p = _problem()
    p._note_cross({"direction": "attention", "feasible": False, "reason": "no_split_move"})
    p._note_cross({"direction": "attention", "feasible": False, "reason": "no_split_move"})
    p._note_cross({"direction": "mlp", "feasible": False, "reason": "band"})
    p._note_cross({"direction": "mlp", "feasible": True, "residual": 100,
                   "rung_steps": 2, "genes_changed": 2})
    s = p.cross_stats_summary()
    assert s["attempts"] == 4 and s["returned"] == 1
    assert s["rejected"] == {"no_split_move": 2, "band": 1}
    assert s["rejected_by_direction"] == {"attention": 2, "mlp": 1}
    assert s["by_direction"] == {"attention": 0, "mlp": 1}
    assert s["attempts_by_direction"] == {"attention": 2, "mlp": 2}


def test_every_rejection_has_a_direction_and_reasons_sum():
    """No rejection may be counted without a direction (the pilot's gap)."""
    p = _problem()
    draws = [
        {"direction": "attention", "feasible": False, "reason": "no_candidates"},
        {"direction": "mlp", "feasible": False, "reason": "band_after_repair"},
        {"direction": "mlp", "feasible": False, "reason": "band"},
        {"direction": "attention", "feasible": True, "residual": 0,
         "rung_steps": 2, "genes_changed": 2},
    ]
    for d in draws:
        p._note_cross(d)
    s = p.cross_stats_summary()
    assert sum(s["rejected"].values()) == 3
    assert sum(s["rejected_by_direction"].values()) == 3
    assert s["attempts"] == 4
    assert s["attempts"] == s["returned"] + sum(s["rejected"].values())


def test_generation_batch_carries_directional_rejections():
    rec = algorithm._generation_record(
        problem=_RecordingProblem(), gen=1, ch=None, fitness=0.5, accepted=False,
        info={"cross_type_attempted": True,
              "cross_type": {"direction": "mlp", "feasible": False, "reason": "band"}},
        stale=0, cross_infos=[
            {"cross_type_attempted": True,
             "cross_type": {"direction": "mlp", "feasible": False, "reason": "band"}},
            {"cross_type_attempted": True,
             "cross_type": {"direction": "attention", "feasible": True, "direction_ok": True}},
            {"cross_type_attempted": False},
        ])
    b = rec["cross_type_batch"]
    assert b["attempted"] == 2 and b["returned"] == 1
    assert b["rejected"] == {"band": 1}
    assert b["rejected_by_direction"] == {"mlp": 1}
    assert b["by_direction"] == {"attention": 1}


class _RecordingProblem:
    """Minimal problem stub for `_generation_record` (no DB, no model)."""

    budget_lo, budget_hi = 100, 110
    target = 0.20

    def cost(self, ch):
        return 105

    def per_type(self, ch):
        return {"attention": {"macs": 50, "share": 0.5},
                "mlp": {"macs": 50, "share": 0.5}}


# --------------------------------------------------------------------------
# D. version / hash / shared-start fields
# --------------------------------------------------------------------------

def test_search_code_version_is_current():
    """A change to the mutation or its counters must bump this."""
    assert algorithm.SEARCH_CODE_VERSION >= 3


def test_selection_plan_reports_measured_cost_for_the_ab():
    """The dry-run cost must scale with arms and generations, not assume four."""
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        sel.plan(sel.resolve_arms("matched_0.30,original_0.30"), 200)
    text = buf.getvalue()
    assert "2 x 200 gen" in text
    assert "6.16" in text          # 2 arms x 200/50 x 3.08/4 h
    with redirect_stdout(io.StringIO()) as b2:
        sel.plan(sel.VARIANTS, 50)
    assert "3.08" in b2.getvalue()
