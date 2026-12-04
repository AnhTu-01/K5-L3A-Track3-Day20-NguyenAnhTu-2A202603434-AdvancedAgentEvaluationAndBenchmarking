"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

import copy
from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    B_POLICY, B_TOOL, B_STATE, B_SIM, B_INFRA = FAILURE_BUCKETS
    # --- rule 5a: harness / infra error
    if rec["status"] == "error" or rec.get("termination_reason") in ("infra_error", "max_turns"):
        return B_INFRA, f"status={rec['status']}, termination_reason={rec.get('termination_reason')}"
    # --- rule 4: simulator drift or ambiguous instruction
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift:
        return B_SIM, "simulator drift: " + drift
    if audit.has_uncertainty(rec, rules):
        return B_SIM, "user simulator expressed uncertainty (ambiguous instruction)"
    # --- rule 2: a write call errored and the agent never recovered with a later success of the same tool
    for i, (tc, res) in enumerate(calls):
        if tc["name"] in WRITE_TOOLS and str(res).startswith("Error"):
            recovered = any(tc2["name"] == tc["name"] and not str(r2).startswith("Error")
                            for tc2, r2 in calls[i + 1:])
            if not recovered:
                return B_TOOL, f"{tc['name']} failed ({str(res)[:80]}) and was never retried successfully"
    # --- rule 1: replay successful writes, check policy on the DB BEFORE each write
    env = RetailEnv(db=copy.deepcopy(fresh_db))
    violations = []
    for tc in good_writes:
        for rule in check_action(env.db, tc["name"], tc["arguments"]):
            violations.append(f"{tc['name']}({tc['arguments'].get('order_id')}) violates {rule}")
        env.call(tc["name"], tc["arguments"])
    if violations:
        return B_POLICY, "; ".join(violations)
    # --- rule 5b: tool output truncated by the harness and the agent never managed to write
    if not good_writes and any(m["role"] == "tool" and TRUNC in str(m["content"]) for m in rec["messages"]):
        return B_INFRA, "tool output truncated by harness and no successful write call"
    # --- rule 3: lost track of state (too few writes, or wrote to an order the golden answer does not touch)
    golden_orders = {a["arguments"].get("order_id") for a in task["golden_actions"]}
    stray = [tc["arguments"].get("order_id") for tc in good_writes if tc["arguments"].get("order_id") not in golden_orders]
    if len(good_writes) < len(task["golden_actions"]):
        return B_STATE, f"{len(good_writes)} successful writes but golden answer has {len(task['golden_actions'])}"
    if stray:
        return B_STATE, f"wrote to order(s) {stray} that the golden answer does not touch"
    return OTHER_BUCKET, "no rule matched"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    total = len(rows)
    cnt = Counter(r["bucket"] for r in rows)
    out = []
    for b in FAILURE_BUCKETS + [OTHER_BUCKET]:
        share = round(cnt[b] / total, 4) if total else 0.0
        lev = leverage[b]
        out.append({"bucket": b, "count": cnt[b], "share": share, "leverage": lev,
                    "priority_score": round(share * lev, 4)})
    out.sort(key=lambda r: (-r["priority_score"], -r["count"], r["bucket"]))
    for i, r in enumerate(out, start=1):
        r["rank"] = i
    return out
