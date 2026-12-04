"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_harness_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def verify_pin_local() -> dict:
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    computed = tree_sha256(BENCH_DIR)
    return {"ok": computed == pin["tree_sha256"], "commit_sha": pin["commit_sha"],
            "version": pin.get("version"), "computed_tree_sha256": computed}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(v["full_runs"] for v in sprint_plan["sprints"].values()) + sprint_plan["regression_runs"]
    raw = full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"])
    return math.ceil(round(raw * 100, 6)) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    # --- benchmark pin: refuse to freeze on a modified benchmark
    pin_check = verify_pin_local()
    if not pin_check["ok"]:
        raise ValueError("benchmark tree does not match PIN.json: refusing to build a manifest")
    # --- slice file must match the instructor checksums
    sums_file = SLICES / "SHA256SUMS"
    from .preflight import verify_checksums
    sums = verify_checksums(sums_file)
    if not sums.get("retail_dev_task_ids.json", False):
        raise ValueError("slices/retail_dev_task_ids.json does not match SHA256SUMS")
    task_file = SLICES / "retail_dev_task_ids.json"
    ids = json.loads(task_file.read_text())
    ids = ids["task_ids"] if isinstance(ids, dict) else ids
    clean_file = SLICES / "retail_dev_clean_task_ids.json"
    n_eval = len(ids) - len({e["id"] for e in exclusions})
    # --- environment must match the lockfile
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError("installed packages differ from requirements.lock: " + "; ".join(lock["mismatches"]))
    h_sha = harness_commit_sha()
    h_pin = verify_harness_pin(HARNESS_DIR)
    plan = load_yaml(CONFIG / "sprint_plan.yaml")
    prompt_path = ROOT / registry["harnesses"][harness]["system_prompt"]
    tgt, sim = registry["targets"][model], registry["simulators"][simulator]
    r4 = lambda x: round(float(x), 4)
    r2 = lambda x: round(float(x), 2)
    return {
        "team_name": team_name,
        "frozen_at": frozen_at or datetime.now(ICT).isoformat(timespec="seconds"),
        "benchmark": {
            "name": baseline["metadata"]["domain"],
            "version": pin_check["version"],
            "repo_commit_sha": pin_check["commit_sha"],
            "tree_sha256": pin_check["computed_tree_sha256"],
            "task_ids_file": "slices/retail_dev_task_ids.json",
            "task_ids_sha256": sha256_file(task_file),
            "total_tasks": len(ids),
            "evaluated_tasks": n_eval,
            "audit_exclusions": [{"id": e["id"], "reason": e["reason"]} for e in exclusions],
        },
        "harness": {
            "git_commit_sha": h_sha["sha"],
            "sha_source": h_sha["source"],
            "dirty": h_sha["dirty"],
            "release_sha": h_pin["release_sha"],
            "release_tree_match": h_pin["ok"],
            "variant": harness,
            "system_prompt_file": prompt_path.relative_to(ROOT).as_posix(),
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": tgt["snapshot"],
            "target_params": tgt.get("params", {}),
            "user_simulator": sim["snapshot"],
            "user_simulator_params": sim.get("params", {}),
        },
        "protocol": {
            "k": k,
            "n_trials": n_trials,
            "max_turns": guard["max_turns"],
            "max_retries": guard["max_retries"],
            "request_timeout_sec": guard["request_timeout_sec"],
            "run_budget_cap_usd": guard["max_budget_usd"],
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"], plan),
        },
        "baseline_metrics": {
            "pass_1": r4(rel["pass_1"]),
            "pass_k": r4(rel["pass_k"]),
            "ci_95_pass_k": [r4(x) for x in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": r4(econ["cost_per_solved_task_usd"]),
            "latency_per_solved_task_sec": r2(econ["latency_per_solved_task_sec"]),
            "p50_latency_sec": r2(econ["p50_latency_sec"]),
            "p95_latency_sec": r2(econ["p95_latency_sec"]),
            "eval_overhead_usd": r4(econ["eval_overhead_usd"]),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(ROOT / "requirements.lock"),
            "packages": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []
    hexre = lambda v, rx: isinstance(v, str) and bool(rx.match(v))
    isint = lambda x: isinstance(x, int) and not isinstance(x, bool)
    isnum = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)

    def get(*path):
        d = m
        for p in path:
            if not isinstance(d, dict) or p not in d:
                return None
            d = d[p]
        return d

    name = m.get("team_name")
    if not isinstance(name, str) or not name.strip() or "<" in name or ">" in name:
        problems.append("team_name missing or still a template placeholder")
    fa = m.get("frozen_at")
    try:
        dt = datetime.fromisoformat(str(fa).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            problems.append("frozen_at has no timezone offset")
    except (ValueError, TypeError):
        problems.append(f"frozen_at is not ISO-8601: {fa!r}")
    for path, rx in [(("benchmark", "repo_commit_sha"), SHA1_RE), (("harness", "git_commit_sha"), SHA1_RE),
                     (("benchmark", "task_ids_sha256"), SHA256_RE), (("harness", "system_prompt_sha256"), SHA256_RE)]:
        if not hexre(get(*path), rx):
            problems.append(f"{'.'.join(path)} is not a valid lowercase hex sha")
    for key in ("target_model", "user_simulator"):
        v = get("models", key)
        if not isinstance(v, str) or not v:
            problems.append(f"models.{key} missing")
        elif "latest" in v.lower() or "preview" in v.lower():
            problems.append(f"models.{key} is a moving alias ({v}); pin a dated snapshot")
    k, n, cap = get("protocol", "k"), get("protocol", "n_trials"), get("protocol", "hard_budget_cap_usd_n21_n23")
    if not (isint(k) and isint(n) and 1 <= k <= n):
        problems.append(f"protocol needs integer 1 <= k <= n_trials (got k={k!r}, n_trials={n!r})")
    if not isnum(cap) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be > 0")
    bm = m.get("baseline_metrics")
    if not isinstance(bm, dict):
        problems.append("baseline_metrics missing")
    else:
        for key in ("pass_1", "pass_k"):
            if not isnum(bm.get(key)) or not 0 <= bm[key] <= 1:
                problems.append(f"baseline_metrics.{key} must be in [0, 1]")
        ci = bm.get("ci_95_pass_k")
        if not (isinstance(ci, (list, tuple)) and len(ci) == 2 and all(isnum(x) for x in ci)):
            problems.append("baseline_metrics.ci_95_pass_k must be [lo, hi]")
        elif isnum(bm.get("pass_k")) and not ci[0] <= bm["pass_k"] <= ci[1]:
            problems.append("baseline_metrics.ci_95_pass_k does not contain pass_k")
        for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec",
                    "eval_overhead_usd"):
            if not isnum(bm.get(key)) or bm[key] < 0:
                problems.append(f"baseline_metrics.{key} must be a number >= 0")
    ex = get("benchmark", "audit_exclusions")
    for e in ex or []:
        if not isinstance(e, dict) or not e.get("id") or e.get("reason") not in ("Ambiguous-Instruction", "Checker-Bug"):
            problems.append(f"bad audit_exclusions entry: {e!r}")
    if get("harness", "dirty") is True:
        problems.append("harness.dirty is True: manifest frozen from uncommitted harness changes")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
