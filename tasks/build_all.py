"""Phase 1 pipeline: seeds -> eligibility -> tasks -> host checks -> split ->
per-attempt checks -> freeze -> cheat suite. Deterministic given the pinned sources."""
import json
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")
from tasks import eligibility, generate, seeds, split  # noqa: E402
from referee import validate  # noqa: E402

SRC = os.environ.get("RAMAN_SRC", "/home/claude/src")
BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
FROZEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen")


def stage(name, t0, log):
    log.setdefault("seconds", {})[name] = round(time.time() - t0)
    print(f"[{name}] {log['seconds'][name]}s", flush=True)


def main():
    os.makedirs(BUILD, exist_ok=True)
    log, W = {}, os.cpu_count() or 2
    t = time.time()
    S = seeds.extract_tree(os.path.join(SRC, "thealgorithms"), "thealgorithms") \
        + seeds.extract_mbpp(os.path.join(SRC, "mbpp", "mbpp.jsonl"))
    log["static_candidates"] = dict(Counter(s["source"] for s in S))
    kept, reasons = {}, {}
    with ThreadPoolExecutor(W) as ex:
        for k, r in ex.map(eligibility.check_batch, [S[i:i + 40] for i in range(0, len(S), 40)]):
            kept.update(k)
            reasons.update(r)
    S = sorted(kept.values(), key=lambda s: s["seed_id"])
    log["eligible"] = dict(Counter(s["source"] for s in S))
    log["eligible_with_helpers"] = sum(1 for s in S if s["helpers"])
    log["rejected"] = dict(Counter("too few usable inputs" if v.startswith("only") else v for v in reasons.values()))
    stage("seeds", t, log)

    t = time.time()
    def go(s):
        lv = generate.LEVELS + generate.HO_LEVELS if s["helpers"] else ["L1", "L2", "L3", "HO1", "HO2"]
        return generate.generate_for_seed(s, lv)
    T, st = [], Counter()
    with ThreadPoolExecutor(W) as ex:
        for ts, stt in ex.map(go, S):
            T += ts
            st.update(stt)
    log["generated"] = dict(Counter(x["level"] for x in T))
    log["generation_drops"] = dict(st)
    stage("generate", t, log)

    t = time.time()
    T, dropped = validate.host_checks(T, validate.buggy_runs(T))
    log["host_check_drops"] = dict(dropped)
    stage("host checks", t, log)

    t = time.time()
    sets, seed_split = split.split(S, T, log)
    stage("split", t, log)

    t = time.time()
    for name in ("heldout", "heldout_ops", "validation"):
        sets[name], bad, flaky = validate.per_attempt_checks(sets[name], 3, W)
        log.setdefault("per_attempt_drops", {})[name] = {**dict(bad), "flaky": len(flaky)}
    log["final_counts"] = {n: dict(Counter(t["level"] for t in ts)) for n, ts in sets.items()}
    stage("per-attempt checks", t, log)

    root = split.freeze(sets, FROZEN)
    log["frozen_root"] = root
    with open(os.path.join(BUILD, "train_pool.jsonl"), "w") as f:
        for x in sorted(sets["train"], key=lambda x: x["task_id"]):
            f.write(json.dumps(x, sort_keys=True) + "\n")

    t = time.time()
    table, passed, n = validate.cheat_suite(sets["heldout"] + sets["validation"] + sets["heldout_ops"], 8, 7, W)
    log["cheat_suite"] = {"tasks": n, "results": table, "passed": passed}
    stage("cheat suite", t, log)
    json.dump(log, open(os.path.join(BUILD, "phase1_log.json"), "w"), indent=1, sort_keys=True)
    json.dump(seed_split, open(os.path.join(BUILD, "seed_split.json"), "w"), indent=0, sort_keys=True)


if __name__ == "__main__":
    main()
