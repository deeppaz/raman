"""Phase 4 analysis: SPEC section 9 claims plus the pre-registered additions.

    python -m rounds.analyze RUN_DIR/rounds [--boot 10000] [--out analysis.json]

Reads per-task verdicts from each round's eval files. Paired bootstrap over
tasks (the same task resampled for both arms) for every difference.
"""
import argparse
import glob
import json
import os
import random

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARMS = ["A", "A2", "B", "C", "D"]
PRIMARY = {"L2", "L3", "L4"}


def level_of():
    out = {}
    for p in glob.glob(os.path.join(ROOT, "tasks", "frozen", "*", "*.json")):
        t = json.load(open(p))
        out[t["task_id"]] = t["level"]
    return out


def load(rounds_dir, r, arm, split):
    f = os.path.join(rounds_dir, f"round_{r}", arm, f"eval_{split}.json")
    return json.load(open(f))["per_task"] if os.path.exists(f) else None


def paired(a, b, ids, boot, seed=0):
    """Rate difference b - a on ids with a paired bootstrap 95% CI."""
    if not ids:
        return None
    x = [(b[i] == "pass") - (a[i] == "pass") for i in ids]
    rng = random.Random(seed)
    n = len(x)
    reps = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return {"diff": round(sum(x) / n, 4), "ci95": [round(reps[int(0.025 * boot)], 4), round(reps[int(0.975 * boot) - 1], 4)],
            "n": n, "a_rate": round(sum(a[i] == "pass" for i in ids) / n, 4),
            "b_rate": round(sum(b[i] == "pass" for i in ids) / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds_dir")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out")
    a = ap.parse_args()
    lv = level_of()
    sib = json.load(open(os.path.join(ROOT, "tasks", "eval_siblings.json")))
    rounds = sorted(int(os.path.basename(p).split("_")[1]) for p in glob.glob(os.path.join(a.rounds_dir, "round_*"))
                    if os.path.exists(os.path.join(p, "report.json")))
    if not rounds:
        raise SystemExit("no finished rounds")
    last = rounds[-1]
    res = {"rounds": rounds, "last": last}

    # per-round validation curve and stop rule (no validation gain for 3 rounds)
    curve = {arm: [] for arm in ARMS}
    for r in rounds:
        rep = json.load(open(os.path.join(a.rounds_dir, f"round_{r}", "report.json")))
        for arm in ARMS:
            curve[arm].append(rep["eval"].get(arm, {}).get("validation", {}).get("rate"))
    res["validation_curve"] = curve
    b = [x for x in curve["B"] if x is not None]
    best, stall = -1, 0
    for x in b:
        stall = 0 if x > best else stall + 1
        best = max(best, x)
    res["stop_rule_triggered"] = stall >= 3

    # held-out comparisons at the last round
    ev = {arm: load(a.rounds_dir, last, arm, "heldout") for arm in ARMS}
    if all(ev[x] is not None for x in ("A", "B")):
        ids = sorted(ev["A"])
        prim = [i for i in ids if lv[i] in PRIMARY]
        free = [i for i in prim if i not in set(sib["heldout"]["sibling_task_ids"])]
        res["claim2_B_vs_A"] = paired(ev["A"], ev["B"], prim, a.boot, 1)
        c2 = res["claim2_B_vs_A"]
        res["claim2_holds"] = bool(c2 and c2["diff"] >= 0.10 and c2["ci95"][0] > 0)
        if ev.get("A2"):
            res["B_vs_A2"] = paired(ev["A2"], ev["B"], prim, a.boot, 2)
        if ev.get("C"):
            res["referee_B_vs_C"] = paired(ev["C"], ev["B"], prim, a.boot, 3)
            res["referee_matters"] = res["referee_B_vs_C"]["ci95"][0] > 0
        if ev.get("D"):
            res["gap_D_minus_B"] = paired(ev["B"], ev["D"], prim, a.boot, 4)
        res["sibling_free_B_vs_A"] = paired(ev["A"], ev["B"], free, a.boot, 5)
        sf = res["sibling_free_B_vs_A"]
        res["claim2_clean_on_sibling_free"] = bool(sf and sf["diff"] >= 0.10 and sf["ci95"][0] > 0)
        res["per_level_last_round"] = {
            arm: {L: round(sum(ev[arm][i] == "pass" for i in ids if lv[i] == L) /
                           max(1, sum(lv[i] == L for i in ids)), 4) for L in ("L1", "L2", "L3", "L4")}
            for arm in ARMS if ev.get(arm)}
    ops = {arm: load(a.rounds_dir, last, arm, "heldout_ops") for arm in ARMS}
    if ops.get("A") and ops.get("B"):
        res["heldout_ops_B_vs_A"] = paired(ops["A"], ops["B"], sorted(ops["A"]), a.boot, 6)
    out = a.out or os.path.join(a.rounds_dir, "analysis.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("last", "claim2_holds", "claim2_clean_on_sibling_free",
                                              "referee_matters", "stop_rule_triggered")}))


if __name__ == "__main__":
    main()
