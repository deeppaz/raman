"""Phase 4 analysis: SPEC section 9 claims plus the pre-registered additions.

    python -m rounds.analyze RUN_DIR/rounds [--boot 10000] [--out analysis.json]

Reads per-task verdicts from each round's eval files. Paired bootstrap over
tasks (the same task resampled for both arms) for every difference.
"""
import argparse
import glob
import gzip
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


def paired_cluster(a, b, ids, cluster, boot, seed=0):
    """Like paired(), but resamples whole clusters (DebugBench: one problem carries several
    bugs), so tasks from the same problem are not counted as independent."""
    if not ids:
        return None
    groups = {}
    for i in ids:
        groups.setdefault(cluster[i], []).append((b[i] == "pass") - (a[i] == "pass"))
    g = list(groups.values())
    rng = random.Random(seed)
    reps = []
    for _ in range(boot):
        pick = [g[rng.randrange(len(g))] for _ in range(len(g))]
        reps.append(sum(map(sum, pick)) / sum(map(len, pick)))
    reps.sort()
    n = len(ids)
    return {"diff": round(sum(map(sum, g)) / n, 4), "ci95": [round(reps[int(0.025 * boot)], 4),
            round(reps[int(0.975 * boot) - 1], 4)], "n": n, "clusters": len(g),
            "a_rate": round(sum(a[i] == "pass" for i in ids) / n, 4),
            "b_rate": round(sum(b[i] == "pass" for i in ids) / n, 4)}


def hard_tier(rounds_dir, last, boot, reference_dirs):
    """Exam 2 (Phase 5): B vs A per set and per kind, every arm's rate, and references."""
    out = {}
    for split in ("hard_debugbench", "hard_humanevalfix"):
        f = os.path.join(ROOT, "tasks", "frozen_hard", split[5:] + ".jsonl.gz")
        if not os.path.exists(f):
            continue
        tasks = {t["task_id"]: t for t in (json.loads(l) for l in gzip.open(f, "rt"))}
        kind = {i: f"{t['level']}/{'syntax' if t['error'].startswith('loading') else 'logic'}" for i, t in tasks.items()}
        cluster = {i: t["slug"] for i, t in tasks.items()}
        ev = {arm: load(rounds_dir, last, arm, split) for arm in ARMS}
        if not (ev["A"] and ev["B"]):
            continue
        ids = sorted(ev["A"])
        res = {"rates": {arm: round(sum(v[i] == "pass" for i in ids) / len(ids), 4) for arm, v in ev.items() if v}}
        res["B_vs_A"] = paired_cluster(ev["A"], ev["B"], ids, cluster, boot, 11)
        res["D_vs_A"] = paired_cluster(ev["A"], ev["D"], ids, cluster, boot, 12) if ev.get("D") else None
        res["B_vs_A_by_kind"] = {k: paired_cluster(ev["A"], ev["B"], [i for i in ids if kind[i] == k], cluster, boot, 13)
                                 for k in sorted(set(kind[i] for i in ids))}
        for name, d in reference_dirs.items():
            fr = os.path.join(d, f"eval_{split}.json")
            if os.path.exists(fr):
                pt = json.load(open(fr))["per_task"]
                common = [i for i in ids if i in pt]
                res.setdefault("reference", {})[name] = {
                    "n": len(common), "rate": round(sum(pt[i] == "pass" for i in common) / max(1, len(common)), 4),
                    "B_minus_ref": paired_cluster(pt, ev["B"], common, cluster, boot, 14)}
        if split == "hard_debugbench" and "ref-7b" in reference_dirs:  # pre-registration P5 section 3.4
            fr = os.path.join(reference_dirs["ref-7b"], f"eval_{split}.json")
            if os.path.exists(fr):
                pt = json.load(open(fr))["per_task"]
                logic = [i for i in ids if i in pt and kind[i].endswith("/logic")]
                c = paired_cluster(pt, ev["B"], logic, cluster, boot, 16)
                res["specialist_claim"] = {"B_minus_7b_logic": c, "margin": -0.05,
                                           "holds": bool(c and c["ci95"][0] > -0.05)}
        out[split] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds_dir")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out")
    ap.add_argument("--reference", action="append", default=[], help="NAME=DIR of a rounds.p5 eval (Phase 5)")
    ap.add_argument("--phase6", action="store_true", help="classify the pre-registered Phase 6 outcome")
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
    refs = dict(x.split("=", 1) for x in a.reference)
    hard = hard_tier(a.rounds_dir, last, a.boot, refs)
    if hard:
        res["exam2"] = hard
    for name, d in refs.items():  # Exam 1 held-out L2-L4 for references, same ids as claim 2
        fr = os.path.join(d, "eval_heldout.json")
        if os.path.exists(fr) and ev.get("B"):
            pt = json.load(open(fr))["per_task"]
            prim = [i for i in sorted(ev["B"]) if lv[i] in PRIMARY and i in pt]
            res.setdefault("reference_exam1", {})[name] = paired(pt, ev["B"], prim, a.boot, 15)
    if a.phase6:  # docs/preregistration-phase6.md: the outcome is computed here, not chosen afterwards
        gain = res.get("claim2_holds", False)
        keep = {}
        for sp in ("hard_debugbench", "hard_humanevalfix"):
            c = (((res.get("exam2") or {}).get(sp) or {}).get("reference") or {}).get("base-1.5b", {}).get("B_minus_ref")
            keep[sp] = bool(c and c["ci95"][0] > -0.05)
        no_loss = all(keep.values()) and len(keep) == 2
        res["phase6"] = {"gain_holds": gain, "no_loss_vs_untaught_base": keep,
                         "outcome": 1 if gain and no_loss else (3 if no_loss else 2)}
    out = a.out or os.path.join(a.rounds_dir, "analysis.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("last", "claim2_holds", "claim2_clean_on_sibling_free",
                                              "referee_matters", "stop_rule_triggered")}))


if __name__ == "__main__":
    main()
