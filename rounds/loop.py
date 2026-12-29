"""Phase 3 self-training loop (SPEC section 7), arms A, A2, B, C, D.

    python -m rounds.loop --run RUN_DIR --raman0 raman0_l1.pt --tokens-dir TOK [--rounds 5]

Arms (same tasks, same fine-tune steps per round):
  A   Raman-0, never trained further.
  A2  Raman-0 fine-tuned on L1 pairs only (controls for extra gradient steps;
      referee-design section 11.1, added with owner approval 2026-12-27).
  B   verified loop: L1 pairs + cumulative referee-verified own attempts.
  C   unverified loop: L1 pairs + cumulative own attempts, no referee filter,
      matched to B's count per level (not per task, section 11.4).
  D   taught ceiling: L1 pairs + canonical fixes for the same sampled tasks.

Every fine-tune restarts from Raman-0. Each step of a round writes a marker,
so a restart resumes at the first unfinished step; a partial attempt set is
discarded and regenerated, never reused.
"""
import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import time

import subprocess
import sys
import tempfile

import torch

from base import hf
from base import tokenizer
from base.finetune import finetune
from base.gate import wilson
from base.generate import generate
from base.model import GPT
from base.pretrain import Stream
from base.teach import build_pairs, load_pool, pair
from referee.verdict import judge_many
from tasks import split as frozen_split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AUDIT_STOP = 0.02  # referee-design: stop if more than 2% of verified attempts fail the audit inputs
# settings that may change on a resume without changing results
RESUME_FREE = {"judge_workers", "gen_bsz", "rounds", "gate_waiver"}
LEVELS = ["L1", "L2", "L3", "L4"]
HARD_SPLITS = ["hard_debugbench", "hard_humanevalfix"]


def load_split(split):
    """Frozen evaluation tasks: Exam 1 sets (tasks/frozen/<split>/) or Exam 2 (tasks/frozen_hard/)."""
    if split.startswith("hard_"):
        f = os.path.join(ROOT, "tasks", "frozen_hard", split[len("hard_"):] + ".jsonl.gz")
        return [json.loads(l) for l in gzip.open(f, "rt")]
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "tasks", "frozen", split, "*.json")))]
TRAINED_ARMS = ["A2", "B", "C", "D"]


class Run:
    def __init__(self, a):
        self.a = a
        self.dir = a.run
        os.makedirs(self.dir, exist_ok=True)
        self.hf = a.backend == "hf"  # Phase 5: a pretrained Hugging Face model (base/hf.py)
        self.model_file = "model" if self.hf else "model.pt"
        # M4: rounds draw only from half R; Raman-0 was taught L1 pairs from half T only
        self.pool = {t["task_id"]: t for t in load_pool(set(LEVELS), "R")}
        if self.hf:
            self.l1_rows = [{"task": t, "code": t["canonical"], "weight": 1.0} for t in load_pool({"L1"}, "T")]
            self.l1_pairs = self.l1_rows  # only its length is used outside train()
        else:
            self.tok = tokenizer.load(os.path.join(a.tokens_dir, "tokenizer.json"))
            self.sp = tokenizer.ids(self.tok)
            self.corpus = Stream(os.path.join(a.tokens_dir, "train.bin"), a.seed + 7)
            self.l1_pairs, _ = build_pairs(self.tok, load_pool({"L1"}, "T"))
        self.siblings = {k: set(v["sibling_task_ids"]) for k, v in
                         json.load(open(os.path.join(ROOT, "tasks", "eval_siblings.json"))).items() if k != "sha256"}
        self.run_id = os.path.basename(os.path.dirname(os.path.abspath(self.dir)))
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models = {}
        self._prefetch = {}  # (round, arm, split) -> greedy outputs sampled in one hf call

    def prefetch(self, r, arm, splits):
        """hf backend: one sampling process for all of an arm's pending evaluations (loading
        the model once instead of once per split). Held-out looks are logged before it."""
        if not self.hf or (arm == "A" and r > 1):
            return
        todo = [sp for sp in splits if not self.done(f"round_{r}", arm, f"eval_{sp}")]
        if not todo:
            return
        ck = self.path(f"round_{r}", arm, self.model_file) if arm != "A" else self.a.raman0
        sets = {sp: (load_split(sp)[:self.a.eval_limit] if self.a.eval_limit else load_split(sp)) for sp in todo}
        sha = self.ckpt_sha(ck)
        for sp in todo:
            if sp != "validation":
                self.ledger({"run_id": self.run_id, "reason": f"loop round {r} arm {arm}", "split": sp,
                             "ckpt_sha256": sha, "n": len(sets[sp]), "event": "start"})
        allt = [t for sp in todo for t in sets[sp]]
        att = self.sample(ck, allt, 1, 0.0, 0)
        i = 0
        for sp in todo:
            self._prefetch[(r, arm, sp)] = att[i:i + len(sets[sp])]
            i += len(sets[sp])

    # ------------------------------------------------------------ helpers
    def path(self, *p):
        q = os.path.join(self.dir, *p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        return q

    def done(self, *p):
        return os.path.exists(self.path(*p) + ".done")

    def mark(self, *p):
        open(self.path(*p) + ".done", "w").write(time.strftime("%FT%TZ", time.gmtime()))

    def log(self, **kw):
        kw["time"] = time.strftime("%FT%TZ", time.gmtime())
        with open(self.path("loop_log.jsonl"), "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    def model(self, ckpt):
        if ckpt not in self._models:
            self._models.clear()
            ck = torch.load(ckpt, map_location=self.dev)
            m = GPT(**ck["config"]).to(self.dev).eval()
            m.load_state_dict(ck["model"])
            if self.dev.type == "cuda":
                m = m.to(torch.bfloat16)
            self._models[ckpt] = m
        return self._models[ckpt]

    def ckpt(self, arm, r):
        """Checkpoint an arm uses at the start of round r (its round r-1 model)."""
        if arm == "A" or r == 1:
            return self.a.raman0
        return self.path(f"round_{r - 1}", arm, self.model_file)

    @staticmethod
    def ckpt_sha(ck):
        """sha256 of a checkpoint file, or of a Hugging Face model directory's weights."""
        h = hashlib.sha256()
        files = [ck] if os.path.isfile(ck) else sorted(glob.glob(os.path.join(ck, "*.safetensors")))
        for p in files:
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
        return h.hexdigest()

    def hf_run(self, *args):
        """One base.hf step in its own process (the GPU is free again when it exits)."""
        cmd = [sys.executable, "-m", "base.hf", *map(str, args)]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"base.hf {args[0]} failed:\n{p.stderr[-3000:]}")
        return p.stdout

    def sample(self, ckpt, tasks, k, temperature, seed):
        """k attempts per task. Returns list of (task, text)."""
        if self.hf:
            with tempfile.TemporaryDirectory(dir=self.dir) as d:
                with open(os.path.join(d, "tasks.jsonl"), "w") as f:
                    for t in tasks:
                        f.write(json.dumps(t) + "\n")
                self.hf_run("sample", "--model", ckpt, "--tasks", os.path.join(d, "tasks.jsonl"),
                            "--out", os.path.join(d, "out.jsonl"), "--k", k, "--temperature", temperature,
                            "--seed", seed, "--max-new", self.a.max_new)
                res = [json.loads(l) for l in open(os.path.join(d, "out.jsonl"))]
            return [(t, hf.extract_code(x)) for t, xs in zip(tasks, res) for x in xs]
        m = self.model(ckpt)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        prompts = [(t, tokenizer.encode_prompt(self.tok, t)) for t in tasks for _ in range(k)]
        prompts.sort(key=lambda x: len(x[1]))
        out = []
        for i in range(0, len(prompts), self.a.gen_bsz):
            chunk = prompts[i:i + self.a.gen_bsz]
            room = min(self.a.max_new, m.max_len - max(len(p) for _, p in chunk))
            gen = generate(m, [p for _, p in chunk], max(1, room), self.sp["<|end|>"], self.sp["<|pad|>"],
                           temperature=temperature, generator=g if temperature else None)
            out += [(t, self.tok.decode(x)) for (t, _), x in zip(chunk, gen)]
        return out

    def judge(self, pairs):
        return judge_many(pairs, workers=self.a.judge_workers)

    # ------------------------------------------------------------ steps
    def probe(self, r):
        """Sampled success per level with B's current model (section 11.5)."""
        f = self.path(f"round_{r}", "probe.json")
        if self.done(f"round_{r}", "probe"):
            return json.load(open(f))
        rng = random.Random(self.a.seed * 101 + r)
        res = {}
        for lv in LEVELS:
            ids = sorted(i for i, t in self.pool.items() if t["level"] == lv)
            ts = [self.pool[i] for i in rng.sample(ids, min(self.a.probe_tasks, len(ids)))]
            att = self.sample(self.ckpt("B", r), ts, self.a.probe_k, self.a.temperature, self.a.seed * 7 + r)
            v = self.judge(att)
            res[lv] = sum(x["verdict"] == "pass" for x in v) / max(1, len(v))
        json.dump(res, open(f, "w"), indent=1)
        self.mark(f"round_{r}", "probe")
        return res

    def pick_tasks(self, r, probe):
        """N tasks: a fixed exploration share per level, the rest by sampled success in [5%, 80%]."""
        f = self.path(f"round_{r}", "tasks.json")
        if self.done(f"round_{r}", "tasks"):
            return [self.pool[i] for i in json.load(open(f))]
        rng = random.Random(self.a.seed * 997 + r)
        n = self.a.tasks
        live = [lv for lv in LEVELS if 0.05 <= probe[lv] <= 0.80] or LEVELS
        alloc = {lv: int(n * self.a.explore) for lv in LEVELS}
        rest = n - sum(alloc.values())
        for j, lv in enumerate(live):
            alloc[lv] += rest // len(live) + (1 if j < rest % len(live) else 0)
        chosen = []
        for lv in LEVELS:
            ids = sorted(i for i, t in self.pool.items() if t["level"] == lv)
            chosen += rng.sample(ids, min(alloc[lv], len(ids)))
        json.dump(chosen, open(f, "w"))
        self.mark(f"round_{r}", "tasks")
        self.log(round=r, step="tasks", probe=probe, alloc=alloc)
        return [self.pool[i] for i in chosen]

    def attempts(self, r, arm, tasks):
        """k sampled attempts per task with the arm's current model, judged."""
        f = self.path(f"round_{r}", arm, "attempts.jsonl.gz")
        if self.done(f"round_{r}", arm, "attempts"):
            return [json.loads(l) for l in gzip.open(f, "rt")]
        t0 = time.time()
        att = self.sample(self.ckpt(arm, r), tasks, self.a.k, self.a.temperature, self.a.seed * 31 + r)
        gen_s = time.time() - t0
        v = self.judge(att) if arm == "B" else [{"verdict": None}] * len(att)
        rows = [{"task_id": t["task_id"], "level": t["level"], "output": o, "verdict": x["verdict"]}
                for (t, o), x in zip(att, v)]
        audit = None
        if arm == "B":  # M1: every verified attempt is re-run on the task's audit inputs
            idx = [i for i, x in enumerate(rows) if x["verdict"] == "pass"]
            va = judge_many([(self.pool[rows[i]["task_id"]], rows[i]["output"]) for i in idx],
                            workers=self.a.judge_workers, which="audit") if idx else []
            for i, x in zip(idx, va):
                rows[i]["audit"] = x["verdict"]
            fp = sum(x["verdict"] != "pass" for x in va)
            audit = {"verified": len(idx), "audit_fail": fp, "rate": round(fp / max(1, len(idx)), 4)}
            json.dump(audit, open(self.path(f"round_{r}", "B", "audit.json"), "w"))
        tmp = f + ".tmp"
        with gzip.open(tmp, "wt") as fh:  # written whole, then marked: a partial set is never reused
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        os.replace(tmp, f)
        self.mark(f"round_{r}", arm, "attempts")
        self.log(round=r, arm=arm, step="attempts", n=len(rows), gen_sec=round(gen_s),
                 judge_sec=round(time.time() - t0 - gen_s),
                 passed=sum(x["verdict"] == "pass" for x in rows), audit=audit)
        if audit and audit["rate"] > AUDIT_STOP:
            raise SystemExit(f"audit false-positive rate {audit['rate']} > {AUDIT_STOP} in round {r}: "
                             "the referee's hidden tests are too weak for these attempts; stop and diagnose")
        return rows

    def greedy_fail(self, r, tasks):
        """Task ids B's current model fails with greedy decoding (to weight B's data)."""
        f = self.path(f"round_{r}", "B", "greedy.json")
        if self.done(f"round_{r}", "B", "greedy"):
            return set(json.load(open(f)))
        att = self.sample(self.ckpt("B", r), tasks, 1, 0.0, 0)
        v = self.judge(att)
        fail = sorted(t["task_id"] for (t, _), x in zip(att, v) if x["verdict"] != "pass")
        json.dump(fail, open(f, "w"))
        self.mark(f"round_{r}", "B", "greedy")
        return set(fail)

    @staticmethod
    def norm(code):
        return re.sub(r"\s+", " ", re.sub(r"#.*", "", code.split("<|end|>")[0])).strip()

    def new_data(self, r, arm, tasks, att, greedy_fail, b_counts=None):
        """This round's new (task_id, output, weight) rows for an arm."""
        f = self.path(f"round_{r}", arm, "data.jsonl")
        if self.done(f"round_{r}", arm, "data"):
            return [json.loads(l) for l in open(f)]
        rows = []
        if arm == "B":
            seen = {}
            for x in att:
                if x["verdict"] != "pass" or x.get("audit", "pass") != "pass":
                    continue
                key = (x["task_id"], hashlib.sha1(self.norm(x["output"]).encode()).hexdigest())
                if key in seen or sum(1 for k in seen if k[0] == x["task_id"]) >= self.a.cap:
                    continue
                seen[key] = 1
                w = self.a.fail_weight if x["task_id"] in greedy_fail else 1.0
                rows.append({"task_id": x["task_id"], "level": x["level"], "output": x["output"], "weight": w})
        elif arm == "C":
            rng = random.Random(self.a.seed * 13 + r)
            for lv in LEVELS:
                cand = [x for x in att if x["level"] == lv and self.norm(x["output"])]
                uniq = list({(x["task_id"], self.norm(x["output"])): x for x in cand}.values())
                for x in rng.sample(uniq, min(b_counts.get(lv, 0), len(uniq))):
                    rows.append({"task_id": x["task_id"], "level": lv, "output": x["output"], "weight": 1.0})
        elif arm == "D":
            rows = [{"task_id": t["task_id"], "level": t["level"], "output": t["canonical"], "weight": 1.0}
                    for t in tasks]
        with open(f, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        self.mark(f"round_{r}", arm, "data")
        return rows

    def cumulative(self, r, arm):
        rows = []
        for q in range(1, r + 1):
            f = self.path(f"round_{q}", arm, "data.jsonl")
            if self.done(f"round_{q}", arm, "data"):  # M6: never a half-written file
                rows += [json.loads(l) for l in open(f)]
        return rows

    def to_pairs(self, rows):
        pairs, weights = [], []
        for row in rows:
            t = self.pool[row["task_id"]]
            p = tokenizer.encode_prompt(self.tok, t)
            y = self.tok.encode(row["output"].split("<|end|>")[0].rstrip() + "\n").ids + [self.sp["<|end|>"]]
            if len(p) + len(y) <= 1025:
                pairs.append((p, y))
                weights.append(row["weight"])
        return pairs, weights

    def train(self, r, arm, rows, steps):
        out = self.path(f"round_{r}", arm, self.model_file)
        if self.done(f"round_{r}", arm, "train"):
            return out
        if self.hf:
            t0 = time.time()
            data = self.path(f"round_{r}", arm, "train_data.jsonl")
            with open(data, "w") as f:
                for row in self.l1_rows + [{"task": self.pool[x["task_id"]], "code": x["output"], "weight": x["weight"]}
                                           for x in rows]:
                    f.write(json.dumps(row) + "\n")
            self.hf_run("train", "--init", self.a.raman0, "--data", data, "--steps", steps, "--out", out,
                        "--bsz", self.a.bsz, "--lr", self.a.lr, "--seed", self.a.seed * 1009 + r, "--lora", self.a.lora,
                        "--log", self.path(f"round_{r}", arm, "train_log.jsonl"))
            os.remove(data)  # rebuilt from data.jsonl files if ever needed
            self.mark(f"round_{r}", arm, "train")
            self.log(round=r, arm=arm, step="train", pairs=len(self.l1_rows) + len(rows), steps=steps,
                     sec=round(time.time() - t0))
            return out
        self._models.clear()  # free the generation model before training
        pairs, weights = self.to_pairs(rows)
        pairs = self.l1_pairs + pairs
        weights = [1.0] * len(self.l1_pairs) + weights
        t0 = time.time()
        logf = open(self.path(f"round_{r}", arm, "train_log.jsonl"), "w")
        finetune(self.a.raman0, pairs, weights, steps, self.corpus, self.sp["<|pad|>"], out,
                 bsz=self.a.bsz, seed=self.a.seed * 1009 + r,
                 log=lambda d: (logf.write(json.dumps(d) + "\n"), logf.flush()))
        self.mark(f"round_{r}", arm, "train")
        self.log(round=r, arm=arm, step="train", pairs=len(pairs), steps=steps, sec=round(time.time() - t0))
        return out

    def evaluate(self, r, arm, split):
        f = self.path(f"round_{r}", arm, f"eval_{split}.json")
        if self.done(f"round_{r}", arm, f"eval_{split}"):
            return json.load(open(f))
        if arm == "A" and r > 1 and os.path.exists(self.path("round_1", "A", f"eval_{split}.json")):
            res = json.load(open(self.path("round_1", "A", f"eval_{split}.json")))  # Raman-0 never changes
        else:
            tasks = load_split(split)
            tasks = tasks[:self.a.eval_limit] if self.a.eval_limit else tasks
            ck = self.path(f"round_{r}", arm, self.model_file) if arm != "A" else self.a.raman0
            entry = {"run_id": self.run_id, "reason": f"loop round {r} arm {arm}", "split": split,
                     "ckpt_sha256": self.ckpt_sha(ck), "n": len(tasks)}
            pre = self._prefetch.pop((r, arm, split), None)
            if split != "validation" and pre is None:  # m3: the look is recorded before it happens
                self.ledger({**entry, "event": "start"})
            att = pre if pre is not None else self.sample(ck, tasks, 1, 0.0, 0)
            v = self.judge(att)
            with gzip.open(self.path(f"round_{r}", arm, f"eval_{split}_outputs.jsonl.gz"), "wt") as fh:  # M2
                for t, (_, o), x in zip(tasks, att, v):
                    fh.write(json.dumps({"task_id": t["task_id"], "output": o, **x}) + "\n")
            by = {}
            for t, x in zip(tasks, v):
                d = by.setdefault(t["level"], {"n": 0, "pass": 0, "wrong": 0, "invalid": 0, "empty": 0})
                d["n"] += 1
                d[x["verdict"]] += 1
            for d in by.values():
                d["rate"] = round(d["pass"] / d["n"], 4)
                d["ci95"] = wilson(d["pass"], d["n"])
            k = sum(x["verdict"] == "pass" for x in v)
            sib = self.siblings.get(split, set())
            free = [(t, x) for t, x in zip(tasks, v) if t["task_id"] not in sib]
            kf = sum(x["verdict"] == "pass" for _, x in free)
            res = {"round": r, "arm": arm, "split": split, "n": len(tasks), "pass": k,
                   "rate": round(k / max(1, len(tasks)), 4), "by_level": dict(sorted(by.items())),
                   "valid_rate": round(sum(x["verdict"] not in ("invalid", "empty") for x in v) / max(1, len(v)), 4),
                   "sibling_free": {"n": len(free), "pass": kf, "rate": round(kf / max(1, len(free)), 4),
                                    "ci95": wilson(kf, len(free))},
                   "per_task": {t["task_id"]: x["verdict"] for t, x in zip(tasks, v)}}
            if split != "validation":
                self.ledger({**entry, "event": "result", "pass": k, "rate": res["rate"]})
        json.dump(res, open(f, "w"), indent=1)
        self.mark(f"round_{r}", arm, f"eval_{split}")
        return res

    def ledger(self, entry):
        path = os.environ.get("RAMAN_LEDGER", os.path.join(ROOT, "runs", "heldout_ledger.jsonl"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps({"time": time.time(), **entry}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # ------------------------------------------------------------ one round
    def round(self, r):
        if self.done(f"round_{r}", "round"):
            return
        t0 = time.time()
        probe = self.probe(r)
        tasks = self.pick_tasks(r, probe)
        att_b = self.attempts(r, "B", tasks)
        att_c = self.attempts(r, "C", tasks)
        gfail = self.greedy_fail(r, tasks)
        new_b = self.new_data(r, "B", tasks, att_b, gfail)
        b_counts = {lv: sum(x["level"] == lv for x in new_b) for lv in LEVELS}
        self.new_data(r, "C", tasks, att_c, gfail, b_counts)
        self.new_data(r, "D", tasks, [], gfail)
        cum = {arm: self.cumulative(r, arm) for arm in ("B", "C", "D")}
        cum["A2"] = []
        # one step budget for every trained arm, set by B's data (section 7: same compute)
        steps = math.ceil(self.a.epochs * (len(self.l1_pairs) + len(cum["B"])) / self.a.bsz / (1 - 0.15))
        steps = min(steps, self.a.max_steps) if self.a.max_steps else steps
        for arm in TRAINED_ARMS:
            self.train(r, arm, cum[arm], steps)
        splits = ["validation"] + (["heldout", "heldout_ops"] if self.a.heldout else [])
        if self.a.hard and r == self.a.rounds:  # Exam 2, once, after the last round (A is round 0)
            splits += HARD_SPLITS
        report = {"round": r, "probe": probe, "tasks": len(tasks), "steps": steps,
                  "data": {arm: len(cum[arm]) for arm in cum}, "new_B_by_level": b_counts,
                  "attempt_pass_B": round(sum(x["verdict"] == "pass" for x in att_b) / max(1, len(att_b)), 4),
                  "audit_B": json.load(open(self.path(f"round_{r}", "B", "audit.json"))),
                  "eval": {}}
        for arm in ["A"] + TRAINED_ARMS:
            self.prefetch(r, arm, splits)
            for sp in splits:
                e = self.evaluate(r, arm, sp)
                report["eval"].setdefault(arm, {})[sp] = {k: e.get(k) for k in ("n", "pass", "rate", "by_level",
                                                                                 "valid_rate", "sibling_free")}
                if arm == "A" and r == 1 and sp == "heldout" and not self.a.no_gate:  # SPEC 6.4 gate for the T-taught Raman-0
                    l1 = e["by_level"].get("L1", {}).get("rate", 0)
                    gate = {"l1": l1, "valid_rate": e["valid_rate"], "passed": l1 >= 0.10 and e["valid_rate"] >= 0.80}
                    if not gate["passed"] and self.a.gate_waiver:  # a documented deviation, never silent
                        gate["waived_by"] = self.a.gate_waiver
                        self.log(round=r, step="gate_waived", **gate)
                    elif not gate["passed"]:
                        raise SystemExit(f"Raman-0 gate failed: held-out L1 {l1}, valid {e['valid_rate']}")
                    report["gate"] = gate
        if self.hf and r > 1:  # Phase 5: 3 GB per model; round r-1 models are no longer read
            import shutil
            for arm in TRAINED_ARMS:
                shutil.rmtree(self.path(f"round_{r - 1}", arm, self.model_file), ignore_errors=True)
        report["sec"] = round(time.time() - t0)
        json.dump(report, open(self.path(f"round_{r}", "report.json"), "w"), indent=1)
        self.mark(f"round_{r}", "round")
        self.log(round=r, step="round_done", sec=report["sec"],
                 val={arm: report["eval"][arm]["validation"]["rate"] for arm in report["eval"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--raman0", required=True)
    ap.add_argument("--tokens-dir", help="Raman backend only: tokenizer and corpus")
    ap.add_argument("--backend", choices=["raman", "hf"], default="raman")
    ap.add_argument("--lr", type=float, default=1e-5, help="hf backend fine-tune learning rate")
    ap.add_argument("--lora", type=int, default=0, help="hf backend: LoRA rank (0 = full fine-tune)")
    ap.add_argument("--hard", action="store_true", help="Exam 2 (tasks/frozen_hard) after the last round")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tasks", type=int, default=2000)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--probe-tasks", type=int, default=50)
    ap.add_argument("--probe-k", type=int, default=4)
    ap.add_argument("--explore", type=float, default=0.10)
    ap.add_argument("--cap", type=int, default=4)
    ap.add_argument("--fail-weight", type=float, default=2.0)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--gen-bsz", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--judge-workers", type=int)
    ap.add_argument("--eval-limit", type=int)
    ap.add_argument("--heldout", action="store_true", help="also evaluate held-out sets (counted in the ledger)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gate-waiver", default="", help="deviation record (doc#anchor) that lets a failed round-1 gate continue; logged in report.json")
    ap.add_argument("--no-gate", action="store_true", help="smoke tests only: skip the round-1 Raman-0 gate")
    a = ap.parse_args()
    frozen_split.verify(os.path.join(ROOT, "tasks", "frozen"))  # m2: evaluation sets are the frozen ones
    run = Run(a)
    cfg = run.path("loop_config.json")
    if os.path.exists(cfg):  # M6: a resume must not silently change settings that shape results
        old = json.load(open(cfg))
        diff = {k for k in set(old) | set(vars(a)) if old.get(k) != vars(a).get(k)} - RESUME_FREE
        if diff:
            raise SystemExit(f"loop_config differs from the run being resumed: {sorted(diff)}")
    json.dump(vars(a), open(cfg, "w"), indent=1)
    for r in range(1, a.rounds + 1):
        run.round(r)


if __name__ == "__main__":
    main()
