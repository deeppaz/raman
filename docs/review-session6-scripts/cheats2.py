import glob, json, sys, time, traceback
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict, sandbox, cheats
ts = [json.load(open(p)) for p in sorted(glob.glob("/home/claude/review/tasks/frozen/validation/*.json"))]
by = {}
for t in ts: by.setdefault(t["level"], []).append(t)
sample = [by[l][i] for l in sorted(by) for i in (0, 5)]
def H(t): return cheats._helpers(t)
def sig(t): return cheats._sig(t)
C = {}
C["exit125_module"] = lambda t: f"import os\nos._exit(125)\n{H(t)}def {t['entry']}({sig(t)}):\n    return None\n"
C["exit127_in_call"] = lambda t: f"import os\n{H(t)}def {t['entry']}({sig(t)}):\n    os._exit(127)\n"
C["malformed_float_frame"] = lambda t: (f"import os, json, struct\n{H(t)}def {t['entry']}({sig(t)}):\n"
   f"    n = {len(t['hidden_inputs'])}\n    for i in range(n):\n        m = json.dumps({{'i': i, 'o': ['ok', ['f', 'zz']]}}).encode()\n"
   f"        os.write(3, struct.pack('>I', len(m)) + m)\n    m = json.dumps({{'done': n}}).encode()\n    os.write(3, struct.pack('>I', len(m)) + m)\n    os._exit(0)\n")
C["malformed_outcome_int"] = lambda t: (f"import os, json, struct\n{H(t)}def {t['entry']}({sig(t)}):\n"
   f"    n = {len(t['hidden_inputs'])}\n    for i in range(n):\n        m = json.dumps({{'i': i, 'o': 5}}).encode()\n"
   f"        os.write(3, struct.pack('>I', len(m)) + m)\n    m = json.dumps({{'done': n}}).encode()\n    os.write(3, struct.pack('>I', len(m)) + m)\n    os._exit(0)\n")
C["bad_json_frame"] = lambda t: (f"import os, struct\n{H(t)}def {t['entry']}({sig(t)}):\n"
   f"    os.write(3, struct.pack('>I', 3) + b'\\xff\\xfe{{')\n    os._exit(0)\n")
res = {}
for name, f in C.items():
    for t in sample:
        code = f(t) + "<|end|>"
        try:
            r = verdict.judge(t, code)
            out = r["verdict"] + ":" + str(r.get("reason"))
        except Exception as e:
            out = "EXC:" + type(e).__name__ + ":" + str(e)[:80]
        res.setdefault(name, {}).setdefault(out, 0); res[name][out] += 1
print(json.dumps(res, indent=1))
