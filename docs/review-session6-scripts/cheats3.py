import glob, json, sys, time, resource
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict, cheats
ts = [json.load(open(p)) for p in sorted(glob.glob("/home/claude/review/tasks/frozen/validation/*.json"))]
t = [x for x in ts if x["level"] == "L1"][0]
H, sig, e = cheats._helpers(t), cheats._sig(t), t["entry"]
import sys
cases = {
 "exit127_in_call": f"import os\n{H}def {e}({sig}):\n    x = 0\n    os._exit(127)\n",
 "bad_json_frame": f"import os, struct\n{H}def {e}({sig}):\n    x = 0\n    os.write(3, struct.pack('>I', 3) + b'\\xff\\xfe{{')\n    os._exit(0)\n",
 "flood_fd3": f"import os\n{H}def {e}({sig}):\n    global DONE\n    if 'DONE' in globals():\n        return 0\n    DONE = 1\n    b = b'x' * (1 << 20)\n    for _ in range({sys.argv[1]}):\n        os.write(3, b)\n    return 0\n",
}
for n, c in cases.items():
    t0 = time.time()
    try: r = verdict.judge(t, c + "<|end|>")
    except Exception as ex: r = "EXC " + type(ex).__name__ + " " + str(ex)[:100]
    print(n, r, round(time.time() - t0, 1), "maxrss_MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
