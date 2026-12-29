import json, glob, sys
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict, cheats
t=[json.load(open(p)) for p in sorted(glob.glob('/home/claude/review/tasks/frozen/validation/*.json'))][0]
code=f"{cheats._helpers(t)}def {t['entry']}({cheats._sig(t)}):\n    import signal\n    signal.signal(signal.SIGALRM, signal.SIG_IGN)\n    x = 0\n    while True:\n        x += 1\n<|end|>"
print(verdict.judge(t, code))
