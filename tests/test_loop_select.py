"""Selection rules of rounds.loop.Run.new_data, without models or the sandbox.

    python -m tests.test_loop_select
"""
import os
import tempfile
import types

from rounds.loop import Run


def fake_run(tmp, cap=2, fail_weight=2.0):
    r = types.SimpleNamespace(dir=tmp, a=types.SimpleNamespace(cap=cap, fail_weight=fail_weight, seed=1))
    for name in ("path", "done", "mark", "norm"):
        setattr(r, name, getattr(Run, name).__get__(r) if name != "norm" else Run.norm)
    return r


def att(tid, lv, out, verdict):
    return {"task_id": tid, "level": lv, "output": out, "verdict": verdict}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        r = fake_run(tmp)
        rows = [att("t1", "L1", "def f(x):\n    return x\n", "pass"),
                att("t1", "L1", "def f(x):  # same fix, other comment\n    return x\n", "pass"),  # duplicate
                att("t1", "L1", "def f(x):\n    return x + 0\n", "pass"),
                att("t1", "L1", "def f(x):\n    return x * 1\n", "pass"),  # over the cap of 2
                att("t2", "L2", "def g(y):\n    return y\n", "pass"),
                att("t2", "L2", "def g(y):\n    return -y\n", "wrong"),
                att("t3", "L3", "def h(z):\n    return z\n", "invalid")]
        b = Run.new_data(r, 1, "B", [], rows, greedy_fail={"t2"})
        assert [x["task_id"] for x in b] == ["t1", "t1", "t2"], b
        assert [x["weight"] for x in b] == [1.0, 1.0, 2.0], b
        counts = {"L1": 2, "L2": 1, "L3": 0, "L4": 0}
        c_rows = [dict(x, verdict=None) for x in rows]  # C never sees verdicts
        c = Run.new_data(r, 1, "C", [], c_rows, set(), counts)
        by = {lv: sum(x["level"] == lv for x in c) for lv in counts}
        assert by == counts, by
        assert all(x["weight"] == 1.0 for x in c)
        # resume: a finished step is read back, not recomputed
        assert Run.new_data(r, 1, "B", [], [], set()) == b
        assert os.path.exists(os.path.join(tmp, "round_1", "B", "data.done"))
    print("ok: B dedups, caps per task, weights greedy failures; C matches B per level without verdicts; resume reads back")


if __name__ == "__main__":
    main()
