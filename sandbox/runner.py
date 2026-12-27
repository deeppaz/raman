"""Runs inside the sandbox container. Untrusted code executes here.

stdin: one JSON object
    {"code": str, "entry": str, "inputs": [[enc_arg, ...], ...], "per_input_timeout": float}
or, for task generation only (trusted code: canonicals and our own mutants),
    {"batch": [{"code", "entry", "inputs"}, ...], "per_input_timeout": float}

stdout (private fd): length-prefixed JSON frames, always starting with {"hello": 1}.
    single: {"i": k, "o": outcome} per input in order, then {"done": n}
    batch:  {"j": job, "i": k, "o": outcome} ..., {"jdone": job} per job, then {"done": jobs}
outcome: ["ok", enc] | ["raised", ExceptionName] | ["error", reason]

This file is not the security boundary; the container is. Nothing here knows the
expected outputs, so forged or extra frames can only make an attempt fail.
After the first per-input timeout the remaining inputs are reported as timeouts.
"""
import json
import os
import signal
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typed  # noqa: E402


class _Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _set(t):
    signal.setitimer(signal.ITIMER_REAL, t)


def _run_job(code, entry, inputs, timeout, emit):
    ns = {"__name__": "candidate", "__builtins__": __builtins__}
    try:
        _set(timeout)
        exec(compile(code, "<candidate>", "exec"), ns)
        _set(0)
    except BaseException as e:  # noqa: BLE001
        _set(0)
        return f"load:{type(e).__name__}"
    fn = ns.get(entry)
    if not callable(fn):
        return "no entry"
    timed_out = False
    for i, enc_args in enumerate(inputs):
        if timed_out:
            emit(i, ["error", "timeout"])
            continue
        try:
            args = [typed.decode(a) for a in enc_args]
            _set(timeout)
            result = fn(*args)
            _set(0)
            outcome = ["ok", typed.encode(result)]
        except _Timeout:
            outcome, timed_out = ["error", "timeout"], True
        except typed.Unserializable as e:
            _set(0)
            outcome = ["error", f"unserializable:{e}"]
        except Exception as e:  # noqa: BLE001
            _set(0)
            outcome = ["raised", type(e).__name__]
        except BaseException as e:  # noqa: BLE001
            _set(0)
            outcome = ["error", f"base:{type(e).__name__}"]
        emit(i, outcome)
    return None


def main():
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    out_fd = os.dup(1)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    out = os.fdopen(out_fd, "wb", buffering=0)

    def frame(obj):
        data = json.dumps(obj, separators=(",", ":")).encode()
        out.write(struct.pack(">I", len(data)) + data)

    frame({"hello": 1})  # before any candidate code: the host knows the container started
    timeout = float(job.get("per_input_timeout", 2.0))
    signal.signal(signal.SIGALRM, _alarm)
    sys.setrecursionlimit(3000)

    if "batch" in job:
        for j, b in enumerate(job["batch"]):
            fatal = _run_job(b["code"], b["entry"], b["inputs"], timeout,
                             lambda i, o, j=j: frame({"j": j, "i": i, "o": o}))
            frame({"jdone": j, "fatal": fatal})
        frame({"done": len(job["batch"])})
        return

    fatal = _run_job(job["code"], job["entry"], job["inputs"], timeout,
                     lambda i, o: frame({"i": i, "o": o}))
    if fatal:
        frame({"fatal": fatal})
        return
    frame({"done": len(job["inputs"])})


if __name__ == "__main__":
    main()
