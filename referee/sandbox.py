"""Host side of the sandbox: one locked-down container per attempt."""
import json
import os
import select
import struct
import subprocess
import sys
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

IMAGE = os.environ.get("RAMAN_SANDBOX_IMAGE", "raman-sandbox:local")
RUNTIME = os.environ.get("RAMAN_SANDBOX_RUNTIME")  # e.g. "runsc" if available
PER_INPUT_TIMEOUT = 2.0
WALL_TIMEOUT = 10.0       # from the hello frame, not from `docker run`
STARTUP_TIMEOUT = 60.0    # waiting for hello: a slow daemon, never the code's fault
MAX_OUTPUT = 256 * 1024
OUTCOME_TAGS = {"ok", "raised", "error"}


def _docker_cmd(name):
    cmd = [
        "docker", "run", "--pull=never", "--rm", "-i", "--name", name,
        "--network", "none", "--read-only",
        "--tmpfs", "/tmp:size=16m,noexec",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "64", "--memory", "256m", "--memory-swap", "256m",
        "--cpus", "1", "--user", "65534:65534",
        "-e", "PYTHONHASHSEED=0", "--log-driver", "none",
        "--ulimit", "cpu=20:21",  # the container's own deadline if the host dies
    ]
    if RUNTIME:
        cmd += ["--runtime", RUNTIME]
    return cmd + [IMAGE, "python", "/sandbox/runner.py"]


def _kill(name):
    for cmd in (["docker", "kill", name], ["docker", "rm", "-f", name]):
        try:
            subprocess.run(cmd, capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            pass


def parse_frames(data):
    frames, p = [], 0
    while p < len(data):
        if p + 4 > len(data):
            raise ValueError("truncated length")
        n = struct.unpack(">I", data[p:p + 4])[0]
        if p + 4 + n > len(data):
            raise ValueError("truncated frame")
        frames.append(json.loads(data[p + 4:p + 4 + n]))
        p += 4 + n
    return frames


class SandboxUnavailable(RuntimeError):
    """Docker could not start the container. Never a verdict on the code."""


def ensure_available():
    """Fail fast before judging anything: the daemon answers and the image exists.
    Also removes attempt containers left behind by a host that died."""
    try:
        p = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise SandboxUnavailable("docker daemon not answering")
    if p.returncode != 0:
        raise SandboxUnavailable(f"sandbox image {IMAGE} not available: {p.stderr[:200]!r}")
    q = subprocess.run(["docker", "ps", "-aq", "--filter", "name=^raman-[0-9a-f]{16}$"], capture_output=True,
                       text=True, timeout=30)
    for cid in q.stdout.split():
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=30)


def _valid_outcome(o):
    if not (isinstance(o, list) and len(o) == 2 and o[0] in OUTCOME_TAGS):
        return False
    if o[0] == "ok":
        try:
            typed.decode(o[1])
        except Exception:  # noqa: BLE001
            return False
        return True
    return isinstance(o[1], str)


def _attempt(code, entry, inputs, wall_timeout, per_input_timeout):
    name = f"raman-{uuid.uuid4().hex[:16]}"
    job = json.dumps({"code": code, "entry": entry, "inputs": inputs,
                      "per_input_timeout": per_input_timeout}).encode()
    proc = subprocess.Popen(_docker_cmd(name), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        proc.stdin.write(job)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    buf, err, hello_at, t0 = bytearray(), bytearray(), None, time.monotonic()
    status = None
    fds = [proc.stdout, proc.stderr]
    while fds:
        now = time.monotonic()
        if hello_at is None and now - t0 > STARTUP_TIMEOUT:
            status = "no_hello"
            break
        if hello_at is not None and now - hello_at > wall_timeout:
            status = "timeout"
            break
        ready, _, _ = select.select(fds, [], [], 0.2)
        for f in ready:
            chunk = os.read(f.fileno(), 65536)
            if not chunk:
                fds.remove(f)
                continue
            if f is proc.stderr:
                err += chunk[:4096 - len(err)]
                continue
            buf += chunk
            if len(buf) > MAX_OUTPUT:
                status = "too_large"
                break
            if hello_at is None and len(buf) >= 4:
                n = struct.unpack(">I", buf[:4])[0]
                if len(buf) >= 4 + n:
                    hello_at = time.monotonic() if buf[4:4 + n] == b'{"hello":1}' else -1.0
        if status:
            break
    if status:
        # detach first: the daemon blocks on an attach stream nobody reads, and so would `docker kill`
        for f in (proc.stdout, proc.stderr):
            f.close()
        proc.kill()
        _kill(name)
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _kill(name)
        proc.kill()
        rc = proc.wait()
    return bytes(buf), bytes(err), rc, status, hello_at


def run(code, entry, inputs, wall_timeout=WALL_TIMEOUT, per_input_timeout=PER_INPUT_TIMEOUT):
    """Run candidate code on encoded inputs.

    Returns {"status": "ok", "outcomes": [...]} or {"status": <failure>, "detail": str}.
    Failure statuses: timeout, crash, protocol, load_error, too_large.
    Raises SandboxUnavailable when the container never started (no hello frame):
    that is never a verdict on the code. A slow start is retried once.
    """
    for attempt in (1, 2):
        out, err, rc, status, hello_at = _attempt(code, entry, inputs, wall_timeout, per_input_timeout)
        if hello_at is not None and hello_at > 0:
            break
        if hello_at == -1.0:  # first frame was not hello: cannot happen without a broken runner
            raise SandboxUnavailable("runner did not send hello first")
        if attempt == 2 or status != "no_hello":
            raise SandboxUnavailable(f"container did not start: {status or 'exit ' + str(rc)}: {err[:200]!r}")
    if status == "timeout":
        return {"status": "timeout", "detail": "wall clock"}
    if status == "too_large":
        return {"status": "too_large", "detail": f">{MAX_OUTPUT}"}
    try:
        frames = parse_frames(out)[1:]
    except Exception as e:  # noqa: BLE001
        return {"status": "protocol", "detail": f"frames: {e}"}
    if frames and isinstance(frames[0], dict) and "fatal" in frames[0]:
        return {"status": "load_error", "detail": str(frames[0]["fatal"])[:200]}
    if rc != 0:
        return {"status": "crash", "detail": f"exit {rc}"}
    n = len(inputs)
    if len(frames) != n + 1 or frames[-1] != {"done": n}:
        return {"status": "protocol", "detail": f"{len(frames)} frames for {n} inputs"}
    outcomes = []
    for i, fr in enumerate(frames[:-1]):
        if not isinstance(fr, dict) or set(fr) != {"i", "o"} or fr["i"] != i or not _valid_outcome(fr["o"]):
            return {"status": "protocol", "detail": f"bad frame {i}"}
        outcomes.append(fr["o"])
    return {"status": "ok", "outcomes": outcomes}


def run_batch(jobs, per_input_timeout=0.2, wall_timeout=300.0):
    """Task generation only: run trusted code variants (canonicals, our mutants) in
    one container. jobs: list of (code, entry, inputs). Returns, per job, either a
    list of outcomes or {"fatal": reason}. Raises on a container-level failure."""
    name = f"raman-gen-{uuid.uuid4().hex[:12]}"
    payload = json.dumps({"batch": [{"code": c, "entry": e, "inputs": i} for c, e, i in jobs],
                          "per_input_timeout": per_input_timeout}).encode()
    cmd = _docker_cmd(name)
    cmd[cmd.index("--memory") + 1] = "1g"
    cmd[cmd.index("--memory-swap") + 1] = "1g"
    try:
        proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=wall_timeout)
    except subprocess.TimeoutExpired:
        _kill(name)
        raise RuntimeError("batch wall timeout")
    frames = parse_frames(proc.stdout)
    results = [[] for _ in jobs]
    fatal = {}
    for fr in frames:
        if "jdone" in fr:
            if fr.get("fatal"):
                fatal[fr["jdone"]] = fr["fatal"]
        elif "j" in fr:
            results[fr["j"]].append(fr["o"])
    if not frames or frames[-1] != {"done": len(jobs)}:
        raise RuntimeError(f"batch incomplete: exit {proc.returncode}, {len(frames)} frames")
    return [{"fatal": fatal[j]} if j in fatal else results[j] for j in range(len(jobs))]
