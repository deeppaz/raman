"""Host side of the sandbox: one locked-down container per attempt."""
import json
import os
import struct
import subprocess
import uuid

IMAGE = os.environ.get("RAMAN_SANDBOX_IMAGE", "raman-sandbox:local")
RUNTIME = os.environ.get("RAMAN_SANDBOX_RUNTIME")  # e.g. "runsc" if available
PER_INPUT_TIMEOUT = 2.0
WALL_TIMEOUT = 10.0
MAX_OUTPUT = 256 * 1024


def _docker_cmd(name):
    cmd = [
        "docker", "run", "--pull=never", "--rm", "-i", "--name", name,
        "--network", "none", "--read-only",
        "--tmpfs", "/tmp:size=16m,noexec",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "64", "--memory", "256m", "--memory-swap", "256m",
        "--cpus", "1", "--user", "65534:65534",
        "-e", "PYTHONHASHSEED=0", "--log-driver", "none",
    ]
    if RUNTIME:
        cmd += ["--runtime", RUNTIME]
    return cmd + [IMAGE, "python", "/sandbox/runner.py"]


def _kill(name):
    subprocess.run(["docker", "kill", name], capture_output=True)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)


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


INFRA_ERRORS = (b"Cannot connect to the Docker daemon", b"Is the docker daemon running", b"No such image",
                b"Unable to find image", b"error during connect", b"docker: Error response from daemon")


def check_infra(proc):
    if proc.stdout:
        return
    if proc.returncode in (125, 126, 127) or any(e in proc.stderr for e in INFRA_ERRORS):
        raise SandboxUnavailable(f"docker exit {proc.returncode}: {proc.stderr[:200]!r}")


def ensure_available():
    """Fail fast before judging anything: the daemon answers and the image exists."""
    p = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    if p.returncode != 0:
        raise SandboxUnavailable(f"sandbox image {IMAGE} not available: {p.stderr[:200]!r}")


def run(code, entry, inputs, wall_timeout=WALL_TIMEOUT, per_input_timeout=PER_INPUT_TIMEOUT):
    """Run candidate code on encoded inputs.

    Returns {"status": "ok", "outcomes": [...]} or {"status": <failure>, "detail": str}.
    Failure statuses: timeout, crash, protocol, load_error, too_large.
    """
    name = f"raman-{uuid.uuid4().hex[:16]}"
    job = json.dumps({"code": code, "entry": entry, "inputs": inputs,
                      "per_input_timeout": per_input_timeout}).encode()
    try:
        proc = subprocess.run(_docker_cmd(name), input=job, capture_output=True,
                              timeout=wall_timeout)
    except subprocess.TimeoutExpired:
        _kill(name)
        return {"status": "timeout", "detail": "wall clock"}
    check_infra(proc)
    if len(proc.stdout) > MAX_OUTPUT:
        return {"status": "too_large", "detail": str(len(proc.stdout))}
    try:
        frames = parse_frames(proc.stdout)
    except Exception as e:  # noqa: BLE001
        return {"status": "protocol", "detail": f"frames: {e}"}
    if frames and "fatal" in frames[0]:
        return {"status": "load_error", "detail": frames[0]["fatal"]}
    if proc.returncode != 0:
        return {"status": "crash", "detail": f"exit {proc.returncode}"}
    n = len(inputs)
    if len(frames) != n + 1 or frames[-1] != {"done": n}:
        return {"status": "protocol", "detail": f"{len(frames)} frames for {n} inputs"}
    outcomes = []
    for i, fr in enumerate(frames[:-1]):
        if set(fr) != {"i", "o"} or fr["i"] != i:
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
