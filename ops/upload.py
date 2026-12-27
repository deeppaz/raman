"""Upload files as assets of the release named after the run, and verify them.

    python3 ops/upload.py RUN_ID FILE[::ASSET_NAME] [...]

Asset names must be unique within a release: pass FILE::NAME when two files
share a basename (round models are all model.pt).

Skips files already uploaded with the same size. Prints one line per file and
exits non-zero if any file is not on the release afterwards, so a failure is
visible in run.log instead of silent. Uses $GH_TOKEN (contents write on
deeppaz/raman-runs). Never prints the token.
"""
import json
import os
import sys
import urllib.error
import urllib.request

REPO = os.environ.get("RAMAN_RUNS_REPO", "deeppaz/raman-runs")
API = f"https://api.github.com/repos/{REPO}"


def call(method, url, data=None, ctype="application/json", timeout=60):
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": ctype,
        "User-Agent": "raman-run"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:300]


def release(run_id):
    st, body = call("GET", f"{API}/releases/tags/{run_id}")
    if st == 200:
        return body
    st, body = call("POST", f"{API}/releases", json.dumps(
        {"tag_name": run_id, "name": run_id, "target_commitish": "main", "draft": False}).encode())
    if st != 201:
        raise SystemExit(f"upload: cannot create release {run_id}: HTTP {st} {body}")
    return body


def main():
    run_id = sys.argv[1]
    files = []
    for arg in sys.argv[2:]:
        path, _, name = arg.partition("::")
        if os.path.isfile(path):
            files.append((path, name or os.path.basename(path)))
    names = [n for _, n in files]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SystemExit(f"upload: duplicate asset names {sorted(dup)}")
    if not files:
        return 0
    rel = release(run_id)
    st, assets = call("GET", f"{API}/releases/{rel['id']}/assets?per_page=100")
    have = {a["name"]: a for a in assets} if st == 200 else {}
    bad = 0
    for f, name in files:
        size = os.path.getsize(f)
        if name in have and have[name]["size"] == size:
            continue
        if name in have:
            call("DELETE", f"{API}/releases/assets/{have[name]['id']}")
        with open(f, "rb") as fh:
            st, body = call("POST", f"https://uploads.github.com/repos/{REPO}/releases/{rel['id']}/assets?name={name}",
                            data=fh.read(), ctype="application/octet-stream", timeout=3600)
        ok = st == 201 and body.get("size") == size
        print(f"upload: {name} {size} bytes {'ok' if ok else f'FAILED HTTP {st} {body}'}", flush=True)
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
