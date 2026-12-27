"""Download named assets of a raman-runs release into a folder (uses $GH_TOKEN).

    python3 ops/fetch_release.py TAG DEST NAME [NAME ...]
"""
import json
import os
import shutil
import sys
import urllib.request

REPO = os.environ.get("RAMAN_RUNS_REPO", "deeppaz/raman-runs")


def get(url, accept):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": accept, "User-Agent": "raman-run"}), timeout=600)


def main():
    tag, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    rel = json.load(get(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}", "application/vnd.github+json"))
    assets = {a["name"]: a for a in rel["assets"]}
    os.makedirs(dest, exist_ok=True)
    for n in names:
        a = assets[n]
        out = os.path.join(dest, n)
        with get(a["url"], "application/octet-stream") as r, open(out + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if os.path.getsize(out + ".part") != a["size"]:
            raise SystemExit(f"fetch: {n} size mismatch")
        os.replace(out + ".part", out)
        print(f"fetch: {n} {a['size']} bytes", flush=True)


if __name__ == "__main__":
    main()
