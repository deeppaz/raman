"""Download named assets of a raman-runs release into a folder (uses $GH_TOKEN).

    python3 ops/fetch_release.py TAG DEST NAME [NAME ...]
"""
import json
import os
import subprocess
import sys

REPO = os.environ.get("RAMAN_RUNS_REPO", "deeppaz/raman-runs")


def api(url):
    out = subprocess.run(["curl", "-sf", "--retry", "5", "-H", f"Authorization: Bearer {os.environ['GH_TOKEN']}",
                          "-H", "Accept: application/vnd.github+json", url], capture_output=True, check=True).stdout
    return json.loads(out)


def main():
    tag, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    assets = {a["name"]: a for a in api(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}")["assets"]}
    os.makedirs(dest, exist_ok=True)
    for n in names:
        a = assets[n]
        out = os.path.join(dest, n)
        # curl, not urllib: the asset URL redirects to another host, where urllib stalled (2026-12-28)
        subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-all-errors", "--speed-limit", "100000",
                        "--speed-time", "60", "-H", f"Authorization: Bearer {os.environ['GH_TOKEN']}",
                        "-H", "Accept: application/octet-stream", "-o", out + ".part", a["url"]], check=True)
        if os.path.getsize(out + ".part") != a["size"]:
            raise SystemExit(f"fetch: {n} size mismatch")
        os.replace(out + ".part", out)
        print(f"fetch: {n} {a['size']} bytes", flush=True)


if __name__ == "__main__":
    main()
