import sys, os, json, glob
sys.argv = ["upload.py", "run-x"] + sorted(glob.glob("/tmp/simrun/rounds/round_*/*/model.pt"))
os.environ["GH_TOKEN"] = "dummy"
sys.path.insert(0, "/home/claude/review/ops")
import upload
assets = {}   # name -> asset, like GitHub: names are unique per release
def call(method, url, data=None, ctype=None, timeout=60):
    if method == "GET" and "/releases/tags/" in url: return 200, {"id": 1}
    if method == "GET" and url.endswith("assets?per_page=100"): return 200, list(assets.values())
    if method == "DELETE": return 204, None
    if method == "POST" and "uploads.github.com" in url:
        name = url.split("name=")[1]
        if name in assets: return 422, '{"errors":[{"code":"already_exists","field":"name"}]}'
        assets[name] = {"name": name, "size": len(data), "id": len(assets)}
        return 201, assets[name]
upload.call = call
print("first sync exit", upload.main()); print("assets on release:", list(assets))
print("second sync exit", upload.main()); print("assets on release:", list(assets))
