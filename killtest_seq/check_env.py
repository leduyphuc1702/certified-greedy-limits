"""Prints package versions and the Hugging Face revisions in the local cache, against the frozen ones.

check_env.py   (run after the first run.py call has downloaded models and data)
"""
import importlib.metadata as md

from huggingface_hub import scan_cache_dir

REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
}

for line in open(__file__.replace("check_env.py", "requirements-killtest.txt")):
    if "==" in line and not line.startswith("#"):
        p, v = line.strip().split("==")
        try:
            have = md.version(p)
        except md.PackageNotFoundError:
            have = "missing"
        print(f"{p:16s} frozen {v:10s} installed {have}{'' if have == v else '  <-- differs'}")

cached = {r.repo_id: {x.commit_hash for x in r.revisions} for r in scan_cache_dir().repos}
for repo, rev in REVISIONS.items():
    have = cached.get(repo)
    state = "not downloaded" if have is None else ("ok" if rev in have else f"DIFFERENT {sorted(have)}")
    print(f"{repo:36s} {state}")
