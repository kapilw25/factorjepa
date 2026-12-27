"""Lease a checkpoint from HF for one eval run on a disk-capped box: `fetch` downloads it, `release` deletes it through
utils.cache_policy.guarded_delete (deleted only with --cache-policy 2). CPU-only.

Built for the video held-out test on the shared Hospital-Bench box (20 GB disk cap for factorjepa, Fri Nov 27 2026):
the four 1B arms need 8.3 GB of checkpoints each (ckpt_best + student_encoder), so they are fetched and released one
arm at a time. Re-downloadable copies of files on HF only; never point `release` at anything else.

`release-backed` (ICWM GPU box, Sun Dec 27 2026: 9 L7 and 12 L6b arms train on one 450 GB disk, about 12 GB of
checkpoints each): deletes the files of one local arm folder that match a glob, but only after HF lists every one of
them at the same path; if any match is missing on HF it deletes nothing and exits 1, so a failed upload never costs
the only copy of a trained weight. The local folder path is its path in the repo (outputs/... on both sides).
USAGE:
    python -u src/utils/hf_ckpt_lease.py fetch --repo anonymousML123/factorjepa-outputs \\
        --path-in-repo outputs/poc/vjepa_2_1_vitg_1B/train/m09c_surgery_raw_encoder/m09c_ckpt_best.pt --dest-dir ckpt_lease
    python -u src/utils/hf_ckpt_lease.py release --dest-dir ckpt_lease \\
        --path-in-repo outputs/poc/vjepa_2_1_vitg_1B/train/m09c_surgery_raw_encoder/m09c_ckpt_best.pt --cache-policy 2
    python -u src/utils/hf_ckpt_lease.py release-backed --repo anonymousML123/factorjepa-outputs \\
        --local-dir outputs/poc/vjepa_2_1_vitg_1B/train/m09c_surgery_raw_onestage_emateacher_encoder --glob '*.pt' \\
        --cache-policy 2
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.cache_policy import add_cache_policy_arg, guarded_delete  # noqa: E402


def remote_files(repo: str, folder: str) -> set:
    """Paths (relative to folder) of every file HF lists under folder in the dataset repo."""
    tree = HfApi().list_repo_tree(repo, path_in_repo=folder, repo_type="dataset", recursive=True)
    return {item.path[len(folder) + 1:] for item in tree if isinstance(item, RepoFile)}


def release_backed(local_dir: Path, glob: str, remote: set, policy: str) -> int:
    """Delete local_dir's files matching glob (recursive) if every one is in remote; else delete nothing and exit 1.
    Returns the number of files deleted."""
    if not local_dir.is_dir():
        sys.exit(f"FATAL: {local_dir} is not a folder")
    local = sorted(p for p in local_dir.rglob(glob) if p.is_file())
    missing = [p for p in local if str(p.relative_to(local_dir)) not in remote]
    if missing:
        sys.exit(f"FATAL: {len(missing)} of {len(local)} files are not on HF, nothing deleted: "
                 + ", ".join(str(p.relative_to(local_dir)) for p in missing))
    n = sum(guarded_delete(p, policy, label="checkpoint backed on HF") for p in local)
    print(f"release-backed: {local_dir} {glob}: {len(local)} files on HF, {n} deleted")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--repo", required=True)
    f.add_argument("--path-in-repo", required=True)
    f.add_argument("--dest-dir", type=Path, required=True)
    r = sub.add_parser("release")
    r.add_argument("--path-in-repo", required=True)
    r.add_argument("--dest-dir", type=Path, required=True)
    add_cache_policy_arg(r)
    b = sub.add_parser("release-backed")
    b.add_argument("--repo", required=True)
    b.add_argument("--local-dir", type=Path, required=True)
    b.add_argument("--glob", required=True)
    add_cache_policy_arg(b)
    a = p.parse_args()
    if a.cmd == "fetch":
        out = hf_hub_download(a.repo, a.path_in_repo, repo_type="dataset", local_dir=a.dest_dir)
        size = Path(out).stat().st_size
        print(f"fetched {out} ({size / 1e9:.2f} GB)")
        return
    if a.cache_policy is None:
        sys.exit(f"FATAL: {a.cmd} needs an explicit --cache-policy (2 deletes)")
    if a.cmd == "release-backed":
        release_backed(a.local_dir, a.glob, remote_files(a.repo, a.local_dir.as_posix().rstrip("/")), str(a.cache_policy))
        return
    target = a.dest_dir / a.path_in_repo
    if not target.is_file():
        sys.exit(f"FATAL: {target} is not a leased file")
    guarded_delete(target, str(a.cache_policy), label="leased checkpoint")


if __name__ == "__main__":
    main()
