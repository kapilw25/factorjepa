"""Cut a clip subset out of the m10 mask TAR shards on HF by streaming, without storing the source shards. CPU-only.

The m10 masks of a corpus (e.g. data/full_local/m10_sam_segment/masks-*.tar in anonymousML123/factorjepa-outputs:
78 shards of about 1 GB for the 115,687 release clips) are packed by utils.hf_outputs through
utils.tar_shard.pack_dir_to_shards: one member <clip_key with "/" -> "__">.npz per clip, files in sorted name order,
rolled into size-capped shards, so each shard holds one contiguous name range (checked Thu Dec 3 2026 on all 78
full_local shards: 115,687 names, ranges ordered and disjoint). This reads the first member name of every shard (one
8 KB range request each), maps each wanted clip to the shard whose range holds it, streams only those shards,
stops a stream after its last wanted member and writes <output-dir>/<name>.npz, the flat layout that
utils/human_label_kit.py --masks-dir and m10's own masks/ dir use. Masks already in <output-dir> are kept and not
fetched again (each file is written to a temp name and moved into place, so an interrupted run leaves no partial
file). Fails loud if any wanted mask is not in the shard its name maps to. Public repo, no token needed.

Built for human check v1 (TODOs rows N20/H1, Thu Dec 3 2026): the sampled and reserve clips (1,306 after the
top-up) of data/human_label_check/v1/clips_to_fetch_v1.json need their masks on a box with little free disk.
USAGE:
    python -u src/utils/hf_mask_subset.py \\
        --repo anonymousML123/factorjepa-outputs --shard-prefix data/full_local/m10_sam_segment/masks- \\
        --subset data/human_label_check/v1/clips_to_fetch_v1.json \\
        --output-dir data/human_check_v1_local/m10_sam_segment/masks --workers 8 \\
        2>&1 | tee logs/hf_mask_subset_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import bisect
import io
import json
import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url

HEAD_BYTES = 8192   # tar blocks read to find a shard's first member: a PAX header (512 + records) + the ustar header


def mask_name(clip_key: str) -> str:
    """Member / file name of a clip's m10 mask (the name m10 writes and human_label_kit reads)."""
    return clip_key.replace("/", "__") + ".npz"


def first_member(url: str) -> str:
    """Name of a shard's first member (one small range request). The mask shards are PAX tars (tarfile.add
    writes a ././@PaxHeader block before each member), so the header bytes are parsed by tarfile itself."""
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{HEAD_BYTES - 1}"})
    head = urllib.request.urlopen(req, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(head), mode="r|") as tf:
        name = tf.next().name
    if not name.endswith(".npz"):
        raise RuntimeError(f"{url}: first tar member {name!r} is not a mask .npz")
    return name


def assign_to_shards(names: list, firsts: list) -> dict:
    """{shard position in firsts: set of names} for shards sorted by their first member name. A name maps to the
    last shard whose first member is <= the name. Fails loud on a name before the first shard."""
    if firsts != sorted(firsts) or len(set(firsts)) != len(firsts):
        raise RuntimeError("shard first-member names must be strictly increasing")
    out = {}
    for n in names:
        j = bisect.bisect_right(firsts, n) - 1
        if j < 0:
            raise RuntimeError(f"mask {n} sorts before the first shard ({firsts[0]})")
        out.setdefault(j, set()).add(n)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--shard-prefix", required=True, help="repo path prefix of the mask shards, ending before the index")
    p.add_argument("--subset", type=Path, required=True, help="json with a 'clip_keys' list")
    p.add_argument("--output-dir", type=Path, required=True, help="flat dir that receives <name>.npz")
    p.add_argument("--workers", type=int, required=True, help="parallel HF streams (network-bound)")
    a = p.parse_args()

    keys = json.loads(a.subset.read_text())["clip_keys"]
    if len(set(keys)) != len(keys):
        sys.exit(f"FATAL: {a.subset} lists a clip twice")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    have = [k for k in keys if (a.output_dir / mask_name(k)).exists()]
    want = sorted(mask_name(k) for k in keys if not (a.output_dir / mask_name(k)).exists())
    print(f"{len(keys)} clips in {a.subset}: {len(have)} masks already in {a.output_dir}, {len(want)} to fetch",
          flush=True)
    if not want:
        return
    files = sorted(f for f in HfApi().list_repo_files(a.repo, repo_type="dataset")
                   if f.startswith(a.shard_prefix) and f.endswith(".tar"))
    if not files:
        sys.exit(f"FATAL: no {a.shard_prefix}*.tar in {a.repo}")
    urls = [hf_hub_url(a.repo, f, repo_type="dataset") for f in files]
    with ThreadPoolExecutor(a.workers) as ex:   # network-bound range requests, not tensor work
        starts = list(ex.map(first_member, urls))
    order = sorted(range(len(starts)), key=lambda j: starts[j])
    by_pos = assign_to_shards(want, [starts[j] for j in order])
    blocks = sorted(order[pos] for pos in by_pos)
    need_of = {order[pos]: names for pos, names in by_pos.items()}
    print(f"{len(want)} masks in {len(blocks)} of {len(files)} shards; {a.workers} parallel streams", flush=True)

    def cut_block(b: int) -> tuple:
        """Stream shard b; write its wanted masks into the output dir. Returns (shard file, names written)."""
        need, got = need_of[b], set()
        with urllib.request.urlopen(urls[b], timeout=600) as resp, tarfile.open(fileobj=resp, mode="r|") as src:
            for m in src:
                if m.name not in need:
                    continue
                tmp = a.output_dir / (m.name + ".part")
                tmp.write_bytes(src.extractfile(m).read())
                os.replace(tmp, a.output_dir / m.name)
                got.add(m.name)
                if got == need:
                    break
        print(f"{files[b]}: {len(got)}/{len(need)} masks", flush=True)
        return files[b], got

    written = set()
    with ThreadPoolExecutor(a.workers) as ex:   # network-bound streams
        for _, got in ex.map(cut_block, blocks):
            written |= got
    short = sorted(set(want) - written)
    if short:
        sys.exit(f"FATAL: {len(short)} masks not found in the shard their name maps to, e.g. {short[:3]}")
    print(f"wrote {len(written)} masks to {a.output_dir} ({len(have)} were already there)")


if __name__ == "__main__":
    main()
