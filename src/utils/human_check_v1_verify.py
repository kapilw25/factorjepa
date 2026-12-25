"""Blind and verify the human check v1 rater kit before rating (TODOs rows G7, H1). CPU only, standard library + yaml.

Input: the kit utils/human_label_kit.py build-from-sample writes (<kit>/manifest_private.json, items_public.json,
clips/<h-id>.mp4, sheets/<h-id>.jpg), the drawn sample (sample_v1.json, strata_counts_v1.json) and the dry run of the
same sample on the real masks (dry_run_v1.json), all in overleaf/v6_ICML_2027/release/human_check_v1/.

Why blind: the sample with every item's stratum is public in the GitHub release folder, keyed by h101..h400, so a
page that names its clips h101.mp4 or carries the YouTube link, source video or automatic road-user groups lets a
rater look the label up. The page gets fresh ids instead (configs/human_label_check.yaml page_v1: c001..c300, a
permutation drawn from OS entropy, never from a seed in the repo) and items that carry only the id and the clip path.
The key (page id -> h-id, clip sha256) and a copy of the manifest keyed by page id (what
utils/human_label_check_yesno.py joins the answers on; the h-id moves to "sample_id") stay private: data/ on the
devbox, never HF or GitHub, until every rater is done.

  v0-list  ids, clip keys and source videos of the v0 kit (no strata) -> the release json the box checks against.
  blind    page dir <page>/items_page.json + <page>/clips/<page id>.mp4 (byte copies), the key, the blinded manifest.
           Re-running reuses an existing key, so the page ids never change once drawn.
  verify   every check below; writes the report json, then fails loud (exit 1) listing every failed check.
    ids          kit ids = sample ids; one clip and one contact sheet per id, nothing else; items_public ids match
    membership   each clip is its item's planned clip or the reserve at the recorded slot, the same clip, slot and
                 level as the dry run; stratum, density and city never change; pair stratum, pair count and weight
    strata       (stratum, density) counts = the sample quota; density, stratum and city counts = strata_counts_v1
    source       one item per source video (sample rule), no v0 clip, items sharing a v0 source video counted
                 (must be 0 only when the sample excluded v0 source videos)
    render       width = render.width, bytes on disk = the manifest, under the Artifact file limit, h264, decodable,
                 no container tag beyond page_v1.mp4_tag_keys
    blinding     page ids: one per item, page_v1 format, no clash with sample or v0 ids, not in h-id order; page items
                 exactly {id, clip}; page dir holds only those files; page clips byte-identical to the kit clips;
                 blinded manifest = kit manifest under the key; randomization reported (strata per page-order third,
                 rank correlation of page and h order)

USAGE (WHERE: devbox, repo root; once, writes the v0 list into the release folder):
    /usr/bin/python3 -I src/utils/human_check_v1_verify.py v0-list \\
        --v0-manifest data/human_label_check/kit/manifest_private.json \\
        --out overleaf/v6_ICML_2027/release/human_check_v1/v0_clips.json
USAGE (WHERE: GPU box after build-from-sample, and again on the devbox after the copy):
    python -I src/utils/human_check_v1_verify.py blind --kit-dir data/human_check_v1_local/kit \\
        --config configs/human_label_check.yaml --page-dir data/human_check_v1_local/page \\
        --key data/human_check_v1_local/blind_key_private.json \\
        --blinded-manifest data/human_check_v1_local/manifest_private_blinded.json
    python -I src/utils/human_check_v1_verify.py verify --kit-dir data/human_check_v1_local/kit \\
        --sample overleaf/v6_ICML_2027/release/human_check_v1/sample_v1.json \\
        --dry-run overleaf/v6_ICML_2027/release/human_check_v1/dry_run_v1.json \\
        --strata-counts overleaf/v6_ICML_2027/release/human_check_v1/strata_counts_v1.json \\
        --v0-list overleaf/v6_ICML_2027/release/human_check_v1/v0_clips.json --config configs/human_label_check.yaml \\
        --page-dir data/human_check_v1_local/page --key data/human_check_v1_local/blind_key_private.json \\
        --blinded-manifest data/human_check_v1_local/manifest_private_blinded.json \\
        --report data/human_check_v1_local/verify_v1.json 2>&1 | tee logs/human_check_v1_verify_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import copy
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import yaml


def load(p: Path):
    return json.loads(Path(p).read_text())


def write_json(p: Path, obj) -> None:
    """Atomic write (temp name, then os.replace), so an interrupted run never leaves half a key or manifest."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def kit_paths(kit_dir: Path) -> dict:
    """The kit layout utils/human_label_kit.py writes."""
    k = Path(kit_dir)
    return {"manifest": k / "manifest_private.json", "public": k / "items_public.json", "clips": k / "clips",
            "sheets": k / "sheets"}


def page_item(pid: str) -> dict:
    """The only record a rater-facing page item carries (the v0 page reads clips/<id>.mp4)."""
    return {"id": pid, "clip": f"clips/{pid}.mp4"}


def page_items_path(page_dir: Path) -> Path:
    return Path(page_dir) / "items_page.json"


def ffprobe(p: Path) -> dict:
    """Codec, frame size, frame count and container tags of an mp4 (ffprobe ships with the ffmpeg the render needs)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,width,height,nb_frames:format_tags", "-of", "json", str(p)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {p}: {res.stderr.strip()[-300:]}")
    out = json.loads(res.stdout)
    if len(out["streams"]) != 1:
        raise RuntimeError(f"{p}: {len(out['streams'])} video streams, expected 1")
    return {**out["streams"][0], "tags": out["format"]["tags"]}


# ── v0-list ──────────────────────────────────────────────────────────────────

def cmd_v0_list(a) -> None:
    items = load(a.v0_manifest)["items"]
    keys = [x["clip_key"] for x in items]
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{a.v0_manifest}: a clip is listed twice")
    write_json(a.out, {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "source": str(a.v0_manifest),
                       "what": "every v0 kit item (rated and worked-example pool): ids, clip keys, source videos; "
                               "no strata", "n": len(items), "ids": sorted(x["id"] for x in items),
                       "clip_keys": sorted(keys), "video_ids": sorted({x["video_id"] for x in items})})
    print(f"v0-list: {len(items)} v0 items, {len({x['video_id'] for x in items})} source videos -> {a.out}")


# ── blind ────────────────────────────────────────────────────────────────────

def draw_page_ids(hids: list, prefix: str, digits: int) -> dict:
    """h-id -> page id, a uniform permutation of prefix + 1..n from OS entropy (secrets), so nobody can recompute it."""
    n = len(hids)
    if n >= 10 ** digits:
        raise RuntimeError(f"page_v1.id_digits={digits} cannot number {n} items")
    nums = secrets.SystemRandom().sample(range(1, n + 1), n)
    return {h: f"{prefix}{num:0{digits}d}" for h, num in zip(sorted(hids), nums)}


def cmd_blind(a) -> None:
    pcfg = yaml.safe_load(Path(a.config).read_text())["page_v1"]
    kp = kit_paths(a.kit_dir)
    man = load(kp["manifest"])
    hids = [it["id"] for it in man["items"]]
    if len(set(hids)) != len(hids):
        raise RuntimeError(f"{kp['manifest']}: an item id is listed twice")
    if Path(a.key).exists():
        key = load(a.key)
        if set(key["page_id_of"]) != set(hids):
            raise RuntimeError(f"{a.key} exists but covers other items than {kp['manifest']}; it is never redrawn "
                               f"silently: move it to a legacy/ dir only if this kit really replaces the old one")
        pof = key["page_id_of"]
        print(f"blind: reusing the key in {a.key} ({len(pof)} page ids)")
    else:
        pof = draw_page_ids(hids, pcfg["id_prefix"], int(pcfg["id_digits"]))
        key = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "kit_manifest": str(kp["manifest"]),
               "method": "secrets.SystemRandom().sample permutation (OS entropy, no seed)", "page_id_of": pof,
               "sha256": {}}
        write_json(a.key, key)   # first, so a crash below re-runs with the same page ids
        print(f"blind: drew {len(pof)} page ids -> {a.key}")
    clips_out = Path(a.page_dir) / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    wanted = {f"{pid}.mp4" for pid in pof.values()}
    wanted |= {f"{w}.part" for w in wanted}   # a copy cut short by a crash is overwritten below
    stray = sorted(p.name for p in clips_out.iterdir() if p.name not in wanted)
    if stray:
        raise RuntimeError(f"{clips_out} holds files that are not page clips of this key: {stray[:5]}")
    shas = {}
    for h, pid in sorted(pof.items(), key=lambda x: x[1]):
        src, dst = kp["clips"] / f"{h}.mp4", clips_out / f"{pid}.mp4"
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        shas[pid] = sha256(dst)
    old = key["sha256"]
    if old and old != shas:
        changed = sorted(p for p in shas if old.get(p) != shas[p])
        if a.redraw_note is None:
            raise RuntimeError(f"kit clips changed since the key was written ({len(changed)} page clips, e.g. "
                               f"{changed[:3]}): rate only one version of a clip (a redraw before any rating: "
                               f"--redraw-note)")
        # a redraw before any rating (human_label_kit.py rerender): same items and page ids, new overlay; the old
        # checksums stay in the key so answers can always be matched to the clip version that was rated
        key.setdefault("superseded_sha256", []).append({
            "replaced": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "note": a.redraw_note,
            "kit_manifest": str(kp["manifest"]), "n_changed": len(changed), "sha256": old})
        print(f"blind: {len(changed)} page clips redrawn ({a.redraw_note}); old checksums kept in the key")
    key["sha256"] = shas
    write_json(a.key, key)
    write_json(page_items_path(a.page_dir), [page_item(pid) for pid in sorted(pof.values())])
    blinded = copy.deepcopy(man)
    blinded["items"] = sorted(({"id": pof[it["id"]], "sample_id": it["id"], **{k: v for k, v in it.items()
                                                                                 if k != "id"}}
                               for it in man["items"]), key=lambda x: x["id"])
    blinded["blinding"] = {"key": str(a.key), "page_dir": str(a.page_dir), "id_prefix": pcfg["id_prefix"],
                           "n_items": len(pof), "note": "id = page id the answers carry; sample_id = h-id of sample_v1"}
    write_json(a.blinded_manifest, blinded)
    print(f"blind: {len(pof)} page clips -> {clips_out}; page items -> {page_items_path(a.page_dir)}; "
          f"blinded manifest -> {a.blinded_manifest}")


# ── verify ───────────────────────────────────────────────────────────────────

def spearman_of_permutation(x: list, y: list) -> float:
    """Rank correlation of two orderings of the same n distinct items (no ties)."""
    n = len(x)
    rx = {v: i for i, v in enumerate(sorted(x))}
    ry = {v: i for i, v in enumerate(sorted(y))}
    d2 = sum((rx[a] - ry[b]) ** 2 for a, b in zip(x, y))
    return 1 - 6 * d2 / (n * (n * n - 1))


def verify_kit(a, cfg: dict, bad: list) -> dict:
    """Checks ids, membership, strata, source and render. Returns the report fields; failures go to bad."""
    rcfg, pcfg = cfg["render"], cfg["page_v1"]
    kp = kit_paths(a.kit_dir)
    man, pub = load(kp["manifest"]), load(kp["public"])
    sample, dry, counts, v0 = load(a.sample), load(a.dry_run), load(a.strata_counts), load(a.v0_list)
    hc = sample["config"]["human_check_v1"]
    items = man["items"]
    by_id = {it["id"]: it for it in items}
    s_items = {it["id"]: it for it in sample["items"]}

    def check(cond: bool, msg: str) -> None:
        if not cond:
            bad.append(msg)

    # ids
    check(len(by_id) == len(items), "ids: the kit manifest lists an id twice")
    check(set(by_id) == set(s_items), f"ids: kit != sample; missing {sorted(set(s_items) - set(by_id))[:5]}, "
                                      f"extra {sorted(set(by_id) - set(s_items))[:5]}")
    check(sorted(x["id"] for x in pub) == sorted(by_id), "ids: items_public.json ids != manifest ids")
    for what, ext in (("clips", ".mp4"), ("sheets", ".jpg")):
        names = {p.name for p in kp[what].iterdir()}
        check(names == {f"{h}{ext}" for h in by_id},
              f"ids: {kp[what]} != one {ext} per item; missing {sorted({f'{h}{ext}' for h in by_id} - names)[:3]}, "
              f"extra {sorted(names - {f'{h}{ext}' for h in by_id})[:3]}")
    check(man["selection"]["items_dropped"] == dry["summary"]["items_dropped"],
          f"ids: dropped {man['selection']['items_dropped']} != dry run {dry['summary']['items_dropped']}")

    # membership. G7, Dec 7 2026: a dry-run choice whose clip has masks but no video in the corpus shards (the cut's
    # manifest 'missing' list) gives way to the next reserve on the box; only such items may differ from the dry run,
    # and the expected level counts move with them.
    no_video = set(load(a.shards_manifest)["missing"])
    expect_levels = Counter(dry["summary"]["final_by_level"])
    for h in sorted(set(by_id) & set(s_items)):
        it, planned, sel = by_id[h], s_items[h], by_id[h]["selection"]
        slot, res = sel["slot"], sample["reserves"][h]
        if not 0 <= slot <= len(res):
            bad.append(f"membership: {h} slot {slot} outside 0..{len(res)}")
            continue
        want = planned["clip_key"] if slot == 0 else res[slot - 1]["clip_key"]
        check(it["clip_key"] == want, f"membership: {h} clip {it['clip_key']} is not its slot-{slot} clip {want}")
        check(sel["planned_clip_key"] == planned["clip_key"], f"membership: {h} planned clip differs from the sample")
        dc = dry["choice"].get(h)
        if dc is not None and dc["clip_key"] in no_video:
            check(slot > dc["slot"] and it["clip_key"] not in no_video,
                  f"membership: {h} dry-run clip {dc['clip_key']} has no video, but the kit chose slot {slot} "
                  f"{it['clip_key']} (must be a later slot with video)")
            expect_levels[dc["level"]] -= 1
            expect_levels[sel["level"]] += 1
        else:
            check(dc is not None and (dc["slot"], dc["level"], dc["clip_key"]) == (slot, sel["level"], it["clip_key"]),
                  f"membership: {h} chose slot {slot} {it['clip_key']}, the dry run chose {dc}")
        check(it["clip_key"].split("/")[-2] == it["video_id"],
              f"membership: {h} video {it['video_id']} is not the source dir of {it['clip_key']}")
        for f in ("stratum", "density", "city_unit"):
            check(it[f] == planned[f], f"strata: {h} {f} {it[f]!r} != sample {planned[f]!r}")
        check(it["pair"]["stratum"] == it["stratum"], f"membership: {h} pair stratum != item stratum")
        check(it["n_stratum_pairs_in_clip"] >= 1, f"membership: {h} has no pair of its stratum")
        check(it["weight"] == it["clip_weight"] * it["n_stratum_pairs_in_clip"], f"membership: {h} weight mismatch")
    by_level = dict(sorted(Counter(it["selection"]["level"] for it in items).items()))
    expect = dict(sorted((k, v) for k, v in expect_levels.items() if v))
    check(by_level == expect, f"membership: levels {by_level} != dry run {dry['summary']['final_by_level']} "
                              f"moved by the no-video swaps {expect}")

    # strata
    sd = Counter((it["stratum"], it["density"]) for it in items)
    for s, by_d in hc["quota"].items():
        for d, q in by_d.items():
            check(sd[(s, d)] == q, f"strata: {s}|{d} has {sd[(s, d)]} items, quota {q}")
    marg = {f: dict(sorted(Counter(it[k] for it in items).items()))
            for f, k in (("by_stratum", "stratum"), ("by_density", "density"), ("by_city", "city_unit"),
                         ("by_mode", "mode"))}
    for f in ("by_stratum", "by_density", "by_city"):
        check(marg[f] == counts[f], f"strata: {f} {marg[f]} != strata_counts {counts[f]}")

    # source
    vids = Counter(it["video_id"] for it in items)
    dup = sorted(v for v, n in vids.items() if n > 1)
    if hc["one_item_per_source_video"]:
        check(not dup, f"source: {len(dup)} source videos carry more than one item, e.g. {dup[:3]}")
    check(len({it["clip_key"] for it in items}) == len(items), "source: a clip serves two items")
    v0_clip = sorted({it["clip_key"] for it in items} & set(v0["clip_keys"]))
    check(not v0_clip, f"source: {len(v0_clip)} v0 clips in the kit, e.g. {v0_clip[:3]}")
    v0_vid = sorted(h for h, it in by_id.items() if it["video_id"] in set(v0["video_ids"]))
    if hc["exclude_v0_source_videos"]:
        check(not v0_vid, f"source: {len(v0_vid)} items share a v0 source video, the sample excluded them")

    # render
    sizes = {}
    for h, it in sorted(by_id.items()):
        p, fa = kp["clips"] / f"{h}.mp4", it["render"]
        if not p.exists():
            continue   # already reported under ids
        sizes[h] = p.stat().st_size
        check(fa["size_px"][0] == rcfg["width"], f"render: {h} width {fa['size_px'][0]} != render.width")
        check(sizes[h] == fa["mp4_bytes"], f"render: {h} is {sizes[h]} bytes, the manifest says {fa['mp4_bytes']}")
        check(sizes[h] <= pcfg["max_clip_bytes"], f"render: {h} is {sizes[h]} bytes, over the Artifact file limit")
        pr = ffprobe(p)
        check(pr["codec_name"] == pcfg["codec"], f"render: {h} codec {pr['codec_name']} != {pcfg['codec']}")
        check([pr["width"], pr["height"]] == list(fa["size_px"]), f"render: {h} frame {pr['width']}x{pr['height']} "
                                                                   f"!= manifest {fa['size_px']}")
        check(int(pr["nb_frames"]) > 0, f"render: {h} has no frame")
        extra = sorted(set(pr["tags"]) - set(pcfg["mp4_tag_keys"]))
        check(not extra, f"render: {h} carries container tags {extra}")
    return {"n_items": len(items), "by_stratum_density": {f"{s}|{d}": n for (s, d), n in sorted(sd.items())},
            **marg, "n_cities": len(marg["by_city"]), "by_level": by_level, "source_videos": len(vids),
            "v0_clip_overlap": len(v0_clip), "items_sharing_a_v0_source_video": len(v0_vid),
            "exclude_v0_source_videos": hc["exclude_v0_source_videos"],
            "mp4_total_bytes": sum(sizes.values()), "mp4_max_bytes": max(sizes.values()) if sizes else None,
            "sample_ids": sorted(s_items), "v0_ids": v0["ids"]}


def verify_blinding(a, cfg: dict, facts: dict, bad: list) -> dict:
    pcfg = cfg["page_v1"]
    kp = kit_paths(a.kit_dir)
    man, key = load(kp["manifest"]), load(a.key)
    by_id = {it["id"]: it for it in man["items"]}
    pof = key["page_id_of"]
    pids = list(pof.values())
    prefix, digits = pcfg["id_prefix"], int(pcfg["id_digits"])

    def check(cond: bool, msg: str) -> None:
        if not cond:
            bad.append(msg)

    check(set(pof) == set(by_id), "blinding: the key does not cover exactly the kit items")
    check(len(set(pids)) == len(pids), "blinding: two items share a page id")
    check(all(p.startswith(prefix) and len(p) == len(prefix) + digits and p[len(prefix):].isdigit() for p in pids),
          f"blinding: a page id is not {prefix} + {digits} digits")
    clash = sorted(set(pids) & (set(facts["sample_ids"]) | set(facts["v0_ids"])))
    check(not clash, f"blinding: page ids equal sample or v0 ids: {clash[:3]}")
    by_h = [pof[h] for h in sorted(pof)]
    check(by_h != sorted(pids), "blinding: page ids follow the h-id order")
    page_items = load(page_items_path(a.page_dir))
    check(page_items == [page_item(p) for p in sorted(pids)],
          "blinding: items_page.json is not exactly one {id, clip} record per page id in page-id order")
    files = {str(p.relative_to(a.page_dir)) for p in Path(a.page_dir).rglob("*") if p.is_file()}
    want = {page_items_path(a.page_dir).name} | {page_item(p)["clip"] for p in pids}
    check(files == want, f"blinding: page dir extra {sorted(files - want)[:3]}, missing {sorted(want - files)[:3]}")
    for h, pid in sorted(pof.items()):
        pp, kc = Path(a.page_dir) / page_item(pid)["clip"], kp["clips"] / f"{h}.mp4"
        if pp.exists() and kc.exists():
            s = sha256(pp)
            check(s == sha256(kc) == key["sha256"].get(pid), f"blinding: page clip {pid} != kit clip {h} or key sha")
    bm = load(a.blinded_manifest)
    check({x["sample_id"]: x["id"] for x in bm["items"]} == pof, "blinding: blinded manifest ids != the key")
    for x in bm["items"]:
        orig = by_id.get(x["sample_id"])
        rest = {k: v for k, v in x.items() if k not in ("id", "sample_id")}
        check(orig is not None and rest == {k: v for k, v in orig.items() if k != "id"},
              f"blinding: blinded manifest record {x['id']} differs from kit item {x['sample_id']}")
    # randomization, reported: stratum mix per third of the page order, rank correlation of page and h order
    order = sorted(pof, key=lambda h: pof[h])
    n = len(order)
    thirds = {}
    for t in range(3):
        part = order[t * n // 3:(t + 1) * n // 3]
        thirds[f"third_{t + 1}"] = dict(sorted(Counter(by_id[h]["stratum"] for h in part if h in by_id).items()))
    return {"n_page_ids": len(pids), "id_range": [min(pids), max(pids)] if pids else None,
            "strata_by_page_third": thirds, "rank_corr_page_vs_h_order": round(spearman_of_permutation(
                sorted(pof), [pof[h] for h in sorted(pof)]), 3) if n > 1 else None}


def cmd_verify(a) -> None:
    cfg = yaml.safe_load(Path(a.config).read_text())
    bad = []
    facts = verify_kit(a, cfg, bad)
    page = verify_blinding(a, cfg, facts, bad)
    rep = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pass": not bad, "failures": bad,
           "kit_dir": str(a.kit_dir), "page_dir": str(a.page_dir),
           **{k: v for k, v in facts.items() if k not in ("sample_ids", "v0_ids")}, "page": page}
    write_json(a.report, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, indent=1))
    if bad:
        print(f"verify: {len(bad)} FAILED checks:", file=sys.stderr)
        for b in bad:
            print(f"  FAIL {b}", file=sys.stderr)
        sys.exit(f"FATAL: human check v1 kit failed {len(bad)} checks (report {a.report}); do not publish it")
    print(f"verify: PASS, {rep['n_items']} items, {rep['n_cities']} cities, density {rep['by_density']}, "
          f"{rep['source_videos']} source videos, 0 v0 clips, {rep['items_sharing_a_v0_source_video']} items share a "
          f"v0 source video; page ids {page['id_range']} -> {a.report}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("v0-list")
    v.add_argument("--v0-manifest", type=Path, required=True, help="v0 kit manifest_private.json")
    v.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("blind")
    c = sub.add_parser("verify")
    for p in (b, c):
        p.add_argument("--kit-dir", type=Path, required=True, help="human_label_kit.py build-from-sample --out-dir")
        p.add_argument("--config", type=Path, required=True, help="configs/human_label_check.yaml")
        p.add_argument("--page-dir", type=Path, required=True, help="rater-facing page files (items_page.json, clips/)")
        p.add_argument("--key", type=Path, required=True, help="private key json: page id -> h-id, clip sha256")
        p.add_argument("--blinded-manifest", type=Path, required=True, help="private manifest keyed by page id")
    b.add_argument("--redraw-note", help="opt-in: the kit clips were redrawn before any rating (human_label_kit.py "
                                         "rerender); allows new checksums under the same page ids and keeps the old "
                                         "ones in the key. Never after answers exist")
    c.add_argument("--sample", type=Path, required=True, help="sample_v1.json")
    c.add_argument("--dry-run", type=Path, required=True, help="dry_run_v1.json of the same sample")
    c.add_argument("--shards-manifest", type=Path, required=True,
                   help="manifest.json of hf_shard_subset.py; its 'missing' clips may give way to later reserves")
    c.add_argument("--strata-counts", type=Path, required=True, help="strata_counts_v1.json of the same sample")
    c.add_argument("--v0-list", type=Path, required=True, help="v0-list output")
    c.add_argument("--report", type=Path, required=True, help="verify report json")
    a = ap.parse_args()
    {"v0-list": cmd_v0_list, "blind": cmd_blind, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
