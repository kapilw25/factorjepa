"""CPU tests for src/utils/human_check_v1_verify.py (TODOs G7: blind and verify the human check v1 kit before rating).

A kit is built from the REAL release files (overleaf/v6_ICML_2027/release/human_check_v1: sample_v1.json, the dry run's
choice per item, strata_counts_v1.json, v0_clips.json) the way utils/human_label_kit.py build-from-sample records it:
each item takes the dry run's clip (planned or the reserve at its slot) with that clip's fields. The clips are one tiny
ffmpeg test-pattern mp4 (320 px, libx264, +faststart, as render_item writes) copied per item, so the render facts and
the ffprobe checks are real; no mask, no corpus video. Then: blind -> verify must PASS with the sample's own counts,
and each tampered kit (source video twice, a v0 clip, a city swap, a missing clip, a container tag, a leaked field or a
stray file on the page, a blinded manifest that disagrees with the key) must fail with its check named.

Needs ffmpeg + ffprobe on PATH and yaml; standard library otherwise. Runs without pytest (same collector as
tests/test_contssl.py).

USAGE (repo root):
    set -o pipefail; /root/hfvenv/bin/python -I tests/test_human_check_v1_verify.py 2>&1 | tee logs/test_human_check_v1_verify_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REL = REPO / "overleaf/v6_ICML_2027/release/human_check_v1"
CONFIG = REPO / "configs/human_label_check.yaml"
_spec = importlib.util.spec_from_file_location("hcv", REPO / "src/utils/human_check_v1_verify.py")
hcv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hcv)

SAMPLE = json.loads((REL / "sample_v1.json").read_text())
DRY = json.loads((REL / "dry_run_v1.json").read_text())
COUNTS = json.loads((REL / "strata_counts_v1.json").read_text())
V0 = json.loads((REL / "v0_clips.json").read_text())
_TMP = Path(tempfile.mkdtemp(prefix="hcv_test_"))
_CLIP = _TMP / "pattern.mp4"


def _make_clip(path: Path, extra: list) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=15:duration=1",
           "-an", "-c:v", "libx264", "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", *extra, str(path)]
    subprocess.run(cmd, check=True)


_make_clip(_CLIP, [])


def build_kit(root: Path) -> Path:
    """The kit build-from-sample would write for the dry run's choices (records only, pattern clips)."""
    kit = root / "kit"
    (kit / "clips").mkdir(parents=True)
    (kit / "sheets").mkdir()
    size = _CLIP.stat().st_size
    items, public = [], []
    for it in SAMPLE["items"]:
        h, ch = it["id"], DRY["choice"][it["id"]]
        rec = {k: v for k, v in it.items() if k != "youtube_t_sec"}
        if ch["slot"]:
            r = SAMPLE["reserves"][h][ch["slot"] - 1]
            rec.update({k: r[k] for k in ("clip_key", "video_id", "mode", "density", "scene", "n_agents",
                                          "n_interactions", "clip_offset_in_source_sec")})
        n_pairs = 2
        rec.update({"n_stratum_pairs_in_clip": n_pairs, "weight": rec["clip_weight"] * n_pairs,
                    "pair": {"a": "0", "b": "1", "stratum": it["stratum"], "shared": [0, 1, 2, 3]},
                    "selection": {"slot": ch["slot"], "level": ch["level"], "planned_clip_key": it["clip_key"],
                                  "rejected": []},
                    "render": {"id": h, "size_px": [320, 180], "mp4_bytes": size, "clip_window_sec": [0.0, 1.0]},
                    "youtube_t_sec": 0})
        items.append(rec)
        public.append({"id": h, "clip": f"clips/{h}.mp4", "youtube": "x", "auto_groups": [], "red_group": "person",
                       "blue_group": "car", "example": False})
        shutil.copyfile(_CLIP, kit / "clips" / f"{h}.mp4")
        (kit / "sheets" / f"{h}.jpg").write_bytes(b"jpg")
    sel = {"items_planned": len(items), "items_final": len(items), "items_dropped": [],
           "final_by_level": DRY["summary"]["final_by_level"]}
    (kit / "manifest_private.json").write_text(json.dumps({"items": items, "selection": sel}))
    (kit / "items_public.json").write_text(json.dumps(public))
    return kit


def ns(root: Path, kit: Path) -> argparse.Namespace:
    shards_manifest = root / "shards_manifest.json"
    if not shards_manifest.exists():
        shards_manifest.write_text(json.dumps({"missing": []}))
    return argparse.Namespace(kit_dir=kit, config=CONFIG, page_dir=root / "page", key=root / "key.json",
                              blinded_manifest=root / "blinded.json", sample=REL / "sample_v1.json",
                              dry_run=REL / "dry_run_v1.json", shards_manifest=shards_manifest,
                              strata_counts=REL / "strata_counts_v1.json",
                              v0_list=REL / "v0_clips.json", report=root / "verify.json")


def fresh(tag: str) -> tuple:
    root = _TMP / tag
    root.mkdir()
    kit = build_kit(root)
    return root, kit, ns(root, kit)


def verify_failures(a) -> list:
    """Run verify; return its failure list (empty on PASS). A FAIL must exit through SystemExit."""
    try:
        hcv.cmd_verify(a)
    except SystemExit as e:
        assert "FATAL" in str(e), e
        rep = json.loads(Path(a.report).read_text())
        assert not rep["pass"] and rep["failures"]
        return rep["failures"]
    rep = json.loads(Path(a.report).read_text())
    assert rep["pass"] and not rep["failures"]
    return []


def _edit_manifest(kit: Path, fn) -> None:
    p = kit / "manifest_private.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m))


# ── tests ────────────────────────────────────────────────────────────────────

def test_real_sample_kit_blinds_and_passes():
    root, kit, a = fresh("pass")
    hcv.cmd_blind(a)
    assert verify_failures(a) == []
    rep = json.loads(a.report.read_text())
    assert rep["n_items"] == 300 and rep["n_cities"] == 22 == len(COUNTS["by_city"])
    assert rep["by_density"] == COUNTS["by_density"] == {"high": 102, "low": 99, "med": 99}
    assert rep["by_stratum"] == COUNTS["by_stratum"]
    assert rep["source_videos"] == 300 and rep["v0_clip_overlap"] == 0
    chosen_videos = {(SAMPLE["reserves"][h][c["slot"] - 1]["video_id"] if c["slot"] else
                      next(i["video_id"] for i in SAMPLE["items"] if i["id"] == h)) for h, c in DRY["choice"].items()}
    assert rep["items_sharing_a_v0_source_video"] == len(chosen_videos & set(V0["video_ids"]))
    assert rep["by_level"] == DRY["summary"]["final_by_level"]
    page = json.loads((a.page_dir / "items_page.json").read_text())
    assert all(set(x) == {"id", "clip"} for x in page) and len(page) == 300
    assert page[0]["id"] == "c001" and page[-1]["id"] == "c300"


def test_blind_reuses_key_and_ids_are_not_h_order():
    root, kit, a = fresh("rerun")
    hcv.cmd_blind(a)
    k1 = json.loads(a.key.read_text())["page_id_of"]
    hcv.cmd_blind(a)
    k2 = json.loads(a.key.read_text())["page_id_of"]
    assert k1 == k2
    assert [k1[h] for h in sorted(k1)] != sorted(k1.values())
    bm = json.loads(a.blinded_manifest.read_text())
    assert {x["sample_id"]: x["id"] for x in bm["items"]} == k1


def test_source_video_twice_fails():
    root, kit, a = fresh("dupvideo")

    def two_on_one_video(m):
        m["items"][1]["video_id"] = m["items"][0]["video_id"]
    _edit_manifest(kit, two_on_one_video)
    hcv.cmd_blind(a)
    bad = verify_failures(a)
    assert any(b.startswith("source: 1 source videos carry more than one item") for b in bad), bad


def test_v0_clip_fails():
    root, kit, a = fresh("v0clip")
    v0_key = V0["clip_keys"][0]

    def put_v0_clip(m):
        m["items"][0]["clip_key"] = v0_key
    _edit_manifest(kit, put_v0_clip)
    hcv.cmd_blind(a)
    bad = verify_failures(a)
    assert any(b.startswith("source: 1 v0 clips in the kit") for b in bad), bad
    assert any(b.startswith("membership:") for b in bad), bad


def test_city_swap_fails():
    root, kit, a = fresh("city")

    def swap(m):
        m["items"][0]["city_unit"] = "goa" if m["items"][0]["city_unit"] != "goa" else "pune"
    _edit_manifest(kit, swap)
    hcv.cmd_blind(a)
    bad = verify_failures(a)
    assert any(b.startswith("strata: by_city") for b in bad), bad


def test_missing_clip_fails():
    root, kit, a = fresh("missing")
    hcv.cmd_blind(a)
    (kit / "clips" / "h101.mp4").unlink()
    bad = verify_failures(a)
    assert any(b.startswith("ids:") and "h101.mp4" in b for b in bad), bad


def test_container_tag_fails():
    root, kit, a = fresh("tag")
    p = kit / "clips" / "h101.mp4"
    _make_clip(p, ["-metadata", "title=candidate"])

    def fix_bytes(m):
        next(x for x in m["items"] if x["id"] == "h101")["render"]["mp4_bytes"] = p.stat().st_size
    _edit_manifest(kit, fix_bytes)
    hcv.cmd_blind(a)
    bad = verify_failures(a)
    assert any(b.startswith("render: h101 carries container tags ['title']") for b in bad), bad


def test_leaked_field_and_stray_file_fail():
    root, kit, a = fresh("leak")
    hcv.cmd_blind(a)
    p = a.page_dir / "items_page.json"
    page = json.loads(p.read_text())
    page[0]["stratum"] = "candidate"
    p.write_text(json.dumps(page))
    shutil.copyfile(kit / "manifest_private.json", a.page_dir / "manifest_private.json")
    bad = verify_failures(a)
    assert any(b.startswith("blinding: items_page.json") for b in bad), bad
    assert any(b.startswith("blinding: page dir extra ['manifest_private.json']") for b in bad), bad


def test_blinded_manifest_tamper_fails():
    root, kit, a = fresh("tamper")
    hcv.cmd_blind(a)
    bm = json.loads(a.blinded_manifest.read_text())
    bm["items"][0]["stratum"] = "far_negative" if bm["items"][0]["stratum"] != "far_negative" else "candidate"
    a.blinded_manifest.write_text(json.dumps(bm))
    bad = verify_failures(a)
    assert any(b.startswith("blinding: blinded manifest record") for b in bad), bad


def test_strata_of_real_dry_run_match_counts():
    """The dry run's final choice alone already meets the quota (no rendering needed to know H1 is fillable)."""
    sd = Counter((i["stratum"], i["density"]) for i in SAMPLE["items"] if i["id"] in DRY["choice"])
    quota = SAMPLE["config"]["human_check_v1"]["quota"]
    assert all(sd[(s, d)] == q for s, by_d in quota.items() for d, q in by_d.items())


# ── collector ─────────────────────────────────────────────────────────────

def _collect():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    results = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for name, fn in _collect():
        try:
            fn()
            results["PASS"] += 1
            print(f"PASS  {name}")
        except AssertionError:
            results["FAIL"] += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        except Exception:
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    shutil.rmtree(_TMP)
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
