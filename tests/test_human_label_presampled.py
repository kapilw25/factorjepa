"""CPU tests for the human check v1 render prep (plan row N20): human_label_kit.py build-from-sample, its CPU
half src/utils/human_label_presampled.py (reserve rule, pair draw, v0 fields), the shared record builders, the
sampler's count-bin helpers and the mask-shard mapping of src/utils/hf_mask_subset.py.

No video and no real mask is read. A synthetic sample (5 items, reserves of every level) runs end to end through
the kit's own CPU path on tiny synthetic m10 npz files (only the json fields scan_clip reads), a synthetic m00d
shard tar (sidecars + placeholder mp4 bytes), a synthetic clips.csv, strata csv and count-bin json: scan ->
reserve rule -> pair draw -> fields -> records. Rendering (PyAV + OpenCV + ffmpeg) is the v0 code path, unchanged,
and is NOT run here. The record builders are checked byte for byte against item h001 of the v0 kit
(data/human_label_check/kit/manifest_private.json and the v0 rating page), and a v1 manifest is scored by
src/utils/human_label_check_yesno.py (the v1 scorer) on synthetic answers.

PyAV / OpenCV are stubbed (import-only) when absent, so human_label_kit imports on the CPU devbox.
Runs without pytest (same collector as tests/test_contssl.py).

USAGE (repo root, any venv with numpy + yaml):
    set -o pipefail; python -u tests/test_human_label_presampled.py 2>&1 | tee logs/test_human_label_presampled_$(date +%Y%m%d_%H%M%S).log
"""
import copy
import csv
import importlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import traceback
import types
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

for _mod in ("av", "cv2"):    # import-only stubs: rendering is never called in these tests
    if _mod not in sys.modules and importlib.util.find_spec(_mod) is None:
        sys.modules[_mod] = types.ModuleType(_mod)

kit = importlib.import_module("utils.human_label_kit")
from utils import human_label_presampled as hp  # noqa: E402
from utils.hf_mask_subset import assign_to_shards, mask_name  # noqa: E402
from utils.human_check_v1_sample import count_bin, load_count_bins  # noqa: E402

MCFG = {"max_distance_frame_fraction": 0.2, "min_overlap_frames": 4}
NEAR_FACTOR = 2.0
MIN_WIDTH = 320
SEED = 42
EDGES, BINS = [7.0, 34.0], ["Q1", "Q2", "Q3"]

# v0 kit item h001 (data/human_label_check/kit/manifest_private.json) and its row on the v0 rating page
V0_H001 = json.loads("""{"clip_key": "tier2/visakhapatnam/walking/v1YIc8t2rbA/v1YIc8t2rbA-031.mp4",
 "stratum": "candidate", "density": "med", "scene": "ghat", "city": "visakhapatnam", "tour_type": "walking",
 "video_id": "v1YIc8t2rbA", "n_stratum_pairs_in_clip": 7, "weight": 753.1999999999999, "cell_items": 20,
 "cell_eligible_clips": 2152, "id": "h001", "pair": {"a": "0", "b": "2", "stratum": "candidate",
 "shared": [0, 1, 2, 3], "min_dist_frac": 0.00861847252083962, "cat_a": "motorcycle", "cat_b": "motorcycle"},
 "render": {"id": "h001", "auto_groups": ["motorcycle_scooter", "person"], "red_cat": "motorcycle",
 "blue_cat": "motorcycle", "red_group": "motorcycle_scooter", "blue_group": "motorcycle_scooter",
 "n_other_boxes": 5, "clip_window_sec": [0.0, 3.67], "detection_window_sec": [0.0, 1.67], "fps_source": 30.0,
 "pair_mean_iou": 0.5964091808028594, "mp4_bytes": 49283, "size_px": [320, 180]},
 "youtube_t_sec": 276, "clip_offset_in_source_sec": 276.63}""")
V0_H001_PAGE = {"id": "h001", "youtube": "https://www.youtube.com/watch?v=v1YIc8t2rbA&t=276s",
                "auto_groups": ["motorcycle_scooter", "person"], "red_group": "motorcycle_scooter",
                "blue_group": "motorcycle_scooter"}
V0_PUBLIC_KEYS = ["id", "clip", "youtube", "auto_groups", "red_group", "blue_group", "example"]


# ── synthetic world ───────────────────────────────────────────────────────

def _key(video: str, idx: int, mode: str = "walking") -> str:
    return f"tier1/citya/{mode}/{video}/{video}-{idx:03d}.mp4"


# clip -> (frame width, pair layout); layouts: cand1 / cand3 = 2 / 3 road users close and mined,
# near1 = two users between d_max and 2 d_max apart, far1 = two users more than 2 d_max apart
CLIPS = {
    _key("VA1", 0): (400, "cand1"),
    _key("VA2", 0): (400, "far1"),             # h102 planned near_negative: no near pair
    _key("VA1", 1): (400, "near1"),            # h102 r1: video VA1 carries h101
    _key("VA6", 0): (300, "near1"),            # h102 r2: narrower than the render width
    _key("VA2", 5): (400, "near1"),            # h102 r3 (same video): taken
    _key("VA3", 0): (300, "far1"),             # h103 planned: narrow
    _key("VA4", 0, "drive"): (400, "far1"),    # h103 r1 (other mode): taken, moves to the drive sub-stratum
    _key("VA5", 0): (400, "near1"),            # h104 planned far_negative: no far pair
    _key("VA4", 1, "drive"): (400, "far1"),    # h104 r1: video VA4 now carries h103 -> h104 dropped
    _key("VA7", 0): (400, "cand3"),            # h105 planned: 3 candidate pairs
}
ELIGIBLE = {("candidate", "low", "citya", "walking"): 50, ("near_negative", "med", "citya", "walking"): 40,
            ("far_negative", "high", "citya", "walking"): 30, ("far_negative", "high", "citya", "drive"): 12}
CELLS = {"candidate": {"low": {"clips": 500, "items": 2}}, "near_negative": {"med": {"clips": 400, "items": 1}},
         "far_negative": {"high": {"clips": 300, "items": 2}}}
N_AGENTS = {_key("VA1", 0): 5, _key("VA2", 0): 20, _key("VA3", 0): 40, _key("VA5", 0): 8, _key("VA7", 0): 34,
            _key("VA1", 1): 3, _key("VA6", 0): 9, _key("VA2", 5): 35, _key("VA4", 0, "drive"): 7,
            _key("VA4", 1, "drive"): 50}


def _video(k: str) -> str:
    return k.split("/")[3]


def _mode(k: str) -> str:
    return k.split("/")[2]


def _item(iid, k, stratum, density, sub_items):
    sub = (stratum, density, "citya", _mode(k))
    return {"clip_key": k, "video_id": _video(k), "city_unit": "citya", "mode": _mode(k), "group": "tier1",
            "density": density, "scene": "market", "city": "citya", "tour_type": _mode(k),
            "n_agents": N_AGENTS[k], "n_interactions": 4, "count_bin": count_bin(np.asarray(EDGES), BINS, N_AGENTS[k]),
            "clip_offset_in_source_sec": 100.25, "stratum": stratum, "substratum": "|".join(sub),
            "substratum_items": sub_items, "substratum_eligible_clips": ELIGIBLE[sub],
            "clip_weight": ELIGIBLE[sub] / sub_items, "cell_items": CELLS[stratum][density]["items"],
            "cell_eligible_clips": CELLS[stratum][density]["clips"], "id": iid, "youtube_t_sec": 100}


def _reserve(k, level, density):
    return {"clip_key": k, "video_id": _video(k), "level": level, "mode": _mode(k),
            "clip_offset_in_source_sec": 200.5, "density": density, "scene": "transit",
            "n_agents": N_AGENTS[k], "n_interactions": 2}


def make_sample() -> dict:
    items = [_item("h101", _key("VA1", 0), "candidate", "low", 2),
             _item("h102", _key("VA2", 0), "near_negative", "med", 1),
             _item("h103", _key("VA3", 0), "far_negative", "high", 2),
             _item("h104", _key("VA5", 0), "far_negative", "high", 2),
             _item("h105", _key("VA7", 0), "candidate", "low", 2)]
    reserves = {
        "h101": [], "h105": [],
        "h102": [_reserve(_key("VA1", 1), "substratum_new_video", "med"),
                 _reserve(_key("VA6", 0), "substratum_new_video", "med"),
                 _reserve(_key("VA2", 5), "same_video", "med")],
        "h103": [_reserve(_key("VA4", 0, "drive"), "city_other_mode_new_video", "high")],
        "h104": [_reserve(_key("VA4", 1, "drive"), "city_other_mode_new_video", "high")]}
    return {"created": "2026-12-04 02:52:45 UTC", "seed": SEED,
            "config": {"human_check_v1": {"count_measure": "n_agents", "candidate_field": "n_interactions",
                                          "one_item_per_source_video": True},
                       "sections": {"site_city": {}, "monument_mode": "monument"}},
            "inputs": {}, "pending_on_box": {},
            "population": {"cells": copy.deepcopy(CELLS), "n_clips_scanned": 1000, "n_clips_eligible": 900},
            "items": items, "reserves": reserves}


def _layout(name: str, width: int) -> tuple:
    """(centroids {oid: {t: [y, x]}}, categories, mined pairs) for 6 shared sampled frames."""
    d_max = MCFG["max_distance_frame_fraction"] * width
    xs = {"cand1": [10.0, 10.0 + 0.1 * d_max], "cand3": [10.0, 10.0 + 0.1 * d_max, 10.0 + 0.2 * d_max],
          "near1": [10.0, 10.0 + 1.5 * d_max], "far1": [10.0, 10.0 + 3.0 * d_max]}[name]
    cen = {str(i): {str(t): [50.0, x] for t in range(6)} for i, x in enumerate(xs)}
    cats = {str(i): "person" for i in range(len(xs))}
    mined = ([{"obj_a": str(i), "obj_b": str(j)} for i in range(len(xs)) for j in range(i + 1, len(xs))]
             if name.startswith("cand") else [])
    return cen, cats, mined


def write_world(root: Path, sample: dict) -> dict:
    """Synthetic masks dir, shard dir, clips.csv, strata csv and count-bin json for `sample`."""
    masks, shards = root / "masks", root / "clips_local" / "m00d_download_subset"
    masks.mkdir(parents=True)
    shards.mkdir(parents=True)
    for k, (w, lay) in CLIPS.items():
        cen, cats, mined = _layout(lay, w)
        np.savez(masks / mask_name(k), mid_frame_rgb=np.zeros((2, w, 3), np.uint8),
                 centroids_json=np.array(json.dumps(cen)), obj_id_to_cat_json=np.array(json.dumps(cats)),
                 interactions_json=np.array(json.dumps(mined)))
    with tarfile.open(shards / "subset-00000.tar", "w") as tf:
        for i, k in enumerate(sorted(CLIPS)):
            section, video, src = k.rsplit("/", 2)
            side = json.dumps({"video_id": video, "section": section, "tier": "tier1", "city": "citya",
                               "tour_type": _mode(k), "duration_sec": 9.0, "size_mb": 1.0,
                               "source_file": src}).encode()
            for name, data in ((f"{i:06d}.mp4", b"not a video"), (f"{i:06d}.json", side)):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    clips_csv = root / "clips.csv"
    with open(clips_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_key", "section", "base_video_id", "chunk", "video_id", "clip_index", "duration_sec",
                    "size_mb", "status"])
        for k in sorted(CLIPS):
            section, video, src = k.rsplit("/", 2)
            w.writerow([k, section, video, "", video, int(src[-7:-4]), 9.0, 1.0, "ok"])
    strata_csv = root / "strata_counts_v1.csv"
    with open(strata_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "density", "city", "group", "mode", "items", "eligible_clips"])
        for (s, d, c, m), n in sorted(ELIGIBLE.items()):
            w.writerow([s, d, c, "tier1", m, 0, n])
    dc = root / "density_count.json"
    dc.write_text(json.dumps({"measures": {"n_agents": {"edges": EDGES, "bins": [{"bin": b} for b in BINS]}}}))
    (root / "sample_v1.json").write_text(json.dumps(sample))
    return {"masks": masks, "shards": shards, "clips_csv": clips_csv, "strata_csv": strata_csv, "dc": dc}


def plan_world(root: Path, sample: dict) -> tuple:
    w = write_world(root, sample)
    scans = kit.scan_sample_clips(sample, w["masks"], MCFG, NEAR_FACTOR, workers=2, no_video=set())
    return scans, kit.plan_from_sample(sample, scans, w["shards"], w["clips_csv"], w["dc"], w["strata_csv"],
                                       MIN_WIDTH)


def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ── tests ─────────────────────────────────────────────────────────────────

def test_scan_strata_on_synthetic_masks():
    with tempfile.TemporaryDirectory() as tmp:
        w = write_world(Path(tmp), make_sample())
        scans = kit.scan_sample_clips(make_sample(), w["masks"], MCFG, NEAR_FACTOR, workers=2, no_video=set())
    assert set(scans) == set(CLIPS)
    want = {"cand1": {"candidate": 1}, "cand3": {"candidate": 3}, "near1": {"near_negative": 1},
            "far1": {"far_negative": 1}}
    for k, (width, lay) in CLIPS.items():
        assert scans[k]["width"] == width, k
        assert dict(Counter(p["stratum"] for p in scans[k]["pairs"])) == want[lay], (k, scans[k]["pairs"])


def test_reserve_rule():
    with tempfile.TemporaryDirectory() as tmp:
        scans, _ = plan_world(Path(tmp), make_sample())
    s = make_sample()
    choice, rejected, dropped = hp.select_final(s["items"], s["reserves"], scans, MIN_WIDTH, True)
    assert {i: (c["slot"], c["level"], c["clip_key"]) for i, c in choice.items()} == {
        "h101": (0, "planned", _key("VA1", 0)), "h105": (0, "planned", _key("VA7", 0)),
        "h102": (3, "same_video", _key("VA2", 5)), "h103": (1, "city_other_mode_new_video", _key("VA4", 0, "drive"))}
    assert dropped == ["h104"]
    assert [(r["slot"], r["reason"]) for r in rejected["h102"]] == [
        (0, hp.NO_PAIR), (1, hp.VIDEO_TAKEN), (2, hp.NARROW)]
    assert [(r["slot"], r["reason"]) for r in rejected["h103"]] == [(0, hp.NARROW)]
    assert [(r["slot"], r["reason"]) for r in rejected["h104"]] == [(0, hp.NO_PAIR), (1, hp.VIDEO_TAKEN)]
    assert rejected["h101"] == [] and rejected["h105"] == []
    # without one item per source video, h104 may take the other VA4 clip and h102 its first reserve
    choice2, _, dropped2 = hp.select_final(s["items"], s["reserves"], scans, MIN_WIDTH, False)
    assert dropped2 == [] and choice2["h104"]["slot"] == 1 and choice2["h102"]["slot"] == 1


def test_reserve_rule_skips_clip_without_video():
    """G7, Dec 7 2026: a planned clip with masks but no mp4 or json in the corpus shards gives way to its reserve."""
    with tempfile.TemporaryDirectory() as tmp:
        scans, _ = plan_world(Path(tmp), make_sample())
    s = make_sample()
    gone = _key("VA1", 0)
    scans = {k: {**v, "no_video": k == gone} for k, v in scans.items()}
    choice, rejected, _ = hp.select_final(s["items"], s["reserves"], scans, MIN_WIDTH, True)
    assert rejected["h101"][0] == {"slot": 0, "clip_key": gone, "reason": hp.NO_VIDEO}
    assert "h101" not in choice or choice["h101"]["clip_key"] != gone


def test_reserve_rule_fails_loud_on_shared_planned_video():
    with tempfile.TemporaryDirectory() as tmp:
        scans, _ = plan_world(Path(tmp), make_sample())
    s = make_sample()
    s["items"][4]["video_id"] = "VA1"           # h105 now claims h101's source video
    assert _raises(RuntimeError, hp.select_final, s["items"], s["reserves"], scans, MIN_WIDTH, True)


def test_draw_pair_seeded_per_item_and_uniform():
    scan = {"pairs": [{"stratum": "candidate", "a": str(i), "b": "x"} for i in range(4)] +
            [{"stratum": "near_negative", "a": "n", "b": "m"}]}
    p1, n = hp.draw_pair(scan, "candidate", SEED, 101, 0)
    assert n == 4 and p1 == hp.draw_pair(scan, "candidate", SEED, 101, 0)[0], "same (seed, item, slot) -> same pair"
    counts = Counter(hp.draw_pair(scan, "candidate", SEED, i, 0)[0]["a"] for i in range(4000))
    assert set(counts) == {"0", "1", "2", "3"} and all(abs(c - 1000) < 150 for c in counts.values()), counts
    assert hp.draw_pair(scan, "near_negative", SEED, 7, 2) == ({"stratum": "near_negative", "a": "n", "b": "m"}, 1)
    assert _raises(RuntimeError, hp.draw_pair, scan, "far_negative", SEED, 1, 0)


def test_fields_weights_and_recount():
    with tempfile.TemporaryDirectory() as tmp:
        scans, (items, side, rejected, dropped) = plan_world(Path(tmp), make_sample())
    by = {r["id"]: r for r in items}
    assert [r["id"] for r in items] == ["h101", "h102", "h103", "h105"] and dropped == ["h104"]
    assert set(side) == {r["clip_key"] for r in items}
    # pair + n as v0: the drawn pair is one of the clip's pairs of the planned stratum
    for r in items:
        cand = [p for p in scans[r["clip_key"]]["pairs"] if p["stratum"] == r["stratum"]]
        assert r["pair"] in cand and r["n_stratum_pairs_in_clip"] == len(cand), r["id"]
    assert by["h105"]["n_stratum_pairs_in_clip"] == 3
    # sub-stratum items recounted after replacement / drop; weight = clip_weight x pairs
    want = {"h101": ("candidate|low|citya|walking", 2, 50, 25.0, 1, 2),
            "h105": ("candidate|low|citya|walking", 2, 50, 25.0, 3, 2),
            "h102": ("near_negative|med|citya|walking", 1, 40, 40.0, 1, 1),
            "h103": ("far_negative|high|citya|drive", 1, 12, 12.0, 1, 1)}
    for iid, (sub, n_sub, elig, cw, n_pairs, cell_items) in want.items():
        r = by[iid]
        assert (r["substratum"], r["substratum_items"], r["substratum_eligible_clips"], r["clip_weight"],
                r["n_stratum_pairs_in_clip"], r["cell_items"]) == (sub, n_sub, elig, cw, n_pairs, cell_items), r
        assert r["weight"] == cw * n_pairs, iid
    # a reserve brings its own clip fields; the item keeps its id, stratum and density
    r3 = by["h103"]
    assert (r3["clip_key"], r3["video_id"], r3["mode"], r3["tour_type"], r3["scene"], r3["n_agents"],
            r3["count_bin"], r3["clip_offset_in_source_sec"]) == (
        _key("VA4", 0, "drive"), "VA4", "drive", "drive", "transit", 7, "Q1", 200.5)
    assert (r3["stratum"], r3["density"], r3["cell_eligible_clips"]) == ("far_negative", "high", 300)
    assert r3["selection"] == {"slot": 1, "level": "city_other_mode_new_video", "planned_clip_key": _key("VA3", 0),
                               "rejected": [{"slot": 0, "clip_key": _key("VA3", 0), "reason": hp.NARROW}]}
    assert by["h102"]["count_bin"] == "Q3" and by["h102"]["video_id"] == "VA2"
    assert all("youtube_t_sec" not in r for r in items), "set by the box after render"
    pop = hp.population_after(make_sample(), items, dropped)
    assert pop["cells"]["far_negative"]["high"] == {"clips": 300, "items": 1, "items_planned": 2,
                                                     "pairs_estimate_from_weights": 12.0}
    assert pop["cells"]["candidate"]["low"]["pairs_estimate_from_weights"] == 100.0
    assert pop["items_dropped"] == ["h104"]
    summ = hp.selection_summary(make_sample(), items, rejected, dropped)
    assert summ["final_by_level"] == {"city_other_mode_new_video": 1, "planned": 2, "same_video": 1}
    assert summ["rejected_clips_by_reason"] == {hp.NARROW: 2, hp.NO_PAIR: 2, hp.VIDEO_TAKEN: 2}


def test_planned_fields_are_cross_checked():
    """A wrong count-bin json, strata csv or sample field fails loud instead of writing wrong weights."""
    cases = []
    s = make_sample()
    s["items"][0]["count_bin"] = "Q3"
    cases.append(("count bin", s))
    s = make_sample()
    s["items"][0]["substratum_eligible_clips"] = 49
    cases.append(("sub-stratum eligible clips", s))
    s = make_sample()
    s["items"][0]["tour_type"] = "drive"
    cases.append(("tour type", s))
    s = make_sample()
    s["population"]["cells"]["candidate"]["low"]["clips"] = 1
    cases.append(("cell eligible clips", s))
    for what, smp in cases:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                plan_world(Path(tmp), smp)
            except RuntimeError as e:
                assert what in str(e), (what, str(e))
                continue
        raise AssertionError(f"{what}: mismatch not caught")


def test_record_builders_reproduce_v0_item_h001():
    it = {k: v for k, v in V0_H001.items() if k not in ("render", "youtube_t_sec", "clip_offset_in_source_sec")}
    fa = V0_H001["render"]
    t_link = int(V0_H001["clip_offset_in_source_sec"] + fa["clip_window_sec"][0])
    assert t_link == V0_H001["youtube_t_sec"]
    priv = kit.private_record(it, fa, t_link, V0_H001["clip_offset_in_source_sec"])
    assert json.dumps(priv) == json.dumps(V0_H001), "private record must match v0 byte for byte (key order too)"
    pub = kit.public_record(it, fa, it["video_id"], t_link)
    assert list(pub) == V0_PUBLIC_KEYS
    assert {k: pub[k] for k in V0_H001_PAGE} == V0_H001_PAGE
    assert pub["clip"] == "clips/h001.mp4" and pub["example"] is False


def _v1_records(items: list) -> tuple:
    fa = copy.deepcopy(V0_H001["render"])
    public, private = [], []
    for it in items:
        f = {**fa, "id": it["id"]}
        off = it["clip_offset_in_source_sec"]
        t_link = int(off + f["clip_window_sec"][0])
        public.append(kit.public_record(it, f, it["video_id"], t_link))
        private.append(kit.private_record({k: v for k, v in it.items() if k != "clip_offset_in_source_sec"},
                                          f, t_link, off))
    return public, private


def test_v1_records_have_the_v0_format():
    with tempfile.TemporaryDirectory() as tmp:
        _, (items, _, _, _) = plan_world(Path(tmp), make_sample())
    public, private = _v1_records(items)
    for pub in public:
        assert list(pub) == V0_PUBLIC_KEYS and pub["example"] is False
        assert pub["clip"] == f"clips/{pub['id']}.mp4"
    assert public[0]["youtube"] == "https://www.youtube.com/watch?v=VA1&t=100s"
    for priv in private:
        missing = set(V0_H001) - set(priv)
        assert not missing, f"{priv['id']}: v0 fields missing {missing}"
        assert list(priv)[-4:] == ["pair", "render", "youtube_t_sec", "clip_offset_in_source_sec"]
        assert priv["youtube_t_sec"] == int(priv["clip_offset_in_source_sec"] + priv["render"]["clip_window_sec"][0])
        assert set(priv["pair"]) == set(V0_H001["pair"])


def test_yesno_scorer_reads_a_v1_manifest():
    """src/utils/human_label_check_yesno.py (the scorer of the yes/no page) runs on a v1 manifest."""
    rng = np.random.default_rng(0)
    base = None
    with tempfile.TemporaryDirectory() as tmp:
        _, (items, _, _, _) = plan_world(Path(tmp), make_sample())
        base = items[0]
    recs, n = [], 101
    for s in ("candidate", "near_negative", "far_negative"):
        for d in ("low", "med", "high"):
            for _ in range(3):
                recs.append({**base, "id": f"h{n}", "stratum": s, "density": d, "weight": float(rng.uniform(1, 50))})
                n += 1
    _, private = _v1_records(recs)
    answers = {"format": "human-rating-yesno/v3", "questions": ["real", "interact"],
               "item_ids": [r["id"] for r in recs],
               "raters": [{"rater": f"rater{j}", "answers": [
                   {"item_id": r["id"], "answers": {q: ("yes" if rng.random() < 0.6 else "no")
                                                    for q in ("real", "interact")}} for r in recs]}
                          for j in (1, 2, 3)]}
    with tempfile.TemporaryDirectory() as tmp:
        man, ans, out = Path(tmp) / "manifest_private.json", Path(tmp) / "answers.json", Path(tmp) / "out.json"
        man.write_text(json.dumps({"items": private}))
        ans.write_text(json.dumps(answers))
        res = subprocess.run([sys.executable, "-I", str(REPO / "src/utils/human_label_check_yesno.py"),
                              "--answers", str(ans), "--manifest", str(man), "--n-boot", "200", "--seed", "1",
                              "--out", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-2000:]
        rep = json.loads(out.read_text())
    assert rep["n_items"] == len(recs) and rep["n_by_stratum"] == {s: 9 for s in hp_strata()}
    assert set(rep["precision"]) >= {"plain", "design_weighted"}


def hp_strata():
    return ("candidate", "near_negative", "far_negative")


def test_count_bin_helper_matches_sampler_rule():
    edges = np.asarray(EDGES)
    assert [count_bin(edges, BINS, x) for x in (0, 7, 7.5, 34, 35)] == ["Q1", "Q1", "Q2", "Q2", "Q3"]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "dc.json"
        p.write_text(json.dumps({"measures": {"n_agents": {"edges": EDGES, "bins": [{"bin": "Q1"}]}}}))
        assert _raises(RuntimeError, load_count_bins, p, "n_agents"), "bins/edges length mismatch must raise"


def test_mask_shard_mapping():
    firsts = ["goa__a.npz", "tier1__m.npz", "tier2__c.npz"]
    got = assign_to_shards(sorted(["goa__a.npz", "goa__z.npz", "tier1__m.npz", "tier1__zz.npz", "tier2__x.npz"]),
                           firsts)
    assert got == {0: {"goa__a.npz", "goa__z.npz"}, 1: {"tier1__m.npz", "tier1__zz.npz"}, 2: {"tier2__x.npz"}}
    assert _raises(RuntimeError, assign_to_shards, ["aaa.npz"], firsts), "name before the first shard"
    assert _raises(RuntimeError, assign_to_shards, ["goa__a.npz"], list(reversed(firsts))), "unsorted shards"
    assert mask_name("tier1/citya/walking/V/V-000.mp4") == "tier1__citya__walking__V__V-000.mp4.npz"


def test_cli_registers_build_from_sample():
    src = (REPO / "src/utils/human_label_kit.py").read_text()
    for flag in ("--sample", "--strata-counts", "--clips-csv", "--density-count", "--config", "--mining-config",
                 "--masks-dir", "--shards-dir", "--out-dir", "--workers"):
        assert f's.add_argument("{flag}", ' in src and "required=True" in src.split(f's.add_argument("{flag}", ')[1]
    assert "build-from-sample" in kit.__doc__ and "GPU box" in kit.__doc__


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
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
