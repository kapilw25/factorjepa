"""CPU tests for the top-up of the drawn human check v1 sample (owner decision Thu Dec 3 2026 "Top up to 300 now"):
src/utils/human_check_v1_topup.py (threshold derivation, redraw of the dropped items) and the dry-run report of
src/utils/human_label_presampled.py it reads.

Synthetic eligibility context and sample only (the sampler's own allocate / draw_reserves run on it): no mask, no
video, no release file. The real run (all 1,307 + 28 sample clips on real masks) is recorded in
data/human_label_check/v1/dry_run_v1.json, not here.

Runs without pytest (same collector as tests/test_contssl.py).

USAGE (repo root, any venv with numpy + yaml):
    set -o pipefail; python -u tests/test_human_check_v1_topup.py 2>&1 | tee logs/test_human_check_v1_topup_$(date +%Y%m%d_%H%M%S).log
"""
import copy
import json
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils import human_label_presampled as hp  # noqa: E402
from utils.human_check_v1_topup import pair_rate_table, pick_threshold, top_up  # noqa: E402

SEED = 42
STRATA = ("candidate", "near_negative", "far_negative")
HC = {"quota": {s: {"low": 1} for s in STRATA}, "count_measure": "n_agents", "candidate_field": "n_interactions",
      "candidate_stratum": "candidate", "one_item_per_source_video": True,
      "reserves_per_item": {"candidate": 1, "near_negative": 2, "far_negative": 2}}
MIN_AGENTS = {"candidate": 2, "near_negative": 8, "far_negative": 38}


def _clip(video, idx, city, mode, n_agents, n_int=0):
    k = f"tier1/{city}/{mode}/{video}/{video}-{idx:03d}.mp4"
    return k, {"clip_key": k, "video_id": video, "city_unit": city, "mode": mode, "group": "tier1", "density": "low",
               "scene": "market", "city": city, "tour_type": mode, "n_agents": n_agents, "n_interactions": n_int,
               "count_bin": "Q1", "clip_offset_in_source_sec": 10.0}


def make_world() -> tuple:
    """(ctx, sample): h101 candidate, h102 near_negative and h103 far_negative are drawn; h103 (city a, 2 road users)
    is the item the dry run drops."""
    clips = dict([
        _clip("K1", 0, "a", "walking", 20, 3),     # h101 planned (kept)
        _clip("K1", 1, "a", "walking", 25, 2),     # h101 reserve (same video)
        _clip("N1", 0, "b", "walking", 12),        # h102 planned (kept)
        _clip("F1", 0, "a", "walking", 2),         # h103 planned (dropped)
        _clip("F2", 0, "a", "walking", 3),         # h103 reserve
        _clip("K1", 2, "a", "walking", 60),        # tight-eligible but the kept item's video: never redrawn
        _clip("F2", 1, "a", "walking", 50),        # tight-eligible but a reserve video of the sample: never redrawn
        _clip("G1", 0, "a", "walking", 41),        # tight-eligible, city a
        _clip("G2", 0, "a", "drive", 39),          # tight-eligible, city a, other mode
        _clip("G3", 0, "c", "walking", 45),        # tight-eligible, city c (no kept item: fewest items)
        _clip("G3", 1, "c", "walking", 55),        # same video as G3-000
        _clip("G4", 0, "c", "walking", 70),        # tight-eligible, city c, other video
        _clip("G5", 0, "c", "walking", 37),        # below the far threshold
    ])
    elig = defaultdict(list)
    for k in sorted(clips):
        it = clips[k]
        for s in STRATA:
            if s == "candidate" and it["n_interactions"] < 1:
                continue
            elig[(s, "low", it["city_unit"], it["mode"])].append(k)
    cell_elig = Counter()
    for (s, d, _c, _m), ks in elig.items():
        cell_elig[(s, d)] += len(ks)
    ctx = {"hc": HC, "strata": STRATA, "info": clips, "elig": elig, "cell_elig": cell_elig}

    def item(iid, k, s):
        it = clips[k]
        sub = f"{s}|low|{it['city_unit']}|{it['mode']}"
        return {**it, "stratum": s, "substratum": sub, "substratum_items": 1,
                "substratum_eligible_clips": len(elig[(s, "low", it["city_unit"], it["mode"])]), "clip_weight": 1.0,
                "cell_items": 1, "cell_eligible_clips": cell_elig[(s, "low")], "id": iid, "youtube_t_sec": 10}

    def res(k, level):
        it = clips[k]
        return {"clip_key": k, "video_id": it["video_id"], "level": level, "mode": it["mode"],
                "clip_offset_in_source_sec": 10.0, "density": "low", "scene": "market", "n_agents": it["n_agents"],
                "n_interactions": it["n_interactions"]}
    kk = {name: f"tier1/{c}/{m}/{v}/{v}-{i:03d}.mp4" for name, (v, i, c, m) in {
        "K1_0": ("K1", 0, "a", "walking"), "K1_1": ("K1", 1, "a", "walking"), "N1_0": ("N1", 0, "b", "walking"),
        "F1_0": ("F1", 0, "a", "walking"), "F2_0": ("F2", 0, "a", "walking")}.items()}
    sample = {"created": "2026-12-04 02:52:45 UTC", "seed": SEED,
              "config": {"human_check_v1": HC, "sections": {}},
              "items": [item("h101", kk["K1_0"], "candidate"), item("h102", kk["N1_0"], "near_negative"),
                        item("h103", kk["F1_0"], "far_negative")],
              "reserves": {"h101": [res(kk["K1_1"], "same_video")], "h102": [],
                           "h103": [res(kk["F2_0"], "substratum_new_video")]}}
    return ctx, sample


def _raises(exc, fn, *args) -> bool:
    try:
        fn(*args)
    except exc:
        return True
    return False


# ── tests ─────────────────────────────────────────────────────────────────

def test_redraw_keeps_other_items_and_reserves_exactly():
    ctx, sample = make_world()
    before = copy.deepcopy(sample)
    items, reserves, redrawn, _ = top_up(sample, ctx, ["h103"], MIN_AGENTS, SEED)
    assert sample == before, "top_up must not mutate the input sample"
    assert [it["id"] for it in items] == ["h101", "h102", "h103"]
    assert json.dumps(items[:2]) == json.dumps(before["items"][:2])
    assert reserves["h101"] == before["reserves"]["h101"] and reserves["h102"] == before["reserves"]["h102"]
    assert [r["id"] for r in redrawn] == ["h103"]


def test_redraw_follows_the_tight_rule_and_the_allocation():
    ctx, sample = make_world()
    items, reserves, redrawn, sizes = top_up(sample, ctx, ["h103"], MIN_AGENTS, SEED)
    new = items[2]
    info = ctx["info"]
    sample_videos = {it["video_id"] for it in sample["items"]} | {r["video_id"] for rs in sample["reserves"].values()
                                                                  for r in rs}
    assert (new["stratum"], new["density"]) == ("far_negative", "low"), "same (stratum, density) cell"
    assert new["n_agents"] >= MIN_AGENTS["far_negative"]
    assert new["video_id"] not in sample_videos, "never a clip or video already in the drawn sample"
    assert new["city_unit"] == "c", "allocation: city c holds no kept item, cities a and b hold one each"
    assert new["video_id"] in {"G3", "G4"}
    assert new["top_up"]["replaces_clip_key"] == sample["items"][2]["clip_key"]
    for r in reserves["h103"]:
        assert info[r["clip_key"]]["n_agents"] >= MIN_AGENTS["far_negative"], r
        assert r["clip_key"] != new["clip_key"] and info[r["clip_key"]]["video_id"] not in sample_videos
    # design fields use the original-rule eligible counts of the new sub-stratum
    sub = tuple(new["substratum"].split("|"))
    assert new["substratum_eligible_clips"] == len(ctx["elig"][sub]) == 4
    assert new["substratum_items"] == 1 and new["clip_weight"] == 4.0
    assert sizes[new["substratum"]] == {"tight_rule_clips": 3, "original_rule_clips": 4}
    assert list(new)[-3:] == ["id", "youtube_t_sec", "top_up"]
    assert redrawn[0]["old"]["n_agents"] == 2 and redrawn[0]["new"]["clip_key"] == new["clip_key"]


def test_redraw_is_deterministic_from_the_seed():
    ctx, sample = make_world()
    a = top_up(sample, ctx, ["h103"], MIN_AGENTS, SEED)
    b = top_up(sample, ctx, ["h103"], MIN_AGENTS, SEED)
    assert json.dumps(a) == json.dumps(b)


def test_redraw_fails_loud():
    ctx, sample = make_world()
    assert _raises(RuntimeError, top_up, sample, ctx, ["h999"], MIN_AGENTS, SEED), "unknown id"
    ctx2 = copy.deepcopy(ctx)
    del ctx2["info"][sample["items"][0]["clip_key"]]
    assert _raises(RuntimeError, top_up, sample, ctx2, ["h103"], MIN_AGENTS, SEED), "sample clip no longer eligible"
    assert _raises(RuntimeError, top_up, sample, ctx, ["h103"], {"far_negative": 38}, SEED), "threshold per stratum"
    too_high = {**MIN_AGENTS, "far_negative": 1000}
    assert _raises(RuntimeError, top_up, sample, ctx, ["h103"], too_high, SEED), "empty tight cell"


def test_pair_rate_table_and_threshold():
    ctx, sample = make_world()
    keys = [it["clip_key"] for it in sample["items"]] + [r["clip_key"] for rs in sample["reserves"].values()
                                                         for r in rs]
    far = {sample["items"][0]["clip_key"], sample["reserves"]["h101"][0]["clip_key"]}   # the 20 / 25 road-user clips
    dry = {"min_width": 320, "clips": {k: {"width": 854 if k != sample["items"][1]["clip_key"] else 240,
                                           "n_pairs": {"candidate": 1, "near_negative": 1,
                                                       "far_negative": int(k in far)}} for k in keys}}
    tables = pair_rate_table(sample, dry, HC)
    far_t = {r["t"]: (r["n_clips"], r["n_usable"]) for r in tables["far_negative"]}
    assert far_t == {2: (5, 2), 3: (4, 2), 12: (3, 2), 20: (2, 2), 25: (1, 1)}, far_t
    near_t = {r["t"]: (r["n_clips"], r["n_usable"]) for r in tables["near_negative"]}
    assert near_t[12] == (3, 2), "the 240 px clip is not usable"
    assert [r["t"] for r in tables["candidate"]] == [20, 25], "candidate clips need a mined interaction"
    assert pick_threshold(tables["far_negative"], 0.9, 2)["t"] == 20
    assert pick_threshold(tables["far_negative"], 0.9, 1)["t"] == 20
    assert _raises(RuntimeError, pick_threshold, tables["far_negative"], 0.9, 3)
    del dry["clips"][keys[0]]
    assert _raises(RuntimeError, pair_rate_table, sample, dry, HC), "dry run of another sample"


def test_dry_run_report_schema():
    ctx, sample = make_world()
    scans = {k: {"width": 854, "n_mined_pairs": 0, "pairs": [{"stratum": "near_negative"}], "no_video": False}
             for k in [it["clip_key"] for it in sample["items"]] + [r["clip_key"] for rs in sample["reserves"].values()
                                                                    for r in rs]}
    choice, rejected, dropped = hp.select_final(sample["items"], sample["reserves"], scans, 320, True)
    rep = hp.dry_run_report(sample, scans, choice, rejected, dropped, 320)
    assert rep["summary"]["items_final"] == 1 and rep["summary"]["items_dropped"] == ["h101", "h103"]
    assert rep["summary"]["cells_short"] == {"candidate|low": {"planned": 1, "final": 0},
                                             "far_negative|low": {"planned": 1, "final": 0}}
    assert all(set(c["n_pairs"]) == set(STRATA) for c in rep["clips"].values()), "every stratum key present"
    assert rep["sample_created"] == sample["created"] and rep["min_width"] == 320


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
