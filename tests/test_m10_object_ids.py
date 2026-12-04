"""Self-contained CPU tests for plan row N29: collision-free m10 object ids (src/utils/sam_object_ids.py).

m10 gave every (anchor frame, DINO category) SAM session a fixed block of 100 ids, so a session with more than 100
boxes reused the next session's ids and the saved mask file lost agents (115k release: 2 clips, 217 vs 220 and
130 vs 132 agents). The tests check: plan_sessions reproduces m10's old inline clamp/skip loop (frozen copy below);
the per-clip block is max(obj_id_block_min, largest session) and keeps the old ids whenever every session fits;
ids are unique in a dense clip where the old scheme collides (the same agent loss as the 115k clips); object_id and
object_id_block fail loud; m10 is wired to the util and the yaml key (AST check, since importing m10 needs the SAM
stack, cv2 and the repo .env).

What only a GPU run can show: SAM returns one mask row per added box in session order (the row i -> local id i
assumption m10 already made), and a real dense clip now saves n_agents categorized objects (re-run m10 on
tier1/bangalore/walking/R404-bHTIQ4/R404-bHTIQ4-094.mp4 and tier2/kochi/drone/ZglsiZMQr84/ZglsiZMQr84-023.mp4).

USAGE (repo root, any venv with yaml):
    set -o pipefail; python -u tests/test_m10_object_ids.py 2>&1 | tee logs/test_m10_object_ids_$(date +%Y%m%d_%H%M%S).log
"""
import ast
import random
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.config import load_train_config_with_extends  # noqa: E402
from utils.sam_object_ids import object_id, object_id_block, plan_sessions  # noqa: E402

ANCHORS = [0, 4, 8, 12]
H, W = 480, 854
OLD_BLOCK = 100


def _raises(exc, fn, *args) -> bool:
    try:
        fn(*args)
    except exc:
        return True
    return False


def ref_sessions(dino_per_anchor, anchors, h, w):
    """Frozen copy of m10.segment_clip's pre-N29 loop header (git HEAD 76e76fba): which (anchor, category) pairs open
    a session, in what order, with which clamped boxes."""
    out = []
    for anchor in anchors:
        boxes_by_cat = dino_per_anchor[anchor]
        if not boxes_by_cat:
            continue
        for category, boxes in boxes_by_cat.items():
            boxes_xyxy = []
            for x0, y0, x1, y1 in boxes:
                x0c = max(0.0, min(float(w), x0))
                y0c = max(0.0, min(float(h), y0))
                x1c = max(0.0, min(float(w), x1))
                y1c = max(0.0, min(float(h), y1))
                if x1c - x0c <= 0 or y1c - y0c <= 0:
                    continue
                boxes_xyxy.append([x0c, y0c, x1c, y1c])
            if not boxes_xyxy:
                continue
            out.append((anchor, category, boxes_xyxy))
    return out


def _dino(seed, n_max, cats=("person", "car", "motorcycle", "auto rickshaw")):
    """Synthetic DINO output per anchor: random boxes, some off-frame, some degenerate, some empty categories."""
    rng = random.Random(seed)
    out = {}
    for a in ANCHORS:
        if rng.random() < 0.15:
            out[a] = {}
            continue
        per = {}
        for c in cats:
            n = rng.randint(0, n_max)
            boxes = []
            for _ in range(n):
                x0, y0 = rng.uniform(-50, W), rng.uniform(-50, H)
                kind = rng.random()
                if kind < 0.1:      # degenerate (zero width after clamp)
                    boxes.append([W + 5.0, y0, W + 30.0, y0 + 10])
                else:
                    boxes.append([x0, y0, x0 + rng.uniform(-5, 200), y0 + rng.uniform(1, 150)])
            per[c] = boxes
        out[a] = per
    return out


def _simulate(sessions, id_of):
    """m10's accept loop with every box accepted on its anchor frame: masks/categories keyed by the returned id;
    returns (n_agents counted, categorized objects kept)."""
    obj_id_to_cat, n_agents = {}, 0
    for s_idx, (_anchor, category, boxes) in enumerate(sessions):
        for i in range(len(boxes)):
            obj_id_to_cat[id_of(s_idx, i)] = category
            n_agents += 1
    return n_agents, len(obj_id_to_cat)


# ── tests ─────────────────────────────────────────────────────────────────

def test_plan_sessions_matches_old_inline_loop():
    for seed in range(40):
        d = _dino(seed, n_max=12)
        assert plan_sessions(d, ANCHORS, H, W) == ref_sessions(d, ANCHORS, H, W), seed


def test_block_keeps_old_ids_when_every_session_fits():
    for seed in range(20):
        sessions = plan_sessions(_dino(seed, n_max=OLD_BLOCK), ANCHORS, H, W)
        block = object_id_block([len(b) for _, _, b in sessions], OLD_BLOCK)
        assert block == OLD_BLOCK
        for s_idx, (_a, _c, boxes) in enumerate(sessions):
            for i in range(len(boxes)):
                assert object_id(s_idx, i, block) == OLD_BLOCK * s_idx + i   # the old global id


def test_dense_session_old_scheme_collides_new_does_not():
    """A clip with a 103-box session, then a 2-box and a 1-box session: the old scheme keeps 104 of 106 agents (the
    115k clips lost 3 and 2), the new block keeps all 106 with distinct ids."""
    dense = {0: {"person": [[float(i), 10.0, float(i) + 5, 40.0] for i in range(103)],
                 "car": [[300.0, 50.0, 380.0, 120.0], [400.0, 60.0, 470.0, 130.0]]},
             4: {}, 8: {}, 12: {"person": [[10.0, 10.0, 60.0, 90.0]]}}
    sessions = plan_sessions(dense, ANCHORS, H, W)
    assert [len(b) for _, _, b in sessions] == [103, 2, 1]
    n_old, kept_old = _simulate(sessions, lambda s, i: OLD_BLOCK * s + i)
    assert (n_old, kept_old) == (106, 104), (n_old, kept_old)        # session 1 reuses ids 100 and 101 of session 0
    block = object_id_block([len(b) for _, _, b in sessions], OLD_BLOCK)
    assert block == 103
    n_new, kept_new = _simulate(sessions, lambda s, i: object_id(s, i, block))
    assert n_new == kept_new == 106
    ids = [object_id(s, i, block) for s, (_a, _c, b) in enumerate(sessions) for i in range(len(b))]
    assert len(set(ids)) == len(ids)


def test_random_dense_clips_never_collide():
    for seed in range(30):
        sessions = plan_sessions(_dino(1000 + seed, n_max=260), ANCHORS, H, W)
        block = object_id_block([len(b) for _, _, b in sessions], OLD_BLOCK)
        n, kept = _simulate(sessions, lambda s, i, b=block: object_id(s, i, b))
        assert n == kept, (seed, n, kept)


def test_fail_loud():
    assert _raises(OverflowError, object_id, 0, 100, 100)
    assert _raises(OverflowError, object_id, 2, -1, 100)
    assert object_id(3, 99, 100) == 399
    for bad in (0, -5, True, 1.5, "100", None):
        assert _raises(ValueError, object_id_block, [3, 4], bad), bad
    assert object_id_block([], 100) == 100                      # a clip with no sessions
    assert not issubclass(OverflowError, RuntimeError)          # m10's per-session `except RuntimeError` must not eat it


def test_m10_wired_to_util_and_yaml():
    """segment_clip takes obj_id_block_min keyword-only, main passes factor_datasets.obj_id_block_min, ids come from
    object_id, no fixed offset is left, and the n_agents invariant is checked; the yaml key resolves to 100."""
    src = (REPO / "src" / "m10_sam_segment.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "segment_clip")
    assert [a.arg for a in fn.args.kwonlyargs] == ["obj_id_block_min"] and fn.args.kw_defaults == [None]
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "segment_clip"]
    assert len(calls) == 1 and "obj_id_block_min" in {k.arg for k in calls[0].keywords}
    assert 'factor_cfg["obj_id_block_min"]' in src
    assert "obj_id_offset" not in src and "+= 100" not in src
    assert "object_id(s_idx, i, id_block)" in src and "n_agents != len(obj_id_to_cat)" in src
    cfg = load_train_config_with_extends(str(REPO / "configs" / "train" / "surgery_base.yaml"))
    assert cfg["factor_datasets"]["obj_id_block_min"] == OLD_BLOCK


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
