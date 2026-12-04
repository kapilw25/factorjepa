"""Object-id allocation for m10's Grounded-SAM sessions (plan row N29, Dec 3 2026). CPU-only, no model.

m10 (src/m10_sam_segment.py segment_clip) opens one SAM tracking session per (anchor frame, DINO category) that has
at least one valid box, and gives the session's boxes the local ids 0..n-1. Clip-level object ids must be unique
across sessions, because masks, centroids, per-object boxes and obj_id_to_cat are all keyed by them.

The old scheme reserved a fixed 100 ids per session (global id = 100 * session + local id). A session with more than
100 boxes spilled into the next session's ids: later writes replaced earlier masks and categories, so the saved
file lost agents that m10 had counted (segments.json n_agents). The 115k release has 2 such clips (5 agents lost,
src/utils/density_axes.py --allow-count-mismatch).

The block size is now derived per clip: block = max(min_block, largest session's box count), where min_block is
configs/train/surgery_base.yaml factor_datasets.obj_id_block_min (100, the block every existing mask file was written
with, so every clip whose sessions all hold at most 100 boxes keeps exactly its old ids). Ids can no longer collide,
and object_id fails loud (OverflowError, not swallowed by m10's per-session RuntimeError handler) on any local id
outside its session's block.

USAGE (inside m10.segment_clip):
    sessions = plan_sessions(dino_per_anchor, anchors, H, W)
    block = object_id_block([len(b) for _, _, b in sessions], factor_cfg["obj_id_block_min"])
    for s_idx, (anchor, category, boxes_xyxy) in enumerate(sessions):
        ... global_id = object_id(s_idx, i, block)
"""


def plan_sessions(dino_per_anchor: dict, anchors: list, H: int, W: int) -> list:
    """[(anchor, category, boxes_xyxy)] in m10's session order (anchors in order, categories in each anchor's
    DINO dict order). Boxes are clamped to the frame (#28), degenerate boxes dropped, and a (anchor, category)
    left with no box opens no session — exactly the inline loop m10 ran before N29."""
    sessions = []
    for anchor in anchors:
        boxes_by_cat = dino_per_anchor[anchor]
        if not boxes_by_cat:
            continue
        for category, boxes in boxes_by_cat.items():
            boxes_xyxy = []
            for x0, y0, x1, y1 in boxes:
                x0c = max(0.0, min(float(W), x0))
                y0c = max(0.0, min(float(H), y0))
                x1c = max(0.0, min(float(W), x1))
                y1c = max(0.0, min(float(H), y1))
                if x1c - x0c <= 0 or y1c - y0c <= 0:
                    continue
                boxes_xyxy.append([x0c, y0c, x1c, y1c])
            if boxes_xyxy:
                sessions.append((anchor, category, boxes_xyxy))
    return sessions


def object_id_block(n_boxes_per_session: list, min_block: int) -> int:
    """Ids reserved per session for one clip: max(min_block, largest session). FAIL LOUD on a bad min_block."""
    if isinstance(min_block, bool) or not isinstance(min_block, int) or min_block < 1:
        raise ValueError(f"factor_datasets.obj_id_block_min must be a positive int, got {min_block!r}")
    return max([min_block, *n_boxes_per_session])


def object_id(session_index: int, local_index: int, block: int) -> int:
    """Clip-level object id of local id `local_index` in session `session_index`. Raises OverflowError when the
    local id falls outside the session's block (it would reuse another session's id)."""
    if not 0 <= local_index < block:
        raise OverflowError(f"object id overflow: local id {local_index} in session {session_index} is outside "
                            f"its block of {block} ids (would collide with session {session_index + 1})")
    return session_index * block + local_index
