"""Source-video ids of clip keys: the grouping every video-clustered interval in src/utils resamples. CPU-only.

Moved out of utils.action_labels on Wed Dec 23 2026 (plan row N36) so the statistics helpers (paired_ladder,
variance_split, scene_breakdown, the density splits, stats_reanalysis) import without scikit-learn, which only the
label split of action_labels needs. utils.action_labels re-exports both functions, so every existing
`from utils.action_labels import _extract_video_id, clip_dir_id` keeps working and returns the same ids.

USAGE (library only):
    from utils.video_ids import _extract_video_id, clip_dir_id
"""

# iter18 W7 (PLR2004): semantic named constants.
_MIN_KEY_PARTS = 3       # clip_key = <section>/<video_id>/<file> minimum depth


def clip_dir_id(clip_key: str) -> str:
    """The directory immediately above the clip file (``parts[-2]``, any section depth).

    This is the grouping key stratified_split has always used (iter16 M5, 2026-05-20), so every existing
    action_labels.json split (1B and 2B eval_10k, the 115k FULL split, the held-out test-all labels) regenerates
    byte-identical. It equals the source video (_extract_video_id) for every clip except the chunked long videos
    of the 115k corpus, which are stored one clip per directory: there it is one id per clip.

    N30 (Dec 3 2026): in the existing 115k split those 3 chunked source videos (845 clips) sit in train AND val
    AND test. Regrouping them by source video would move clips between the 115k train/val/test sets the 115k
    runs were trained and scored on, so it is left to the owner; stratified_split prints the count when present.

    FAIL LOUD per src/CLAUDE.md if the key has <3 parts (genuinely malformed — no plausible upstream manifest
    produces such a shape).
    """
    parts = clip_key.split("/")
    if len(parts) < _MIN_KEY_PARTS:
        raise ValueError(
            f"clip_key '{clip_key}' has only {len(parts)} parts; need ≥3 "
            f"(<section>/.../<video_id>/<file>.mp4). "
            f"Fix upstream manifest schema; do not silently fall through."
        )
    return parts[-2]


def _extract_video_id(clip_key: str) -> str:
    """Source-video id of a clip_key (variable section depth): the id every video-clustered interval, video-level
    subset and different-video pairing in src/utils clusters on.

    Canonical formats observed in this repo:
      * tier1/tier2: ``<tier>/<city>/<action>/<video_id>/<video_id>-<NNN>.mp4`` (5 parts)
      * goa:        ``goa/<action>/<video_id>/<video_id>-<NNN>.mp4`` (4 parts)
      * monuments:  ``monuments/<site>/<video_id>/<video_id>-<NNN>.mp4`` (4 parts)
      * western:    ``western/<city>/<mode>/<video_id>/<video_id>-<NNN>.mp4`` (5 parts)
      * chunked long videos of the 115k corpus: ``<section>/<video_id>-<chunk>/<video_id>-<chunk>.mp4``, one clip
        per directory (release manifest src/hf_denseworld_115k/clips.csv: rows with `chunk` set, 845 clips of
        3 source videos, base_video_id = the source video).

    The video id is the directory above the clip file, except when that directory IS the clip's file stem (the
    chunked layout): then it is the stem without its trailing ``-<chunk>``. N30 (Dec 3 2026): before this the
    chunked clips were 845 one-clip "videos" (1,559 ids for the 714 source videos of the 115k corpus). Checked
    against clips.csv base_video_id on all 115,687 manifest rows (tests/test_action_labels.py); no key of the 10k,
    held-out, city-held-out or Western sets uses the chunked layout, so their ids are unchanged.

    FAIL LOUD on <3 parts (clip_dir_id) and on a directory equal to the file stem without a ``-<digits>`` suffix
    (an unknown layout, not guessed).
    """
    dir_id = clip_dir_id(clip_key)
    stem = clip_key.rsplit("/", 1)[1].rsplit(".", 1)[0]
    if dir_id != stem:
        return dir_id
    base, sep, chunk = dir_id.rpartition("-")
    if not (sep and base and chunk.isdigit()):
        raise ValueError(
            f"clip_key '{clip_key}': the clip directory equals the file stem but has no '-<chunk>' suffix — "
            f"unknown key layout; add it to _extract_video_id instead of guessing its source video."
        )
    return base
