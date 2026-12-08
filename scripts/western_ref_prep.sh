#!/bin/bash
# Western reference clip set, CPU part (owner order Sat Nov 28 2026; src/utils/western_ref.py docstring):
# discover source videos -> m01 download (one window per video) while m02 cuts finished downloads -> m02 once more
# for the last downloads -> pack shards + manifest + subset + release metadata -> free raw videos and loose clips.
# Download flags come from <western_cfg> download.*. Every step runs pinned to <cpu_list> at nice 15 so a training
# on the same box keeps its cores. Re-running resumes: discover is skipped when the sources json exists, m01 skips
# finished videos, m02 skips cut ones.
# Any window-schema reference set: <western_cfg> prep.* names the sources block, the file names and whether discover
# may write the sources json (configs/western_ref.yaml: western, discover; configs/retention_ref.yaml: kinetics, the
# sources json comes from src/utils/retention_ref.py build and must exist before this script runs).
# USAGE (on the box, in tmux):
#   bash scripts/western_ref_prep.sh <dataprep_venv> <western_cfg> <meta_dir> <work_dir> <clips_per_shard> \
#       <cpu_list> 2>&1 | tee logs/western_ref_prep_$(date +%Y%m%d_%H%M%S).log
set -o pipefail
if [ $# -ne 6 ]; then
    echo "FATAL: usage: $0 <dataprep_venv> <western_cfg> <meta_dir> <work_dir> <clips_per_shard> <cpu_list>"
    exit 2
fi
VENV=$1; CFG=$2; META=$3; WORK=$4; PER_SHARD=$5; CPUS=$6
# shellcheck disable=SC1091
source "$VENV/bin/activate" || exit 2
WORKERS="$(python scripts/lib/yaml_extract.py "$CFG" download.workers)" || exit 2
TIMEOUT_S="$(python scripts/lib/yaml_extract.py "$CFG" download.timeout_s)" || exit 2
RETRIES="$(python scripts/lib/yaml_extract.py "$CFG" download.retries)" || exit 2
FF_ARGS="$(python scripts/lib/yaml_extract.py "$CFG" download.section_ffmpeg_args)" || exit 2
HLS_FIRST="$(python scripts/lib/yaml_extract.py "$CFG" download.hls_first)" || exit 2
HLS_FLAG=()
case "$HLS_FIRST" in True|true) HLS_FLAG=(--hls-first) ;; False|false) ;; *) echo "FATAL: download.hls_first=$HLS_FIRST"; exit 2 ;; esac
RUN=(taskset -c "$CPUS" nice -n 15)
SOURCES_NAME="$(python scripts/lib/yaml_extract.py "$CFG" prep.sources_name)" || exit 2
SUBSET_NAME="$(python scripts/lib/yaml_extract.py "$CFG" prep.subset_name)" || exit 2
METADATA_NAME="$(python scripts/lib/yaml_extract.py "$CFG" prep.metadata_name)" || exit 2
LOCAL_NAME="$(python scripts/lib/yaml_extract.py "$CFG" prep.local_name)" || exit 2
TAG="$(python scripts/lib/yaml_extract.py "$CFG" prep.log_tag)" || exit 2
DISCOVER="$(python scripts/lib/yaml_extract.py "$CFG" prep.discover)" || exit 2
SRC="$META/$SOURCES_NAME"
LOCAL_OUT="$WORK/$LOCAL_NAME"
mkdir -p "$META" "$WORK/videos" "$WORK/clips" logs
TS=$(date +%Y%m%d_%H%M%S)

echo "== $(date -u '+%F %T') UTC discover"
if [ ! -f "$SRC" ]; then
    case "$DISCOVER" in
        True|true)
            "${RUN[@]}" python -u src/utils/western_ref.py discover --config "$CFG" --js-runtime deno --out "$SRC" || exit 3 ;;
        False|false)
            echo "FATAL: $SRC missing and $CFG prep.discover=false: build the sources json first (prep.sources_step)"
            exit 3 ;;
        *) echo "FATAL: prep.discover=$DISCOVER"; exit 2 ;;
    esac
fi

SHARDS="$(python scripts/lib/yaml_extract.py "$CFG" cut.shards)" || exit 2
POLL="$(python scripts/lib/yaml_extract.py "$CFG" cut.poll_sec)" || exit 2
echo "== $(date -u '+%F %T') UTC m01 download ($WORKERS at once, ${TIMEOUT_S} s x $((RETRIES + 1)) attempts) + m02 cut ($SHARDS shards)"
M02=()
for ((S = 0; S < SHARDS; S++)); do
    "${RUN[@]}" python -u src/m02_scene_detect.py --FULL --input-json "$SRC" --videos-dir "$WORK/videos" \
        --clips-dir "$WORK/clips" --poll-sec "$POLL" --shard "$S/$SHARDS" \
        > "logs/m02_scene_detect_${TAG}_s${S}_${TS}.log" 2>&1 &
    M02+=($!)
done
"${RUN[@]}" python -u src/m01_download.py --FULL --input-json "$SRC" --videos-dir "$WORK/videos" \
    --js-runtime deno --cookies-browser none --workers "$WORKERS" --timeout-s "$TIMEOUT_S" --retries "$RETRIES" \
    --section-ffmpeg-args "$FF_ARGS" "${HLS_FLAG[@]}" 2>&1 | tee "logs/m01_download_${TAG}_${TS}.log"
M01_RC=$?
M02_RC=0
for P in "${M02[@]}"; do wait "$P" || M02_RC=1; done
echo "== $(date -u '+%F %T') UTC m01 exit $M01_RC, m02 shards exit $M02_RC; m02 again for downloads after their last poll"
[ "$M01_RC" -eq 0 ] || exit 4
[ "$M02_RC" -eq 0 ] || exit 4
"${RUN[@]}" python -u src/m02_scene_detect.py --FULL --input-json "$SRC" --videos-dir "$WORK/videos" \
    --clips-dir "$WORK/clips" --poll-sec "$POLL" --shard 0/1 2>&1 | tee "logs/m02_scene_detect_${TAG}_pass2_${TS}.log" || exit 4

echo "== $(date -u '+%F %T') UTC pack"
"${RUN[@]}" python -u src/utils/western_ref.py pack --config "$CFG" --sources "$SRC" --clips-dir "$WORK/clips" \
    --local-data "$LOCAL_OUT" --subset-out "$META/$SUBSET_NAME" \
    --metadata-out "$META/$METADATA_NAME" --clips-per-shard "$PER_SHARD" || exit 5

echo "== $(date -u '+%F %T') UTC free raw videos and loose clips"
python -u src/utils/western_ref.py free --config "$CFG" --sources "$SRC" --videos-dir "$WORK/videos" \
    --clips-dir "$WORK/clips" --local-data "$LOCAL_OUT" --cache-policy 2 || exit 6
date -u '+%F %T' > "$LOCAL_OUT/READY"
echo "== $(date -u '+%F %T') UTC done: $LOCAL_OUT ($(du -sh "$LOCAL_OUT" | cut -f1))"
