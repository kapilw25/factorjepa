# Datasheet for DENSEWORLD-115k

Draft written Thu Dec 3 2026 from repository facts only, following the seven sections of Gebru et al., "Datasheets for Datasets" (CACM 2021). Every answer the repository cannot support is marked **Owner to confirm**; the open items are collected in the last section.

Sources used: the release card and files in [src/hf_denseworld_115k](../../../src/hf_denseworld_115k/README.md), the data section and tables of the workshop drafts ([sec_data.tex](../../v4_AAAI_workshop/common/sec_data.tex), [tab_cities.tex](../../v4_AAAI_workshop/common/tab_cities.tex), [tab_composition.tex](../../v4_AAAI_workshop/common/tab_composition.tex), [numbers.tex](../../v4_AAAI_workshop/common/numbers.tex)), the tag file and m10 segment summary on the outputs repository, the v0 human check result ([json](../../v4_AAAI_workshop/common/results/human_label_check_yesno.json)), and the release list next to this file ([clip_timestamps.csv](clip_timestamps.csv)).

## 1. Motivation

**For what purpose was the dataset created?** To study video world models (JEPA) in populous, crowded and chaotic Global South street scenes: soft spatial boundaries, very mixed road users, persistent occlusion and fast social negotiation (release card). The paper uses it to measure what continual adaptation of a video world model gains and costs under this distribution shift; against BDD100K and nuScenes clips grouped by the same scene types it has more road users per clip and a larger share of pixels covered by them on each of the six types compared.

**Who created the dataset, on behalf of which entity?** Withheld during anonymous review (release card: "Citation withheld during anonymous review"). **Owner to confirm** the creators and affiliations for the camera-ready card.

**Who funded the creation?** Not stated in the repository. **Owner to confirm.**

## 2. Composition

**What do the instances represent?** Short street video clips cut from public long-form YouTube videos. The release ships no video: each instance is a row of the clip manifest (`clips.csv`: clip key, section, YouTube id, clip index, encoded duration) plus the source list (`sources.json`) and a deterministic rebuild script (`reconstruct.py`).

**How many instances?** 115,687 clips, 275.8 hours, from 714 source videos in 22 cities (6 tier-1 cities, 15 tier-2 cities and Goa) and 3 monument sites. Clips run 4 to 14 s, median 9.3 s; 99.8% are under 10.5 s. Every clip's source is one YouTube id, and every source video belongs to one city and one capture mode.

| Capture mode | Clips | Hours | Videos | Cities |
|---|---:|---:|---:|---:|
| Walk-through | 69,845 | 163.6 | 301 | 22 |
| Drive-through | 32,185 | 78.6 | 209 | 21 |
| Rain | 7,215 | 18.0 | 88 | 15 |
| Aerial (drone) | 5,947 | 14.2 | 112 | 21 |
| Heritage site | 495 | 1.3 | 4 | 3 |

Per-city counts are in Table `tab:cities` of the drafts and in `data/data_prep/city_matrix.json` of the release. The largest city, Kolkata, holds 25,078 clips (21.7%); the smallest, Bhopal, 958. City labels follow the curated source list, which groups metro areas under one name (for example, the Delhi drive tours include Noida and Gurugram).

**Is it a sample of a larger set?** Yes: it covers every clip cut from a hand-curated list of 714 YouTube videos (4K walking, driving, drone and rain tours per city, `src/utils/YT_videos_raw.json`). It is not a random sample of Indian street video; the list favours tourist-style 4K tours. **Owner to confirm** how the list was searched and filtered (queries, date range, exclusion rules), which the repository does not record.

**What data does each instance consist of?** In the release: the manifest row and its source's YouTube id, URL, title and collection category. The rebuilt clip is 480p H.264 video with AAC audio. Research annotations exist for every clip on the outputs repository but are not part of the release card's file list: vision-language tags (Qwen3-VL-8B-Instruct, prompt v1.0: scene type, time of day, weather, crowd and traffic density, traffic mix, road layout and more) and automatic road-user masks (Grounding DINO base and SAM 3.1, 17 road-user categories, 16 evenly spaced frames per clip). **Owner to confirm** which annotations ship with the benchmark release.

**Is there a label or target?** No single target. Tag distributions over all clips: day 87.2%, night 12.8%; clear 71.1%, rain 10.9%, cloudy 10.6%, overcast 6.5%, fog 0.9%; crowd density low 49.6%, medium 28.0%, high 22.4%. The evaluation suite derives its probe labels from per-clip annotations (motion classes from RAFT optical flow, scene attributes from the tags).

**Is any information missing?** Source videos that are deleted or made private can no longer be rebuilt; `reconstruct.py --verify-only` reports the shortfall. Three long videos (`DFQO7Zn-KM4`, `DIYHkv1_J8I`, `fSJyt3XUcmE`, 3,845 clips) list their clips from index 1000 on under a "chunk" id equal to the clip index; the release card says these three were cut in fixed windows, but the manifest shows contiguous clip indexes 0 to n-1, so the windowing could not be confirmed from the repository. **Owner to confirm.**

**Are relationships between instances explicit?** Yes: clips of one source video share `base_video_id` and are ordered by `clip_index`; consecutive clips are contiguous in the source.

**Are there recommended splits?**
* Clip-level split of the full corpus used for the 115k models: 86,831 training, 909 validation and 27,947 test clips.
* Video-disjoint held-out test for the 1B models trained on the 10k subset: 1,702 clips from 136 source videos no training or validation clip came from (`src/utils/video_heldout_split.py`).
* City-disjoint split for a city held-out retrain (`src/utils/city_heldout_split.py`, seed 42, target share 0.15 within 0.01): Hyderabad, Indore, Lucknow, Mysuru (with the Mysore Palace site) and Pune are held out. The held-out side covers all five capture modes and both city tiers; its evaluation subset caps each source video at 15 clips (2,211 clips).

| Side | Cities | Clips | Videos | Hours |
|---|---:|---:|---:|---:|
| Held out | 5 | 16,460 | 153 | 39.7 |
| Train | 17 | 99,227 | 561 | 236.0 |

**Are there errors, noise or redundancies?** The tags and masks are automatic. In a human check of 100 automatic road-user pairs (3 raters, yes or no), raters judged 88% of candidate pairs to be two different real road users and 70% [58, 80] of candidate pairs to interact, against 46% of near-miss pairs and 31% of far pairs; Fleiss kappa was 0.79 for the interaction question and 0.65 for the road-user question. Clip boundaries come from automatic scene detection. Adjacent clips of one video show the same street seconds apart, so clips are not independent.

**Is the dataset self-contained?** No. It links to YouTube; the videos stay with their uploaders under YouTube's Terms of Service, and the rebuild needs each video to remain available. No archival copy is promised by the release.

**Does it contain confidential data?** No: every source is a public YouTube video.

**Does it contain content that might be offensive or distressing?** Not known; the sources are city tours. **Owner to confirm** whether any screening was done.

**Does it relate to people?** Yes. The automatic masks find a road user in 93.4% of the clips and a person (pedestrian, person, vendor or policeman) in 83.0%; faces and licence plates are visible in the source videos (the paper's figures blur them). The release ships no frames and no person-level labels; the road-user masks mark people as a category with no identity.

**Does it identify subpopulations?** No demographic labels exist.

**Is it possible to identify individuals?** Possibly, from faces or plates in the rebuilt video. The people filmed did not consent individually (paper, responsible-use paragraph).

**Does it contain sensitive data?** Clips show public religious and heritage places (the tags include ghat and heritage scene types) and street life; no sensitive attribute is labelled.

## 3. Collection process

**How was the data acquired?** Each source video was downloaded from YouTube at 480p with yt-dlp, from the curated list described in Section 2.

**What mechanisms were used?** yt-dlp for download; PySceneDetect `ContentDetector` (threshold 15.0) for shot boundaries; a greedy split into contiguous 4 to 10 s clips at scene boundaries (the last clip of a video absorbs a remainder under 4 s, hence clips up to 14 s); ffmpeg libx264 CRF 28 with AAC 128k for encoding. `reconstruct.py` mirrors these constants and rebuilds the clips.

**Sampling strategy?** All clips of every listed video are kept; no clip-level filtering.

**Who was involved in collection, and how were they compensated?** The authors curated the list and ran the pipeline. The v0 human check used three raters outside the project. **Owner to confirm** rater recruitment and compensation.

**Over what timeframe was the data collected?** 134 of the 714 source titles name a year, from 2020 to 2026; the tags were written between 2026-03-31 and 2026-04-01 (UTC). **Owner to confirm** the download dates.

**Were ethical review processes conducted?** Not recorded in the repository. **Owner to confirm** (IRB review or exemption).

**Was data collected from the individuals directly?** No; from third-party uploads on YouTube.

**Were the individuals notified, and did they consent?** No individual notice or consent (paper). **Owner to confirm** whether any uploader was contacted.

**Was an analysis of the potential impact on data subjects conducted?** Not recorded. The release is metadata-only so that a creator who deletes a video removes it from every rebuild. **Owner to confirm.**

## 4. Preprocessing, cleaning, labelling

**Was any preprocessing done?** Shot detection, splitting and re-encoding as in Section 3. For research use, every clip was also tagged by Qwen3-VL-8B-Instruct and segmented by Grounding DINO base (box threshold 0.15, text threshold 0.12, as the 10k-subset run summary records; the merged summary of the full run does not repeat the settings) with SAM 3.1 tracking; two road users whose centres stay within a fifth of the frame width for 4 consecutive sampled frames form a candidate interaction.

**Was the raw data saved?** The raw downloads are not distributed. The release keeps the source list and per-clip durations, which with `reconstruct.py` regenerate the clips.

**Clip timestamps.** The release list [clip_timestamps.csv](clip_timestamps.csv) (written by `src/utils/release_timestamps.py`) gives, per clip, the YouTube id, clip index and approximate start and end second in the source video, joined to `clips.csv` on (`base_video_id`, `clip_index`). Starts are the running sum of the earlier clips' encoded durations, the rule the v0 rating links used. Encodes are quantised to whole frames (a 10 s cut is stored as 10.01 s at 29.97 fps), so starts drift forward along a video; the bound per video, the sum of encode overruns past 10 s on non-last clips, has median 0.00 s, 95th percentile 1.14 s and maximum 4.86 s, and 245 of 714 videos have any overrun. Rows of the three long videos above carry basis `cumsum_unverified`; all others carry `cumsum`. `reconstruct.py` rebuilds the exact boundaries.

**Is the software available?** Yes: `reconstruct.py` in the release, and the full pipeline in this repository (`src/m01_download.py`, `src/m02_scene_detect.py`, `src/m04_vlm_tag.py`, `src/m10_sam_segment.py`).

## 5. Uses

**Has the dataset been used already?** For the FactorJEPA study: continual adaptation of V-JEPA 2.1 (1B and 2B) on the corpus, evaluated with probe and predictor metrics on its test splits, with retention measured on Western city tours (`configs/western_ref.yaml`) and density compared against BDD100K and nuScenes clips.

**Is there a repository of papers using it?** Not yet. **Owner to confirm** where one will live.

**What other tasks could it serve?** Evaluating video world models and video representations in dense mixed traffic; road-user forecasting; density-stratified analysis of prediction error; scene-type and city generalisation through the city-disjoint split.

**Is there anything about composition or collection that might affect future uses?** The corpus is skewed toward walk-through capture (60% of clips), daytime (87%), tier-1 cities (59% of clips; Kolkata alone 21.7%) and 4K tourist-style tours; it is not a representative sample of Indian roads. The automatic tags and masks carry the error rates above. Timestamps are approximate.

**Are there tasks it should not be used for?** Research on aggregate street behaviour only, not on individuals (paper). It should not be used to identify, track or re-identify people or vehicles, for face or plate recognition, or for surveillance. **Owner to confirm** the exact prohibited-use wording for the card.

## 6. Distribution

**How is it distributed?** As a metadata-only Hugging Face dataset, [denseworld-115k](https://huggingface.co/datasets/anonymousML123/denseworld-115k): `README.md`, `requirements.txt`, `reconstruct.py`, `sources.json`, `clips.csv` and `data/data_prep/` (`clip_durations.json`, `city_matrix.json`, `word_frequency.json`). The release list and this datasheet are new and not yet on the dataset page. **Owner to confirm** that they, and the city-disjoint split files, join the release.

**When?** Public now under an anonymous account for review. **Owner to confirm** the post-review host and account.

**Under what licence?** The release card states CC BY 4.0 for the metadata and the code in the dataset repository; the videos are not covered and remain the property of their uploaders under YouTube's Terms of Service. **Owner to confirm** whether `reconstruct.py` should also carry a software licence (CC BY 4.0 is not written for code).

**Have third parties imposed restrictions?** YouTube's Terms of Service govern the videos and their download; the release ships no video for that reason.

**Do export controls or other regulatory restrictions apply?** None known. **Owner to confirm.**

## 7. Maintenance

**Who maintains the dataset?** The authors, anonymous during review. **Owner to confirm** the named maintainer.

**How can the maintainer be contacted?** Through issues on the Hugging Face dataset repository (release card). **Owner to confirm** a contact address for after the review.

**Is there an erratum?** None yet.

**Will the dataset be updated?** A rights holder can ask, through an issue on the dataset repository, for a source to be removed from `sources.json`, and the maintainers will remove it (release card). Sources that vanish from YouTube drop out of rebuilds automatically. **Owner to confirm** a versioning scheme so results can name the source list they used.

**Are there limits on retention of data about people?** The release holds no person data beyond what the public videos show; removal of a video by its creator removes it from every rebuild.

**Will older versions remain available?** **Owner to confirm.**

**Can others contribute?** **Owner to confirm.**

## Open owner questions

1. Creators, affiliations and funding for the camera-ready card.
2. How the source list was searched and filtered.
3. Which research annotations (tags, masks, probe labels, human ratings, split files) ship with the benchmark.
4. Whether the three long videos were really cut in fixed windows (the manifest suggests one contiguous split).
5. Rater recruitment and compensation for the human checks.
6. Download dates.
7. Ethics review (IRB) status, and whether any uploader was contacted.
8. Content screening for offensive material.
9. Prohibited-use wording for the card.
10. A software licence for `reconstruct.py` next to CC BY 4.0 for the metadata.
11. Post-review host, maintainer, contact address, versioning, older versions and contributions.
12. Export or regulatory restrictions.
