"""Write the ICWM 2027 draft's number macros (ICML 2027 until Dec 25 2026, hence the file name) and its two generated tables from the saved results.

    /usr/bin/python3 -I overleaf/v7_ICWM_2027/draft/tools/gen_numbers_icml.py

Outputs (next to 0_main.tex; never edit them by hand):
  numbers_icml.tex   one \\newcommand per number the ICML draft states that common/numbers.tex does not, each with a
                     source comment naming the JSON file and field
  tab_diagnosis.tex  13 diagnostics, FactorJEPA against its strongest rival at 2B 10k, 1B 10k and 1B 115k
  tab_ladder.tex     plain continued pretraining, RAW and FactorJEPA (the controlled ladder) with seed means, Ours minus
                     RAW by crowd density and the four models on the Western reference clips

Inputs: overleaf/v4_AAAI_workshop/common/results/*.json (shared with the workshop drafts, read only),
overleaf/v7_ICWM_2027/release/ (city split, H1 sample) and data/diag13_eval_metrics.json (the 12 non-Motion rows of
the diagnosis table, copied from eval_metrics.json on the outputs repository). Motion cosine is always the
encoder-only value (owner decision Thu Dec 3 2026, plan row N32): common/results/motion_cos_encoder_only.json.
Macro names follow common/numbers.tex (\\n + CamelCase, number words instead of digits) with the prefix \\nIc so
they never clash with a shared macro.
"""
import csv
import json
import math
import re
from pathlib import Path

import yaml

DRAFT = Path(__file__).resolve().parents[1]
OVERLEAF = DRAFT.parents[1]
RES = OVERLEAF / "v4_AAAI_workshop/common/results"
REL = OVERLEAF / "v7_ICWM_2027/release"
RES_REL = "common/results"  # how sources are named in the comments

OURS = "surgical_3stage_DI_diheavy_encoder"
RAW = "surgery_raw_encoder"
PLAIN = "pretrain_encoder"
LORA = "peft_lora_encoder"
RAND = "surgical_3stage_DI_randview_encoder"
LETTER = {"frozen": "Z", "full_ft_encoder": "F", "pretrain_encoder": "C", "peft_lora_encoder": "L",
          "peft_dora_encoder": "D", "lpft_encoder": "P", "surgical_autorgn_encoder": "A"}

MACROS = []  # (name, value, source)


def load(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing input {path}")
    return json.loads(path.read_text())


def mac(name: str, value: str, source: str):
    if not re.fullmatch(r"nIc[A-Za-z]+", name):
        raise ValueError(f"macro name {name!r} must be \\nIc + letters")
    if any(n == name for n, _, _ in MACROS):
        raise ValueError(f"macro {name} defined twice")
    MACROS.append((name, value, source))


def num(x: float, nd: int, sign: bool = False) -> str:
    """LaTeX number: minus as $-$, optional explicit plus."""
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return "$-$" + s
    return ("+" + s) if sign else s


def pct(x: float, nd: int = 1) -> str:
    return f"{abs(x):.{nd}f}\\%"


def ci(lo: float, hi: float, nd: int, sign: bool = True) -> str:
    return f"{num(lo, nd, sign)} to {num(hi, nd, sign)}"


def thousands(n: int) -> str:
    return f"{n:,}"


# ---------------------------------------------------------------- Motion cosine, encoder features only (N32)
E = load(RES / "motion_cos_encoder_only.json")
EF = f"{RES_REL}/motion_cos_encoder_only.json"
SCALES = {"TwoB": "2B10k", "OneB": "1B10k", "Full": "1B115k"}
mot_rival = {}
for word, key in SCALES.items():
    r = E["rivals"][key]["new"]
    mac(f"nIcMotOurs{word}", num(r["ours_mean"], 3), f"{EF} rivals.{key}.new.ours_mean")
    mac(f"nIcMotRiv{word}", num(r["best_rival_mean"], 3), f"{EF} rivals.{key}.new.best_rival_mean ({r['best_rival']})")
    mot_rival[word] = (r["ours_mean"], r["best_rival_mean"], r["best_rival"])
mac("nIcMotFrozenFull", num(E["sets"]["1B115k"]["arms"]["frozen"]["encoder_only"]["mean"], 3),
    f"{EF} sets.1B115k.arms.frozen.encoder_only.mean")


def epair(set_key: str, a: str, b: str) -> dict:
    hits = [p for p in E["pairs"] if p["set"] == set_key and p["a"] == a and p["b"] == b]
    if len(hits) != 1:
        raise KeyError(f"{EF}: expected one pair {set_key} {a}->{b}, found {len(hits)}")
    return hits[0]["new"]


p = epair("1B115k", LORA, OURS)
mac("nIcFullMotDelta", num(p["delta_mean"], 4, True), f"{EF} pairs[1B115k {LORA} -> {OURS}].new.delta_mean")
mac("nIcFullMotPct", pct(p["relative_pct"]), f"{EF} same pair .new.relative_pct")
mac("nIcFullMotCI", ci(*p["video_clustered"], 4), f"{EF} same pair .new.video_clustered ({p['n_videos']} source videos)")
p = epair("western", PLAIN, OURS)
mac("nIcWestOursPlainMotPct", pct(p["relative_pct"]), f"{EF} pairs[western {PLAIN} -> {OURS}].new.relative_pct")
mac("nIcRhoMot", num(E["rank_corr"]["2B_vs_1B"]["new"]["spearman_rho"], 3),
    f"{EF} rank_corr.2B_vs_1B.new.spearman_rho")

# ---------------------------------------------------------------- diagnosis table (13 rows)
DG = load(DRAFT / "data/diag13_eval_metrics.json")
DGF = "data/diag13_eval_metrics.json"
ROWS = [  # (macro word, key, label, lower is better)
    ("Fut", "fut", "Future-frame L1 ($\\downarrow$)", True),
    ("Fwd", "causal", "Forward L1 ($\\downarrow$)", True),
    ("Mask", "maskratio", "Mask-ratio slope ($\\downarrow$)", True),
    ("Mot", None, "Motion cosine ($\\uparrow$)", False),
    ("Order", "tov", "temporal order ($\\uparrow$)", False),
    ("Pace", "pace", "pace ($\\uparrow$)", False),
    ("Act", "act", "action top-1 ($\\uparrow$)", False),
    ("Arrow", "aot", "arrow of time ($\\uparrow$)", False),
    ("Tau", "tcc_tau", "TCC $\\tau$ ($\\uparrow$)", False),
    ("Expo", "teacher_free", "exposure bias ($\\downarrow$)", True),
    ("Drift", "rollout", "rollout drift ($\\downarrow$)", True),
    ("Horizon", "tdist", "L1 vs $\\Delta t$ ($\\downarrow$)", True),
    ("Cycle", "tcc_cycle", "TCC cycle error ($\\downarrow$)", True),
]
diag_cells = {}  # (row, scale) -> (word, scale, rival letter, ours_better or None)
coh_cells, coh_rival, coh_zc = 0, 0, 0  # the nine coherence rows: cells, cells the rival wins, won by Z or C
for i, (word, key, _, low) in enumerate(ROWS):
    for sc in SCALES:
        if key is None:
            ours, riv, arm = mot_rival[sc]
            src = f"{EF} rivals.{SCALES[sc]}.new"
        else:
            vals = DG["values"][sc]
            ours = vals[OURS][key]
            cand = {a: v[key] for a, v in vals.items() if a != OURS and key in v}
            arm = (min if low else max)(cand, key=cand.get)
            riv = cand[arm]
            src = f"{DGF} values.{sc}.<arm>.{key} (best of {len(cand)} rivals: {arm})"
        o, r = num(ours, 3), num(riv, 3)
        mac(f"nIcDiag{word}{sc}Ours", o, src)
        mac(f"nIcDiag{word}{sc}Riv", r, src)
        better = None if o == r else ((float(o) < float(r)) == low)  # on the printed (rounded) values, as the bold
        if i >= 4:
            coh_cells += 1
            coh_rival += better is False
            coh_zc += better is False and LETTER[arm] in ("Z", "C")
        diag_cells[(word, sc)] = (word, sc, LETTER[arm], better)
src = "diagnosis table, nine coherence rows x three scales, counted by this script on the printed values"
mac("nIcCohCells", str(coh_cells), src + " (cells)")
mac("nIcCohRival", str(coh_rival), src + " (rival better)")
mac("nIcCohFrozenPlain", str(coh_zc), src + " (rival better and it is the frozen backbone or plain continued pretraining)")
# N36 (Wed Dec 23 2026): the same 27 cells recounted with paired intervals over source videos (separated cells only)
NR = load(RES / "stats_reanalysis_1B10k_heldout.json")
nrc = NR["part1_recount"]["coherence"]
if nrc["cells"] != coh_cells:
    raise RuntimeError(f"N36 recount covers {nrc['cells']} coherence cells, the printed table {coh_cells}")
src = "common/results/stats_reanalysis_1B10k_heldout.json part1_recount.coherence"
mac("nIcCohRivalSep", str(nrc["rival_better_separated"]), src + ".rival_better_separated (video-clustered intervals)")
mac("nIcCohFrozenPlainSep", str(nrc["rival_better_separated_frozen_or_plain"]), src + ".rival_better_separated_frozen_or_plain")
# N39 (Wed Dec 23 2026): M1 as a general finding, every method pair x diagnostic with paired seeds
MG = load(RES / "m1_general_1B10k_heldout.json")
mga, mgp = MG["summary"]["all"], MG["published_check"]["summary"]
src = "common/results/m1_general_1B10k_heldout.json summary.all"
mac("nIcGenComparisons", str(mga["comparisons"]), src + ".comparisons")
mac("nIcGenPairs", str(MG["grid_size"]["pairs"]), "common/results/m1_general_1B10k_heldout.json grid_size.pairs")
mac("nIcGenFlip", str(mga["a_one_seed_flip"]["count"]), src + ".a_one_seed_flip.count (a one-seed interval excludes zero, the seed interval does not)")
mac("nIcGenSignChange", str(mga["b_sign_change"]["count"]), src + ".b_sign_change.count")
mac("nIcGenSeedExcl", str(mga["seed_interval_excludes_zero"]["count"]), src + ".seed_interval_excludes_zero.count")
mac("nIcGenFdr", str(mga["survive_bh_fdr"]["count"]), src + ".survive_bh_fdr.count (Benjamini-Hochberg, q " + str(MG["fdr_q"]) + ")")
mac("nIcGenSeedShareMed", pct(100 * mga["seed_share_median"], 1), src + ".seed_share_median")
src = "common/results/m1_general_1B10k_heldout.json published_check.summary (MultiBERTs)"
mac("nIcGenPubFlip", str(mgp["a_one_seed_flip"]["count"]), src + ".a_one_seed_flip.count")
mac("nIcGenPubN", str(mgp["a_one_seed_flip"]["of"]), src + ".a_one_seed_flip.of")

# ---------------------------------------------------------------- ladder table
L2 = load(RES / "vjepa_2_1_vitG_2B.json")
L1 = load(RES / "vjepa_2_1_vitg_1B.json")
HV = load(RES / "heldout_video_1B10k_paired.json")
RV = load(RES / "randview_heldout_1B10k_paired.json")
# G2 (Fri Dec 11 2026): M1 now rests on 5 seeds of RAW and FactorJEPA (LoRA keeps seeds 1 to 3); the 3-seed split stays
# as the source of the 5-seed projection the text checks against the measurement.
M1 = load(RES / "m1_variance_split_1B10k_heldout_5seeds.json")
M1F = f"{RES_REL}/m1_variance_split_1B10k_heldout_5seeds.json"
M13 = load(RES / "m1_variance_split_1B10k_heldout.json")
M13F = f"{RES_REL}/m1_variance_split_1B10k_heldout.json"
ME = load(RES / "m1_variance_split_1B10k_heldout_5seeds_motion_enc.json")["metrics"]["motion_cos_encoder"]
MEF = f"{RES_REL}/m1_variance_split_1B10k_heldout_5seeds_motion_enc.json metrics.motion_cos_encoder"
ladder = []  # (block, label, word); values and sources live in the macros
n10k = {J["pairs"]["future"][f"{PLAIN}:{RAW}"]["clip_bca"]["n"] for J in (L2, L1)}
if len(n10k) != 1:
    raise RuntimeError(f"2B and 1B 10k test sets differ in size: {n10k}")
mac("nIcTenKTestClips", thousands(n10k.pop()), f"{RES_REL}/vjepa_2_1_vit{{G_2B,g_1B}}.json pairs.future.{PLAIN}:{RAW}.clip_bca.n")


def lad(block, label, word, fut, fwd, mask, mot, srcs):
    ladder.append((block, label, word))
    for col, v, nd, s in (("Fut", fut, 3, srcs[0]), ("Fwd", fwd, 3, srcs[1]), ("Mask", mask, 5, srcs[2]),
                          ("Mot", mot, 3, srcs[3])):
        mac(f"nIcLad{word}{col}", num(v, nd), s)


for blk, J, jf, setk, words in (("2B", L2, "vjepa_2_1_vitG_2B.json", "2B10k", "TwoB"),
                                ("1B", L1, "vjepa_2_1_vitg_1B.json", "1B10k", "OneB")):
    for arm, lab, w in ((PLAIN, "plain", "Plain"), (RAW, "RAW", "Raw"), (OURS, "Ours", "Ours")):
        lad(blk, lab, f"{w}{words}", J["means"]["future"][arm], J["means"]["causal"][arm], J["means"]["maskratio"][arm],
            E["sets"][setk]["arms"][arm]["encoder_only"]["mean"],
            [f"{RES_REL}/{jf} means.future.{arm}", f"{RES_REL}/{jf} means.causal.{arm}",
             f"{RES_REL}/{jf} means.maskratio.{arm}", f"{EF} sets.{setk}.arms.{arm}.encoder_only.mean"])
for arm, lab, w, J, jf in ((RAW, "RAW", "RawHeld", HV, "heldout_video_1B10k_paired.json"),
                           (OURS, "Ours", "OursHeld", HV, "heldout_video_1B10k_paired.json"),
                           (RAND, "random views", "RandHeld", RV, "randview_heldout_1B10k_paired.json")):
    lad("1B*", lab, w, J["means"]["future"][arm], J["means"]["forward"][arm], J["means"]["maskratio"][arm],
        E["sets"]["heldout"]["arms"][arm]["encoder_only"]["mean"],
        [f"{RES_REL}/{jf} means.future.{arm}", f"{RES_REL}/{jf} means.forward.{arm}",
         f"{RES_REL}/{jf} means.maskratio.{arm}", f"{EF} sets.heldout.arms.{arm}.encoder_only.mean"])
for fam, lab, w in (("RAW", "RAW, mean", "RawMean"), ("FactorJEPA", "Ours, mean", "OursMean"),
                    ("LoRA", "LoRA, mean", "LoraMean")):
    lad("1B*", lab, w, M1["metrics"]["future"]["families"][fam]["mean"],
        M1["metrics"]["forward"]["families"][fam]["mean"], M1["metrics"]["maskratio"]["families"][fam]["mean"],
        ME["families"][fam]["mean"],
        [f"{M1F} metrics.future.families.{fam}.mean", f"{M1F} metrics.forward.families.{fam}.mean",
         f"{M1F} metrics.maskratio.families.{fam}.mean", f"{MEF}.families.{fam}.mean"])
seeds_of = {fam: len(M1["metrics"]["future"]["families"][fam]["seed_means"]) for fam in ("RAW", "FactorJEPA", "LoRA")}
if seeds_of["RAW"] != seeds_of["FactorJEPA"]:
    raise RuntimeError(f"RAW and FactorJEPA seed counts differ: {seeds_of}")
mac("nIcOursSeeds", str(seeds_of["FactorJEPA"]), f"{M1F} metrics.future.families.FactorJEPA.seed_means (count)")
mac("nIcLoraSeeds", str(seeds_of["LoRA"]), f"{M1F} metrics.future.families.LoRA.seed_means (count)")
for col, key, nd in (("Fut", "future", 4), ("Fwd", "forward", 4), ("Mask", "maskratio", 4)):
    pr = M1["metrics"][key]["pairs"]["RAW:FactorJEPA"]["seed_level"]
    mac(f"nIcPair{col}", num(pr["mean"], nd, True), f"{M1F} metrics.{key}.pairs.\"RAW:FactorJEPA\".seed_level.mean")

# Ours minus RAW by tagged crowd density on the unseen-video clips, seed 1 (owner ask Mon Dec 7 2026: the ICML draft
# carries every finished ablation as a table; the workshop ladder has the same four rows). Video-clustered BCa per bin;
# Motion cosine on encoder features only (N32). A circle marks an interval that includes zero.
DS = load(RES / "density_split_1B10k_heldout.json")
DSF = f"{RES_REL}/density_split_1B10k_heldout.json"
DM = load(RES / "motion_cos_encoder_only_density_1B10k_heldout.json")
DMF = f"{RES_REL}/motion_cos_encoder_only_density_1B10k_heldout.json"
DPAIR = f"{RAW}:{OURS}"
density_rows = []  # (label, word)
for b, label, word in (("low", "crowd low$^{\\S}$", "Low"), ("med", "\\quad medium", "Med"),
                       ("high", "\\quad high", "High"), ("did", "\\quad high$-$low", "Diff")):
    density_rows.append((label, word))
    for col, key, J, jf in (("Fut", "future", DS, DSF), ("Fwd", "forward", DS, DSF), ("Mask", "maskratio", DS, DSF),
                            ("Mot", "motion_cos", DM, DMF)):
        pr = J["fields"]["crowd_density"]["pairs"][key][DPAIR]
        cell, path = ((pr["did_high_minus_low"], "did_high_minus_low") if b == "did"
                      else (pr["per_bin"][b]["cluster_bca"], f"per_bin.{b}.cluster_bca"))
        circ = "" if cell["excludes_zero"] else "$^{\\circ}$"
        mac(f"nIcDens{word}{col}", num(cell["mean"], 4, True) + circ,
            f'{jf} fields.crowd_density.pairs.{key}."{DPAIR}".{path}.mean (excludes_zero {cell["excludes_zero"]})')

# Western reference clips, the four 1B models scored there (seed 1)
WP = load(RES / "western_1B10k_paired.json")
WPF = f"{RES_REL}/western_1B10k_paired.json"
for arm, lab, w in ((PLAIN, "plain", "PlainWest"), (RAW, "RAW", "RawWest"), (OURS, "Ours", "OursWest"),
                    (LORA, "LoRA", "LoraWest")):
    lad("1B+", lab, w, WP["means"]["western"]["future"][arm], WP["means"]["western"]["forward"][arm],
        WP["means"]["western"]["maskratio"][arm], E["sets"]["western"]["arms"][arm]["encoder_only"]["mean"],
        [f"{WPF} means.western.future.{arm}", f"{WPF} means.western.forward.{arm}",
         f"{WPF} means.western.maskratio.{arm}", f"{EF} sets.western.arms.{arm}.encoder_only.mean"])

# ---------------------------------------------------------------- M1 variance split (1B 10k, unseen videos, 3 seeds)
mk = M1["metrics"]["maskratio"]["pairs"]["RAW:FactorJEPA"]
base = f'{M1F} metrics.maskratio.pairs."RAW:FactorJEPA"'
mac("nIcMOneSeedSD", num(mk["one_seed_view"]["seed_sd_of_delta"], 4), f"{base}.one_seed_view.seed_sd_of_delta")
mac("nIcMOneVideoSE", num(mk["one_seed_view"]["video_se_one_seed"], 5), f"{base}.one_seed_view.video_se_one_seed")
mac("nIcMOneSeedShare", pct(100 * mk["anova"]["shares_of_var_grand_mean"]["seed"]),
    f"{base}.anova.shares_of_var_grand_mean.seed")
mac("nIcMOneLeftOut", pct(100 * mk["one_seed_view"]["share_left_out_by_one_seed"]),
    f"{base}.one_seed_view.share_left_out_by_one_seed")
mac("nIcMOneHalfTen", num(mk["half_width_at_seeds"]["10"], 4), f"{base}.half_width_at_seeds.10")
mac("nIcMOneAnovaCI", ci(*mk["anova"]["ci_seeds_and_videos_random"], 4), f"{base}.anova.ci_seeds_and_videos_random")
mac("nIcMOneRatio", num(mk["one_seed_view"]["seed_sd_over_video_se"], 0), f"{base}.one_seed_view.seed_sd_over_video_se")
mac("nIcMOneSeeds", str(mk["seeds_needed_to_exclude_zero"]), f"{base}.seeds_needed_to_exclude_zero")
mac("nIcMOneMaskCI", ci(*mk["seed_level"]["t_ci"], 4), f"{base}.seed_level.t_ci")
if mk["seed_level"]["t_ci"][0] < 0 < mk["seed_level"]["t_ci"][1]:
    pass
else:
    raise RuntimeError("the 5-seed Mask-ratio interval now excludes zero; the M1 text says it includes zero")
half = (mk["seed_level"]["t_ci"][1] - mk["seed_level"]["t_ci"][0]) / 2
mac("nIcMOneHalfMeas", num(half, 4), f"{base}.seed_level.t_ci (half its width)")
q3 = M13["metrics"]["maskratio"]["pairs"]["RAW:FactorJEPA"]
mac("nIcMOneHalfFivePred", num(q3["half_width_at_seeds"]["5"], 4),
    f'{M13F} metrics.maskratio.pairs."RAW:FactorJEPA".half_width_at_seeds.5 (projected from 3 seeds)')
mac("nIcMOneSeedsPred", str(q3["seeds_needed_to_exclude_zero"]),
    f'{M13F} metrics.maskratio.pairs."RAW:FactorJEPA".seeds_needed_to_exclude_zero (from 3 seeds)')
WORDS = ["One", "Two", "Three", "Four", "Five"]
ps = mk["per_seed"]
for i, s in enumerate(ps):
    mac(f"nIcSeedMask{WORDS[i]}", num(s["delta_mean"], 4, True), f"{base}.per_seed[{i}].delta_mean")
mac("nIcSeedMaskOneCI", ci(*ps[0]["video_clustered"], 4), f"{base}.per_seed[0].video_clustered")
if not all(s["video_clustered"][0] > 0 or s["video_clustered"][1] < 0 for s in ps):
    raise RuntimeError("a one-seed Mask-ratio video interval now includes zero; the text says each excludes zero")
neg = sum(s["delta_mean"] < 0 for s in ps)
NUMW = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
mac("nIcSeedMaskNeg", NUMW[neg], f"{base}.per_seed[*].delta_mean < 0 (count)")
mac("nIcSeedMaskPos", NUMW[len(ps) - neg], f"{base}.per_seed[*].delta_mean > 0 (count)")
for col, key in (("Fut", "future"), ("Fwd", "forward")):
    q = M1["metrics"][key]["pairs"]["RAW:FactorJEPA"]
    b = f'{M1F} metrics.{key}.pairs."RAW:FactorJEPA"'
    mac(f"nIcMOne{col}Ratio", num(q["one_seed_view"]["seed_sd_over_video_se"], 1), f"{b}.one_seed_view.seed_sd_over_video_se")
    mac(f"nIcMOne{col}CI", ci(*q["seed_level"]["t_ci"], 4), f"{b}.seed_level.t_ci")
    mac(f"nIcMOne{col}Seeds", str(q["seeds_needed_to_exclude_zero"]), f"{b}.seeds_needed_to_exclude_zero")
    mac(f"nIcMOne{col}Worse", NUMW[sum(s["delta_mean"] > 0 for s in q["per_seed"])], f"{b}.per_seed[*].delta_mean > 0 (count)")
fut, fwd = (M1["metrics"][k]["pairs"]["RAW:FactorJEPA"]["seed_level"]["t_ci"] for k in ("future", "forward"))
if not (fut[0] < 0 < fut[1] and fwd[0] > 0):
    raise RuntimeError("5-seed L1 intervals changed side: the text says Future-frame L1 includes zero, Forward L1 excludes it")
q = M1["metrics"]["maskratio"]["pairs"]["LoRA:FactorJEPA_seeds1to3"]
mac("nIcMOneLoraSeeds", str(q["seeds_needed_to_exclude_zero"]),
    f'{M1F} metrics.maskratio.pairs."LoRA:FactorJEPA_seeds1to3".seeds_needed_to_exclude_zero')
mp = ME["pairs"]["RAW:FactorJEPA"]
mac("nIcPairMot", num(mp["seed_level"]["mean"], 4, True), f'{MEF}.pairs."RAW:FactorJEPA".seed_level.mean')
mac("nIcPairMotCI", ci(*mp["seed_level"]["t_ci"], 4), f'{MEF}.pairs."RAW:FactorJEPA".seed_level.t_ci')
if not (all(s["delta_mean"] < 0 for s in mp["per_seed"]) and mp["seed_level"]["t_ci"][1] < 0):
    raise RuntimeError("encoder-only Motion cosine: a seed pair is no longer negative or the 5-seed interval includes zero")

# ---------------------------------------------------------------- G11 random views, seeds 1 to 3 (unseen videos)
RV3 = load(RES / "randview_3seeds_1B10k_heldout.json")
RV3F = f"{RES_REL}/randview_3seeds_1B10k_heldout.json"
fam_mask = RV3["metrics"]["maskratio"]["families"]
for pair, ref, word in (("RandView:FactorJEPA", "RandView", "OursRand"), ("RAW:RandView", "RAW", "RandRaw")):
    q = RV3["metrics"]["maskratio"]["pairs"][pair]
    b = f'{RV3F} metrics.maskratio.pairs."{pair}"'
    rel = [100 * s["delta_mean"] / m for s, m in zip(q["per_seed"], fam_mask[ref]["seed_means"])]
    mac(f"nIcRv{word}MaskPcts", ", ".join(num(r, 1, True) + "\\%" for r in rel),
        f"{b}.per_seed[*].delta_mean / families.{ref}.seed_means (percent)")
    mac(f"nIcRv{word}MaskPct", num(100 * q["seed_level"]["mean"] / fam_mask[ref]["mean"], 1, True) + "\\%",
        f"{b}.seed_level.mean / families.{ref}.mean (percent)")
    mac(f"nIcRv{word}MaskCI", ci(*q["seed_level"]["t_ci"], 4), f"{b}.seed_level.t_ci")
    if not q["seed_level"]["t_ci"][0] < 0 < q["seed_level"]["t_ci"][1]:
        raise RuntimeError(f"G11 {pair}: the 3-seed Mask-ratio interval now excludes zero; reword the random-view text")
q = RV3["metrics"]["forward"]["pairs"]["RAW:RandView"]
mac("nIcRvRandRawFwdCI", ci(*q["seed_level"]["t_ci"], 4), f'{RV3F} metrics.forward.pairs."RAW:RandView".seed_level.t_ci')
if q["seed_level"]["t_ci"][0] <= 0:
    raise RuntimeError("G11: random views no longer worse than RAW on Forward L1 with an interval above zero")

# ---------------------------------------------------------------- M2 paper gate on the G2 seed pairs (seeds 4 and 5)
WS = load(RES / "m2v2_heldout_seeds4_5.json")
WSF = f"{RES_REL}/m2v2_heldout_seeds4_5.json"
for c, w in (("C1", "COne"), ("C2", "CTwo")):
    cp = WS["claim"][c]["core_pairs"]
    mac(f"nIcMTwoSeed{w}", str(sum(v == "held" for v in cp.values())), f"{WSF} claim.{c}.core_pairs (held count)")
mac("nIcMTwoSeedPairs", str(len(WS["claim"]["C1"]["core_pairs"])), f"{WSF} claim.C1.core_pairs (count)")
if len({sum(v == "held" for v in WS["claim"][c]["core_pairs"].values()) for c in ("C1", "C2")}) != 1:
    raise RuntimeError("M2 seeds 4 and 5: C1 and C2 held in different numbers of pairs; the ablation table says 'each'")
if WS["claim"]["data_set_verdict"] != "survives":
    raise RuntimeError(f"M2 on the seed 4 and 5 pairs: {WS['claim']['data_set_verdict']}; the text says it survives")

# ---------------------------------------------------------------- one-seed effects at 2B and at 115k (N15, T2)
S2 = load(RES / "m1_one_seed_2B10k.json")
S2F = f"{RES_REL}/m1_one_seed_2B10k.json"
q = S2["metrics"]["maskratio"]["pairs"]["RAW:FactorJEPA"]
mac("nIcTwoBMaskCI", ci(*q["video_clustered"], 4), f'{S2F} metrics.maskratio.pairs."RAW:FactorJEPA".video_clustered')
mac("nIcTwoBMaskProjCI", ci(*q["seed_reference_1B10k"]["projected_interval_with_seed_term"], 4),
    f'{S2F} same pair .seed_reference_1B10k.projected_interval_with_seed_term')
SF = load(RES / "m1_one_seed_1B115k.json")
SFF = f"{RES_REL}/m1_one_seed_1B115k.json"
mac("nIcFullClips", thousands(SF["metrics"]["future"]["arm_n_clips"]["FactorJEPA"]),
    f"{SFF} metrics.future.arm_n_clips.FactorJEPA")
for col, key in (("Fut", "future"), ("Fwd", "forward"), ("Mask", "maskratio")):
    q = SF["metrics"][key]["pairs"]["LoRA:FactorJEPA"]
    b = f'{SFF} metrics.{key}.pairs."LoRA:FactorJEPA"'
    v = q["video_clustered_source_id"]
    mac(f"nIcFull{col}Delta", num(q["delta_mean"], 4, True), f"{b}.delta_mean")
    mac(f"nIcFull{col}Pct", pct(q["relative_pct"]), f"{b}.relative_pct")
    mac(f"nIcFull{col}CI", ci(*v["ci"], 4), f"{b}.video_clustered_source_id.ci")
    if key == "maskratio":
        r = q["seed_reference_1B10k"]
        mac("nIcFullMaskSeedSDs", num(r["abs_delta_in_seed_sds"], 1), f"{b}.seed_reference_1B10k.abs_delta_in_seed_sds")
        mac("nIcFullMaskProjCI", ci(*r["projected_interval_with_seed_term"], 4),
            f"{b}.seed_reference_1B10k.projected_interval_with_seed_term")
mac("nIcFullVideos", str(SF["metrics"]["future"]["pairs"]["LoRA:FactorJEPA"]["video_clustered_source_id"]["n_videos"]),
    f'{SFF} metrics.future.pairs."LoRA:FactorJEPA".video_clustered_source_id.n_videos')

# ---------------------------------------------------------------- M2: first preregistered account (L1 median shrinkage)
held_p34, n_p34, held_p1, n_p1 = 0, 0, 0, 0
for f in ("m2_shrinkage_1B10k_heldout.json", "m2_shrinkage_2B10k.json", "m2_shrinkage_1B115k.json"):
    for s in load(RES / f)["summary"]:
        if s["predicted"].startswith("none"):
            continue
        if s["test"] in ("P3", "P4"):
            n_p34 += 1
            held_p34 += s["verdict"] == "held"
        if s["test"] == "P1":
            n_p1 += 1
            held_p1 += s["verdict"] == "held"
src = f"{RES_REL}/m2_shrinkage_{{1B10k_heldout,2B10k,1B115k}}.json summary[test].verdict, counted by this script"
mac("nIcMTwoPOneHeld", str(held_p1), src + " (P1 held)")
mac("nIcMTwoPOneTests", str(n_p1), src + " (P1 tests)")
mac("nIcMTwoPThreeFourHeld", str(held_p34), src + " (P3 and P4 held)")
mac("nIcMTwoPThreeFourTests", str(n_p34), src + " (P3 and P4 tests)")

# ---------------------------------------------------------------- M2 restated: contraction and motion structure (Western)
W = load(RES / "m2v2_western.json")
WF = f"{RES_REL}/m2v2_western.json"
c1 = sum(v == "held" for v in W["claim"]["C1"]["core_pairs"].values())
c2 = sum(v == "held" for v in W["claim"]["C2"]["core_pairs"].values())
mac("nIcMTwoWestCOne", str(c1), f"{WF} claim.C1.core_pairs (held count)")
mac("nIcMTwoWestCTwo", str(c2), f"{WF} claim.C2.core_pairs (held count)")
mac("nIcMTwoCorePairs", str(len(W["claim"]["C1"]["core_pairs"])), f"{WF} claim.C1.core_pairs (count)")
contra = [v for c in ("C1", "C2") for v in W["claim"][c]["core_pairs"].values() if "contradict" in v]
mac("nIcMTwoWestContra", str(len(contra)), f"{WF} claim.C1/C2.core_pairs (contradicted count)")


def wstat(pair, test):
    hits = [s for s in W["statistics"] if s["pair"] == pair and s["test"] == test]
    if len(hits) != 1:
        raise KeyError(f"{WF}: expected one statistic {pair} {test}, found {len(hits)}")
    return hits[0]


s = wstat("RAW:FactorJEPA", "C1")
mac("nIcMTwoWestDisp", num(s["value"], 4, True), f"{WF} statistics[RAW:FactorJEPA C1].value")
mac("nIcMTwoWestDispCI", ci(*s["video_clustered"], 4), f"{WF} statistics[RAW:FactorJEPA C1].video_clustered")
s = wstat("plain:LoRA", "C1")
mac("nIcMTwoWestLoraDisp", num(s["value"], 4, True), f"{WF} statistics[plain:LoRA C1].value")
s = wstat("plain:LoRA", "C2")
mac("nIcMTwoWestLoraMot", num(s["value"], 4, True), f"{WF} statistics[plain:LoRA C2].value")
mac("nIcMTwoWestLoraMotCI", ci(*s["video_clustered"], 4), f"{WF} statistics[plain:LoRA C2].video_clustered")

# ---------------------------------------------------------------- scene-type breakdown (N3; seed 1, video intervals)
SB = load(RES / "scene_breakdown_1B10k_heldout.json")
SBF = f"{RES_REL}/scene_breakdown_1B10k_heldout.json"
cnt = {"future": {}, "forward": {}, "maskratio": {}}
nb, best = 0, []
for split, v in SB["splits"].items():
    if split == "all":
        continue
    for b, info in v["bins"].items():
        if info.get("too_small"):
            continue
        nb += 1
        for met in cnt:
            pb = v["pairs"]["RAW:FactorJEPA"][met]["per_bin"][b]
            cnt[met][pb["seed1"]["verdict"]] = cnt[met].get(pb["seed1"]["verdict"], 0) + 1
        pb = v["pairs"]["RAW:FactorJEPA"]["maskratio"]["per_bin"][b]
        best.append((pb["seed1"]["mean"], split, b, pb["seeds"]["per_seed_means"]))
best.sort()
mac("nIcSceneBins", str(nb), f"{SBF} splits.*.bins (not too_small, 'all' excluded)")
mac("nIcSceneFwdWorse", str(cnt["forward"].get("B worse", 0)), f"{SBF} splits.*.pairs.RAW:FactorJEPA.forward seed1.verdict")
mac("nIcSceneFutWorse", str(cnt["future"].get("B worse", 0)), f"{SBF} splits.*.pairs.RAW:FactorJEPA.future seed1.verdict")
mac("nIcSceneMaskBetter", str(cnt["maskratio"].get("B better", 0)),
    f"{SBF} splits.*.pairs.RAW:FactorJEPA.maskratio seed1.verdict")
top = {(s, b): (m, ps) for m, s, b, ps in best[:2]}
for (split, b), word in ((("crowd_density", "high"), "Crowd"), (("scene_type", "market"), "Market")):
    if (split, b) not in top:
        raise RuntimeError(f"{split}={b} is no longer among the two largest Mask-ratio gains; reword the scene text")
    m, ps = top[(split, b)]
    mac(f"nIcSceneMask{word}", num(m, 4, True), f"{SBF} splits.{split}.pairs.RAW:FactorJEPA.maskratio.per_bin.{b}.seed1.mean")
    if not (ps[1] > 0 > ps[0]):
        raise RuntimeError(f"{split}={b}: seed 2 no longer flips the sign; the text says it does")

# ---------------------------------------------------------------- density axes 3 to 5 (N14)
DA = load(RES / "density_axes_denseworld115k.json")
DAF = f"{RES_REL}/density_axes_denseworld115k.json"
cp = DA["comparison_published"]
h = cp["heterogeneity"]
mac("nIcHetDw", num(h["denseworld_pooled_group_entropy_bits"]["all_clips"]["value"], 2),
    f"{DAF} comparison_published.heterogeneity.denseworld_pooled_group_entropy_bits.all_clips.value")
mac("nIcHetBdd", num(h["bdd100k_detection"]["entropy_bits"], 2),
    f"{DAF} comparison_published.heterogeneity.bdd100k_detection.entropy_bits")
mac("nIcHetBddMot", num(h["bdd100k_mot"]["entropy_bits"], 2), f"{DAF} comparison_published.heterogeneity.bdd100k_mot.entropy_bits")
mac("nIcHetNus", num(h["nuscenes"]["entropy_bits"], 2), f"{DAF} comparison_published.heterogeneity.nuscenes.entropy_bits")
t = cp["truncation"]
mac("nIcTruncDw", num(t["denseworld_pooled_agent_share"]["all_clips"]["value"], 2),
    f"{DAF} comparison_published.truncation.denseworld_pooled_agent_share.all_clips.value")
mac("nIcTruncBdd", num(t["bdd100k_detection_share"], 2), f"{DAF} comparison_published.truncation.bdd100k_detection_share")
mac("nIcTruncBddMot", num(t["bdd100k_mot_share"], 2), f"{DAF} comparison_published.truncation.bdd100k_mot_share")
mac("nIcClosePairs", num(cp["interaction_pressure"]["denseworld_close_pairs_per_frame"]["all_clips"]["value"], 1),
    f"{DAF} comparison_published.interaction_pressure.denseworld_close_pairs_per_frame.all_clips.value")
mac("nIcAgentClipShare", pct(100 * DA["summary"]["overall"]["share_clips_with_agents"]),
    f"{DAF} summary.overall.share_clips_with_agents")

# ---------------------------------------------------------------- O14 (N35): the same measurement on BDD100K and nuScenes
# Owner pick Mon Dec 28 2026 ("Rewrite to measured"): the density text and table state what the like-for-like run shows.
# Same detector, masks and rules on all three (the thresholds blocks must match); BDD100K and nuScenes hold drive clips
# only, so DENSEWORLD-115k enters with its drive-through clips (summary.by_capture_mode.drive of each file).
DENS = {"Dw": (DA, DAF)}
for key, fname in (("Bdd", "density_axes_bdd100k.json"), ("Nus", "density_axes_nuscenes.json")):
    DENS[key] = (load(RES / fname), f"{RES_REL}/{fname}")
for key, (d, _) in DENS.items():
    if d["thresholds"] != DA["thresholds"]:
        raise RuntimeError(f"{key}: the density thresholds differ from DENSEWORLD-115k's; the text says same rules")
for key in ("Bdd", "Nus"):
    if list(DENS[key][0]["summary"]["by_capture_mode"]) != ["drive"]:
        raise RuntimeError(f"{key}: expected drive clips only")
WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def word(n: int) -> str:
    if n not in WORD:
        raise ValueError(f"no word for {n}; extend WORD")
    return WORD[n]


def brk(lo: float, hi: float, nd: int) -> str:
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


# (row label, macro stem, path inside summary.by_capture_mode.drive, scale, decimals)
DENS_ROWS = [("road-user mix (bits)", "Mix", ("pooled_group_entropy_bits",), 1, 2),
             ("truncated agents (\\%)", "Trunc", ("pooled_agent_shares", "truncated_share"), 100, 1),
             ("occluded agents (\\%)", "Occ", ("pooled_agent_shares", "occluded_share"), 100, 1),
             ("close pairs per frame", "Close", ("clip_means", "close_pairs"), 1, 1)]
DENS_VAL = {}
for _, stem, path, scale, nd in DENS_ROWS:
    for key, (d, src) in DENS.items():
        x = d["summary"]["by_capture_mode"]["drive"]
        for p in path:
            x = x[p]
        DENS_VAL[(stem, key)] = (x["value"] * scale, x["ci_lo"] * scale, x["ci_hi"] * scale)
        v, lo, hi = DENS_VAL[(stem, key)]
        loc = f"{src} summary.by_capture_mode.drive.{'.'.join(path)}"
        mac(f"nIcDens{stem}{key}", num(v, nd), loc + ".value")
        mac(f"nIcDens{stem}{key}CI", brk(lo, hi, nd), loc + ".ci_lo, ci_hi (95%, source videos resampled)")


def apart(a, b):
    """True when interval a lies wholly above interval b."""
    return a[1] > b[2]


def overlap(a, b):
    return a[1] <= b[2] and b[1] <= a[2]


# the claims of the Density paragraph, refused when the data stop saying them
if not (apart(DENS_VAL[("Mix", "Dw")], DENS_VAL[("Mix", "Bdd")]) and apart(DENS_VAL[("Mix", "Dw")], DENS_VAL[("Mix", "Nus")])):
    raise RuntimeError("DENSEWORLD's road-user mix no longer lies above both driving sets")
if not (DENS_VAL[("Trunc", "Dw")][0] > DENS_VAL[("Trunc", "Bdd")][0] > DENS_VAL[("Trunc", "Nus")][0]):
    raise RuntimeError("truncated-agent order changed; the text says slightly more on DENSEWORLD")
if not (overlap(DENS_VAL[("Occ", "Dw")], DENS_VAL[("Occ", "Bdd")]) and overlap(DENS_VAL[("Occ", "Dw")], DENS_VAL[("Occ", "Nus")])):
    raise RuntimeError("occluded-agent intervals separate; the text says the three are alike")
if not (apart(DENS_VAL[("Close", "Bdd")], DENS_VAL[("Close", "Dw")]) and apart(DENS_VAL[("Close", "Dw")], DENS_VAL[("Close", "Nus")])):
    raise RuntimeError("close-pair order changed; the text says BDD100K above DENSEWORLD above nuScenes")
mac("nIcDensOccCover", pct(100 * DA["thresholds"]["occlusion_cover"], 0), f"{DAF} thresholds.occlusion_cover")
mac("nIcDensDwDriveClips", thousands(DA["summary"]["by_capture_mode"]["drive"]["n_clips"]),
    f"{DAF} summary.by_capture_mode.drive.n_clips")
for key in ("Bdd", "Nus"):
    d, src = DENS[key]
    mac(f"nIcDens{key}Clips", thousands(d["n_clips"]), f"{src} n_clips")
# BDD100K: the dashboard band is cropped per source video; videos whose car never moves are left out (band not measurable)
m_still = re.search(r"The (\d+) videos \((\d+) clips\) whose car never moves were left out", DENS["Bdd"][0]["validity_note"])
if not m_still:
    raise RuntimeError("density_axes_bdd100k.json validity_note no longer states the left-out stationary videos")
mac("nIcDensBddStillClips", m_still.group(2), f"{DENS['Bdd'][1]} validity_note (clips of videos whose car never moves)")

# per scene type (density_by_scene_denseworld_bdd100k_nuscenes.json, scene-matched day drive clips, Figure A1)
DSC = load(RES / "density_by_scene_denseworld_bdd100k_nuscenes.json")
DSCF = f"{RES_REL}/density_by_scene_denseworld_bdd100k_nuscenes.json"
SC_TYPES = DSC["rule"]["scene_types"]


def by_type(series: str, t: str, metric: str):
    b = DSC["series"][series]["by_scene_type"][t]
    if not b["n_clips"]:
        return None
    x = b["metrics"][metric]
    return (x["value"], x["ci_lo"], x["ci_hi"])


nus_types = [t for t in SC_TYPES if by_type("nuscenes", t, "n_agents")]
if any(not by_type("bdd100k", t, "n_agents") or not by_type("denseworld", t, "n_agents") for t in SC_TYPES):
    raise RuntimeError("BDD100K or DENSEWORLD lacks a scene type; the text counts all of them")
for metric in ("n_agents", "agent_pixel_ratio"):
    if not all(by_type("denseworld", t, metric)[0] > by_type("nuscenes", t, metric)[0] for t in nus_types):
        raise RuntimeError(f"DENSEWORLD no longer exceeds nuScenes on {metric} in every shared scene type")
if not all(apart(by_type("denseworld", t, "agent_pixel_ratio"), by_type("nuscenes", t, "agent_pixel_ratio")) for t in nus_types):
    raise RuntimeError("an agent-pixel interval of DENSEWORLD and nuScenes overlaps; the text says they are apart")
mac("nIcDensTypes", word(len(SC_TYPES)), f"{DSCF} rule.scene_types (count)")
mac("nIcDensNusTypes", word(len(nus_types)), f"{DSCF} series.nuscenes.by_scene_type (types with clips)")
for stem, metric in (("Agent", "n_agents"), ("Pix", "agent_pixel_ratio")):
    k = sum(by_type("bdd100k", t, metric)[0] > by_type("denseworld", t, metric)[0] for t in SC_TYPES)
    mac(f"nIcDensBdd{stem}Types", ("all " if k == len(SC_TYPES) else "") + word(k),
        f"{DSCF} series.*.by_scene_type.*.metrics.{metric}.value (BDD100K above)")
for key, series in (("Dw", "denseworld"), ("Bdd", "bdd100k"), ("Nus", "nuscenes")):
    mac(f"nIcDensMatched{key}Clips", thousands(DSC["series"][series]["all_matched"]["n_clips"]),
        f"{DSCF} series.{series}.all_matched.n_clips")

# ---------------------------------------------------------------- human check v0 and the H1 sample
HC = load(RES / "human_label_check_yesno.json")
HCF = f"{RES_REL}/human_label_check_yesno.json"
mac("nIcHumanReal", pct(100 * HC["real_by_stratum"]["candidate"]["value"], 0), f"{HCF} real_by_stratum.candidate.value")
# the two other strata of the same column (Wed Dec 23 2026: the human table prints numbers there, so its bold has a basis)
mac("nIcHumanNearReal", pct(100 * HC["real_by_stratum"]["near_negative"]["value"], 0), f"{HCF} real_by_stratum.near_negative.value")
mac("nIcHumanFarReal", pct(100 * HC["real_by_stratum"]["far_negative"]["value"], 0), f"{HCF} real_by_stratum.far_negative.value")
for st, w in (("near_negative", "Near"), ("far_negative", "Far")):
    x = HC["interact_by_stratum"][st]
    mac(f"nIcHuman{w}", pct(100 * x["value"], 0), f"{HCF} interact_by_stratum.{st}.value")
    lo, hi = (math.floor(100 * v + 0.5 + 1e-9) for v in x["ci95"])  # half up, as common/sec_data.tex prints them
    mac(f"nIcHuman{w}CI", f"[{lo}, {hi}]", f"{HCF} interact_by_stratum.{st}.ci95")
mac("nIcHumanKappaReal", num(HC["agreement"]["real"]["fleiss_kappa"], 2), f"{HCF} agreement.real.fleiss_kappa")
H1 = load(REL / "human_check_v1/strata_counts_v1.json")
H1F = "v7_ICWM_2027/release/human_check_v1/strata_counts_v1.json"
mac("nIcHOneClips", str(H1["n_items"]), f"{H1F} n_items")
mac("nIcHOneCities", str(len(H1["by_city"])), f"{H1F} by_city (count)")
# H1 rated by all 3 raters (rater 3 finished Tue Dec 29 2026): Yes when at least 2 of the 3 say Yes, per pair stratum
# with Wilson intervals, and the Fleiss kappa of the three raters (src/utils/human_check_v1_summary.py). Earlier: rater 1
# alone (Sun Dec 27, h1_rater1_summary.json), raters 1 and 2 both Yes (Mon Dec 28, h1_raters12_summary.json).
HR = load(REL / "human_check_v1/h1_raters123_summary.json")
HRF = "v7_ICWM_2027/release/human_check_v1/h1_raters123_summary.json"
if HR["n_items"] != H1["n_items"]:
    raise RuntimeError(f"H1 rater summary has {HR['n_items']} items, the sample {H1['n_items']}")
if HR["raters_done"] != HR["raters_planned"]:  # the draft text and Table 2 say every rater finished
    raise RuntimeError(f"H1: {HR['raters_done']} of {HR['raters_planned']} raters done; the draft reads all of them")
if HR["by_stratum"]["candidate"]["interact"]["pct"] >= 50:  # the appendix answers No to "Do raters confirm ...?"
    raise RuntimeError("H1: raters confirm most candidate interactions; flip the appendix answer and the H1 paragraph")
WORDS = {1: "one", 2: "two", 3: "three"}
mac("nIcHOneRatersDone", WORDS[HR["raters_done"]], f"{HRF} raters_done")
mac("nIcHOneRatersPlanned", WORDS[HR["raters_planned"]], f"{HRF} raters_planned")
for st, w in (("candidate", "Cand"), ("near_negative", "Near"), ("far_negative", "Far"), ("all", "All")):
    s = HR["by_stratum"][st]
    mac(f"nIcHOneN{w}", str(s["n"]), f"{HRF} by_stratum.{st}.n")
    for q, qw in (("real", "Real"), ("occluded", "Occ"), ("interact", "Int")):
        mac(f"nIcHOne{w}{qw}", pct(s[q]["pct"], 0), f"{HRF} by_stratum.{st}.{q}.pct")
        lo, hi = (math.floor(v + 0.5) for v in s[q]["ci95"])
        mac(f"nIcHOne{w}{qw}CI", f"[{lo}, {hi}]", f"{HRF} by_stratum.{st}.{q}.ci95")
OV = HR["occluded_by_pair_box_overlap"]["iou>=0.5"]
if OV["occluded_yes"] > 0.1 * OV["n"]:  # the H1 paragraph reads the overlap pairs as one object boxed twice
    raise RuntimeError(f"H1: {OV['occluded_yes']} of {OV['n']} high-overlap pairs judged hidden; reword the H1 paragraph")
mac("nIcHOneOverlapN", str(OV["n"]), f"{HRF} occluded_by_pair_box_overlap.iou>=0.5.n")
mac("nIcHOneOverlapOcc", str(OV["occluded_yes"]), f"{HRF} occluded_by_pair_box_overlap.iou>=0.5.occluded_yes")
for q, qw in (("real", "Real"), ("occluded", "Occ"), ("interact", "Int")):
    mac(f"nIcHOneKappa{qw}", f'{HR["agreement"][q]["fleiss_kappa"]:.2f}', f"{HRF} agreement.{q}.fleiss_kappa")

# ---------------------------------------------------------------- page-1 figure, gap printed from the shown means
# The shared caption (common/fig_hook.tex) printed 50.0% against 44.3% as "+5.8 points", the rounded unrounded gap
# (0.0575); a reader subtracts the two shown means and gets 5.7. The ICWM draft prints the gap of the shown means and
# preamble_icwm.tex points the shared macros here (owner pick Sun Dec 27 2026: fix the Figure 1 rounding).
HK = load(RES / "hook_gain_cost_2B10k.json")
HKF = f"{RES_REL}/hook_gain_cost_2B10k.json"
for key, w in (("motion_class", "Act"), ("arrow_of_time", "Aot")):
    x = HK[key]
    fz, ou = round(100 * x["frozen_mean"], 1), round(100 * x["ours_mean"], 1)
    shown = round(ou - fz, 1)
    if abs(shown - 100 * x["ours_minus_frozen"]) > 0.1 + 1e-9:  # two means each rounded by up to 0.05
        raise RuntimeError(f"hook {key}: shown gap {shown} is more than rounding away from {100 * x['ours_minus_frozen']}")
    mac(f"nIcHook{w}Frozen", f"{fz:.1f}\\%", f"{HKF} {key}.frozen_mean")
    mac(f"nIcHook{w}Ours", f"{ou:.1f}\\%", f"{HKF} {key}.ours_mean")
    mac(f"nIcHook{w}Diff", f"{abs(shown):.1f}", f"{HKF} {key}: shown ours minus shown frozen (gap of the printed means)")

# ---------------------------------------------------------------- city-disjoint split (N16, for G4)
CS = load(REL / "city_heldout/city_heldout_split.json")
CSF = "v7_ICWM_2027/release/city_heldout/city_heldout_split.json"
mac("nIcCityHeld", str(len(CS["heldout_cities"])), f"{CSF} heldout_cities (count)")
mac("nIcCityTrain", str(len(CS["train_cities"])), f"{CSF} train_cities (count)")
mac("nIcCityClips", thousands(CS["counts"]["test"]["clips"]), f"{CSF} counts.test.clips")
mac("nIcCityVideos", str(CS["counts"]["test"]["videos"]), f"{CSF} counts.test.videos")
mac("nIcCityShare", pct(100 * CS["selection"]["test_share"]), f"{CSF} selection.test_share")
mac("nIcCityEval", thousands(CS["counts"]["test_eval_subset"]["clips"]), f"{CSF} counts.test_eval_subset.clips")
mac("nIcCityPerVideo", str(CS["counts"]["test_eval_subset"]["per_video"]), f"{CSF} counts.test_eval_subset.per_video")
mac("nIcCityPool", thousands(CS["training_pool_1B10k"]["pool_clips"]), f"{CSF} training_pool_1B10k.pool_clips")
mac("nIcCityPoolHeld", thousands(CS["training_pool_1B10k"]["pool_clips_in_heldout_cities"]),
    f"{CSF} training_pool_1B10k.pool_clips_in_heldout_cities")
with open(REL / "city_heldout/city_heldout_counts.csv") as fh:
    held = sorted({r["city"] for r in csv.DictReader(fh) if r["side"] == "test"})
if held != sorted(CS["heldout_cities"]):
    raise RuntimeError(f"city_heldout_counts.csv lists {held}, the split json {CS['heldout_cities']}")
names = [c.capitalize() for c in held]
mac("nIcCityNames", ", ".join(names[:-1]) + " and " + names[-1], f"{CSF} heldout_cities")
mac("nIcTenKValClips", thousands(CS["training_pool_1B10k"]["val_clips"]),
    f"{CSF} training_pool_1B10k.val_clips (the 10k set's validation clips; G15 picks lambda on them)")

# ---------------------------------------------------------------- G15 preregistered lambda sweep (M2 appendix)
G15F = "configs/train/surgery_raw_dispersion_encoder.yaml"
with open(OVERLEAF.parent / G15F) as fh:
    G15 = yaml.safe_load(fh)["dispersion"]["sweep"]
lams = [thousands(int(x)) if float(x).is_integer() else str(x) for x in G15["lambdas"]]
mac("nIcGfifteenGrid", ", ".join(lams[:-1]) + " and " + lams[-1], f"{G15F} dispersion.sweep.lambdas")
mac("nIcGfifteenTol", str(G15["select"]["max_future_l1_increase"]),
    f"{G15F} dispersion.sweep.select.max_future_l1_increase (a tenth of \\nRawFutOneB)")

# ---------------------------------------------------------------- G10 one-stage RAW, seeds 1 to 3 (unseen videos)
GT = load(RES / "g10_onestage_1B10k_heldout_crossed.json")
GTF = f"{RES_REL}/g10_onestage_1B10k_heldout_crossed.json"
for col, key in (("Fut", "future"), ("Fwd", "forward")):
    sh = GT["metrics"][key]["shares"]["RAW1stage_kept_of_RAW_gain_over_plain"]
    b = f"{GTF} metrics.{key}.shares.RAW1stage_kept_of_RAW_gain_over_plain"
    mac(f"nIcGtenKept{col}", pct(100 * sh["mean"], 0), f"{b}.mean")
    mac(f"nIcGtenKept{col}CI", f"{100 * sh['ci'][0]:.0f} to {100 * sh['ci'][1]:.0f}\\%", f"{b}.ci (crossed seed x video BCa)")
    mac(f"nIcGtenKept{col}Lo", pct(100 * sh["seed_t_ci"][0], 0), f"{b}.seed_t_ci[0]")
    if key == "future" and sh["seed_t_ci"][0] < 0.5:
        raise RuntimeError("G10 future: the one-stage run may keep under half of the gain; the text says it keeps most")
    if sh["ci"][0] < 0.5:
        raise RuntimeError(f"G10 {key}: the crossed interval of the kept share reaches below half; the text says most")
    g = GT["metrics"][key]["pairs"]["RAW1stage:RAW"]
    b = f'{GTF} metrics.{key}.pairs."RAW1stage:RAW"'
    mac(f"nIcGtenGap{col}", num(g["mean"], 4, True), f"{b}.mean (staged minus one-stage)")
    mac(f"nIcGtenGap{col}CI", ci(*g["ci"], 4), f"{b}.ci (crossed seed x video BCa)")
    if g["verdict"] != "not separable":
        raise RuntimeError(f"G10 {key}: staged and one-stage RAW now separate; the text says they do not")
    if key == "future":
        mac("nIcGtenGapFutSeeds", ", ".join(num(v, 4, True) for v in g["seed_values"]), f"{b}.seed_values")
        p = GT["metrics"][key]["pairs"]
        mac("nIcGtenStagedFut", num(p["plain:RAW"]["mean"], 4, True), f'{GTF} metrics.future.pairs."plain:RAW".mean')
        mac("nIcGtenOneFut", num(p["plain:RAW1stage"]["mean"], 4, True), f'{GTF} metrics.future.pairs."plain:RAW1stage".mean')

# ---------------------------------------------------------------- G15 RAW plus the dispersion penalty (preregistered fix)
GF = load(RES / "g15_dispersion_fix_1B10k_heldout.json")
GFF = f"{RES_REL}/g15_dispersion_fix_1B10k_heldout.json"
q = GF["metrics"]["future"]["pairs"]["plain:RAWfix"]
mac("nIcGfifFutPlain", num(q["seed_level"]["mean"], 4, True), f'{GFF} metrics.future.pairs."plain:RAWfix".seed_level.mean')
mac("nIcGfifFutPlainCI", ci(*q["seed_level"]["t_ci"], 4), f'{GFF} metrics.future.pairs."plain:RAWfix".seed_level.t_ci')
if q["seed_level"]["t_ci"][1] >= 0:
    raise RuntimeError("G15 part (i) no longer holds: the seed interval of RAW+fix minus plain reaches zero")
q = GF["metrics"]["future"]["pairs"]["RAW:RAWfix"]
mac("nIcGfifFutRawCI", ci(*q["seed_level"]["t_ci"], 4), f'{GFF} metrics.future.pairs."RAW:RAWfix".seed_level.t_ci')
GM = load(RES / "g15_dispersion_fix_1B10k_heldout_motion_enc.json")["metrics"]["motion_cos_encoder"]["pairs"]["RAW:RAWfix"]
GMF = f'{RES_REL}/g15_dispersion_fix_1B10k_heldout_motion_enc.json metrics.motion_cos_encoder.pairs."RAW:RAWfix"'
mac("nIcGfifMotRaw", num(GM["seed_level"]["mean"], 4, True), f"{GMF}.seed_level.mean")
mac("nIcGfifMotRawCI", ci(*GM["seed_level"]["t_ci"], 4), f"{GMF}.seed_level.t_ci")
GC = load(RES / "g15_dispersion_fix_1B10k_heldout_crossed.json")
GCF = f"{RES_REL}/g15_dispersion_fix_1B10k_heldout_crossed.json"
fd = GC["dispersion_D"]["family_D"]
for fam, w in (("frozen", "Frozen"), ("plain", "Plain"), ("RAW", "Raw"), ("RAWfix", "Fix")):
    mac(f"nIcGfifD{w}", num(fd[fam]["mean"], 3), f"{GCF} dispersion_D.family_D.{fam}.mean")
q = GC["dispersion_D"]["pairs"]["RAW:RAWfix"]
mac("nIcGfifDFixRawCI", ci(*q["seed_t_ci"], 4), f'{GCF} dispersion_D.pairs."RAW:RAWfix".seed_t_ci')
if q["seed_t_ci"][1] >= 0:
    raise RuntimeError("G15: RAW+fix no longer contracts more than RAW on the test clips; the text says it does")
GD = load(RES / "g15_dispersion_fix_1B10k_heldout_g6_tdist.json")["metrics"]["tdist"]
GDF = f"{RES_REL}/g15_dispersion_fix_1B10k_heldout_g6_tdist.json metrics.tdist"
gap_raw = GD["pairs"]["frozen:RAW"]["seed_level"]["mean"]
q = GD["pairs"]["RAW:RAWfix"]["seed_level"]
mac("nIcGfifTdistShrink", pct(-100 * q["mean"] / gap_raw, 0), f'{GDF}.pairs."RAW:RAWfix".seed_level.mean / pairs."frozen:RAW".seed_level.mean')
mac("nIcGfifTdistCI", ci(*q["t_ci"], 5), f'{GDF}.pairs."RAW:RAWfix".seed_level.t_ci')
if q["t_ci"][1] >= 0:
    raise RuntimeError("G15 part (ii), L1 vs delta t: the gap no longer shrinks with an interval below zero")
mac("nIcGfifRowsScored", "one", "G15 part (ii): only L1 vs delta t has outputs for the RAW+fix arms (eval plans run on them)")

# ---------------------------------------------------------------- G4 cities-out retrain on the city-disjoint clips (10k)
G4 = load(RES / "g4_city_heldout_1B10k.json")
G4F = f"{RES_REL}/g4_city_heldout_1B10k.json"
mac("nIcGfourClips", thousands(G4["city_set"]["n_clips"]), f"{G4F} city_set.n_clips")
mac("nIcGfourVideos", str(G4["city_set"]["n_videos"]), f"{G4F} city_set.n_videos")
lad4 = G4["a_ladder_cityout_on_city"]
for pair, w in (("frozen:plain", "PlainFrozen"), ("plain:RAW", "RawPlain"), ("RAW:FactorJEPA", "OursRaw"),
                ("LoRA:FactorJEPA", "OursLora")):
    for col, key in (("Fut", "future"), ("Fwd", "forward"), ("Mask", "maskratio"), ("Mot", "motion_cos_encoder")):
        q = lad4[key][pair]
        circ = "" if q["verdict_video"] != "not separable" else "$^{\\circ}$"
        mac(f"nIcGfour{w}{col}", num(q["delta_mean"], 4, True) + circ,
            f'{G4F} a_ladder_cityout_on_city.{key}."{pair}".delta_mean (video verdict {q["verdict_video"]})')
same = all(G4["c_rankings"][k]["spearman_rho"]["cityout_on_city vs cityout_on_unseen_video"] == 1.0
           for k in ("future", "forward", "maskratio", "motion_cos_encoder"))
if not same:
    raise RuntimeError("G4: the cities-out ranking on the city set no longer matches the unseen-video ranking on every metric")
spec = G4["b_city_specificity"]
l1_city = [spec[k][f"{r}_allcities minus {r} (cities-out)"]["heldout_cities_minus_training_cities_within_unseen_video"]
           for k in ("future", "forward") for r in ("plain", "RAW", "FactorJEPA", "LoRA")]
mac("nIcGfourLOneCitySep", NUMW.get(sum(not (q["video_clustered_independent_groups"][0] < 0 < q["video_clustered_independent_groups"][1])
                                        for q in l1_city), "eight"),
    f"{G4F} b_city_specificity.{{future,forward}}.*.heldout_cities_minus_training_cities_within_unseen_video (separable count of 8)")
mot_city = {r: spec["motion_cos_encoder"][f"{r}_allcities minus {r} (cities-out)"]["heldout_cities_minus_training_cities_within_unseen_video"]
            for r in ("plain", "RAW", "FactorJEPA", "LoRA")}
if not all(q["video_clustered_independent_groups"][0] > 0 for q in mot_city.values()):
    raise RuntimeError("G4: the city part of the Motion cosine twin gap is no longer above zero for every recipe")
q = mot_city["RAW"]
mac("nIcGfourMotCityRaw", num(q["mean"], 4, True), f"{G4F} b_city_specificity.motion_cos_encoder.RAW...mean")
mac("nIcGfourMotCityRawCI", ci(*q["video_clustered_independent_groups"], 4),
    f"{G4F} b_city_specificity.motion_cos_encoder.RAW...video_clustered_independent_groups")
tw = G4["b_twin_gap_on_city"]["future"]["RAW:RAW_allcities"]
mac("nIcGfourTwinRawFut", num(tw["delta_mean"], 4, True), f'{G4F} b_twin_gap_on_city.future."RAW:RAW_allcities".delta_mean')
tw = G4["b_twin_gap_on_unseen_video"]["future"]["RAW:RAW_allcities"]
mac("nIcGfourTwinRawFutUnseen", num(tw["delta_mean"], 4, True),
    f'{G4F} b_twin_gap_on_unseen_video.future."RAW:RAW_allcities".delta_mean')

WC = load(RES / "m2v2_city_heldout.json")
WCF = f"{RES_REL}/m2v2_city_heldout.json"
for c, w in (("C1", "COne"), ("C2", "CTwo")):
    mac(f"nIcMTwoCity{w}", str(sum(v == "held" for v in WC["claim"][c]["core_pairs"].values())),
        f"{WCF} claim.{c}.core_pairs (held count)")
mac("nIcMTwoCityPairs", str(len(WC["claim"]["C1"]["core_pairs"])), f"{WCF} claim.C1.core_pairs (count)")
if len({sum(v == "held" for v in WC["claim"][c]["core_pairs"].values()) for c in ("C1", "C2")}) != 1:
    raise RuntimeError("M2 city set: C1 and C2 held in different numbers of pairs; the ablation table says 'each'")
if WC["claim"]["data_set_verdict"] != "survives":
    raise RuntimeError(f"M2 on the city set: {WC['claim']['data_set_verdict']}; the text says it survives")

# ---------------------------------------------------------------- L12b: C1 retested with the Vendi score (preregistered)
# owner approval Sun Dec 27 2026 (L12b, overleaf/TODOs.md); rule written before any Vendi score was computed
# (m2v2_vendi_preregistration.json). The text says: C1 holds in every core pair on unseen videos (seeds 1 to 3),
# unseen cities and Western clips, and in most pairs of seeds 4 and 5 with no pair contradicted.
VS_SETS = {"Heldout": "m2v2_vendi_heldout_seeds1_3.json", "City": "m2v2_vendi_city_heldout.json",
           "West": "m2v2_vendi_western.json", "Seed": "m2v2_vendi_heldout_seeds4_5.json"}
for word, fn in VS_SETS.items():
    v = load(RES / fn)
    cp = v["claim"]["core_pairs"]
    held = sum(x == "held" for x in cp.values())
    mac(f"nIcVendi{word}Held", str(held), f"{RES_REL}/{fn} claim.core_pairs (held count)")
    mac(f"nIcVendi{word}Pairs", str(len(cp)), f"{RES_REL}/{fn} claim.core_pairs (count)")
    contra = [x for x in cp.values() if x == "contradicted" or int((re.search(r"contradicted (\d+)/", x) or [0, 0])[1]) > 0]
    if contra or v["claim"]["verdict"].startswith("fails"):
        raise RuntimeError(f"L12b {fn}: a core pair contradicts C1 with the Vendi score; the text says none does")
    if word != "Seed" and held != len(cp):
        raise RuntimeError(f"L12b {fn}: C1 with the Vendi score held in {held} of {len(cp)}; the text says all")
    if word == "Seed" and held * 2 <= len(cp):
        raise RuntimeError(f"L12b {fn}: C1 with the Vendi score held in {held} of {len(cp)}; the text says most")
# ---------------------------------------------------------------- L7: one part of one-stage RAW off at a time (3 seeds)
# owner approval Sun Dec 27 2026 (L7). The text says: every variant keeps a Future-frame L1 gain over plain whose
# three-seed interval excludes zero, and no variant separates from one-stage RAW on Future-frame or Forward L1.
L7 = load(RES / "l7_onestage_parts_1B10k_heldout.json")["metrics"]
L7F = f"{RES_REL}/l7_onestage_parts_1B10k_heldout.json metrics"
for word, fam in (("Ema", "EMAteacher"), ("All", "AllBlocks"), ("Nospd", "NoSPD"), ("One", "RAW1stage")):
    q = L7["future"]["pairs"][f"plain:{fam}"]["seed_level"]
    mac(f"nIcLsevenFut{word}", num(q["mean"], 4, True), f'{L7F}.future.pairs."plain:{fam}".seed_level.mean')
    mac(f"nIcLsevenFut{word}CI", ci(*q["t_ci"], 4), f'{L7F}.future.pairs."plain:{fam}".seed_level.t_ci')
    if not q["t_ci"][1] < 0:
        raise RuntimeError(f"L7 {fam}: the Future-frame L1 gain over plain no longer excludes zero; reword L7")
    if fam != "RAW1stage":
        for key in ("future", "forward"):
            t = L7[key]["pairs"][f"RAW1stage:{fam}"]["seed_level"]["t_ci"]
            if not t[0] < 0 < t[1]:
                raise RuntimeError(f"L7 {fam} {key}: now separates from one-stage RAW; the text says none does")

# ---------------------------------------------------------------- L6b: the ladder on VideoMAE V2 g (1B, 10k, 3 seeds)
# owner approval Sun Dec 27 2026 (L6b, plan row G13). plain = seed 1, the start of every other VideoMAE run (as plain
# is for V-JEPA 2.1); the text says: RAW lowers Future-frame and Forward L1 below plain with three-seed intervals that
# exclude zero (also against plain's own three seeds), LoRA does not, and every adapted encoder contracts (C1 in every
# seed of RAW, LoRA and the fix) while RAW loses encoder Motion cosine in every seed (C2).
L6 = load(RES / "l6b_videomae_ladder_1B10k_heldout.json")["metrics"]
L6F = f"{RES_REL}/l6b_videomae_ladder_1B10k_heldout.json metrics"
for word, key in (("Fut", "future"), ("Fwd", "forward")):
    q = L6[key]["pairs"]["plain:RAW"]["seed_level"]
    mac(f"nIcLsixbRaw{word}", num(q["mean"], 4, True), f'{L6F}.{key}.pairs."plain:RAW".seed_level.mean')
    mac(f"nIcLsixbRaw{word}CI", ci(*q["t_ci"], 4), f'{L6F}.{key}.pairs."plain:RAW".seed_level.t_ci')
    if not (q["t_ci"][1] < 0 and L6[key]["pairs"]["plain3:RAW"]["seed_level"]["t_ci"][1] < 0):
        raise RuntimeError(f"L6b {key}: RAW's gain over plain no longer excludes zero; reword L6b")
    t = L6[key]["pairs"]["plain:LoRA"]["seed_level"]["t_ci"]
    if t[1] < 0:
        raise RuntimeError(f"L6b {key}: LoRA now beats plain; the text says it does not")
q = L6["future"]["pairs"]["plain:RAW"]["seed_level"]
mac("nIcLsixbRawFutAbs", num(-q["mean"], 3), f'{L6F}.future.pairs."plain:RAW".seed_level.mean (sign flipped: "lowers by")')
q = L6["future"]["pairs"]["plain:LoRA"]["seed_level"]
mac("nIcLsixbLoraFutCI", ci(*q["t_ci"], 4), f'{L6F}.future.pairs."plain:LoRA".seed_level.t_ci')
L6M = load(RES / "l6b_videomae_m2v2_heldout.json")
L6MF = f"{RES_REL}/l6b_videomae_m2v2_heldout.json"
for s in L6M["summary"]:
    want = s["test"] == "C1" or (s["test"] == "C2" and s["pair"] == "plain:RAW")
    if want and not (s["verdict"] == "held" and all(v[1] < 0 for v in s["per_seed_video_clustered"])):
        raise RuntimeError(f"L6b {s['pair']} {s['test']}: not held in every seed; the text says it is")
c2 = next(s for s in L6M["summary"] if s["pair"] == "plain:RAW" and s["test"] == "C2")["per_seed_value"]
mac("nIcLsixbRawMot", num(sum(c2) / len(c2), 3, True), f"{L6MF} summary[plain:RAW C2].per_seed_value (seed mean)")
mac("nIcLsixbClips", thousands(L6M["n_clips"]), f"{L6MF} n_clips")

# ---------------------------------------------------------------- L9b: part (ii) of the preregistered fix, nine rows
# owner approval Sun Dec 27 2026 (L9b). Rows scored on the 1B 10k test clips against RAW seed 1, the only RAW seed with
# these rows (src/utils/fix_coherence_rows.py). The text names the rows that shrink and widen and says part (ii) fails.
L9 = load(RES / "l9b_fix_coherence_1B10k.json")
L9F = f"{RES_REL}/l9b_fix_coherence_1B10k.json"
c = L9["counts"]
mac("nIcLnineShrink", NUMW.get(c["shrinks_or_reverses"], str(c["shrinks_or_reverses"])), f"{L9F} counts.shrinks_or_reverses")
mac("nIcLnineWiden", NUMW.get(c["widens"], str(c["widens"])), f"{L9F} counts.widens")
mac("nIcLnineRows", NUMW.get(c["rows"], str(c["rows"])), f"{L9F} counts.rows")
by = {r["row"]: r["row_verdict"] for r in L9["rows"]}
if {k for k, v in by.items() if v == "held"} != {"horizon", "cycle"} or \
        {k for k, v in by.items() if v == "contradicted"} != {"exposure", "drift"} or L9["part_ii"] != "fails":
    raise RuntimeError(f"L9b: rows moved ({by}, part (ii) {L9['part_ii']}); the text names the rows and says it fails")

VH = load(RES / VS_SETS["Heldout"])
vr = next(s for s in VH["summary"] if s["pair"] == "plain:RAW")["per_seed_vendi_ratio"]
mac("nIcVendiRawDrop", f"{round(100 * (1 - sum(vr) / len(vr)))}\\%",
    f"{RES_REL}/{VS_SETS['Heldout']} summary[plain:RAW].per_seed_vendi_ratio (1 minus the seed mean, percent)")

# ---------------------------------------------------------------- G9 part 2: frozen-encoder leaderboard (unseen videos)
LB = load(RES / "frozen_leaderboard_1B_heldout.json")
LBF = f"{RES_REL}/frozen_leaderboard_1B_heldout.json"
REF = LB["reference"]
NAMES = {"vjepa_2_1_vitg_frozen": "V-JEPA 2.1 g", "vjepa_2_vitL_256_frozen": "V-JEPA 2 L",
         "vjepa_2_vitH_256_frozen": "V-JEPA 2 H", "vjepa_2_vitg_384_frozen": "V-JEPA 2 g",
         "dinov2_vitg_frozen": "DINOv2 g", "siglip_2_so400m_384_frozen": "SigLIP 2"}
mac("nIcLbEncoders", NUMW.get(len(LB["rows"]), str(len(LB["rows"]))), f"{LBF} rows (count)")
mac("nIcLbActRef", num(LB["rows"][REF]["metrics"]["action_top1"]["mean"], 3), f"{LBF} rows.{REF}.metrics.action_top1.mean")
mr = LB["minus_reference"]
if not all(v["action_top1"]["video_clustered"]["ci_hi"] < 0 for v in mr.values()):
    raise RuntimeError("G9: some frozen encoder is no longer below V-JEPA 2.1 on Action top-1; reword the leaderboard text")


def lb_val(x):  # mean-type cells carry "mean" and a video_clustered interval, cluster cells "value" and ci_lo/ci_hi
    return x["mean"] if "mean" in x else x["value"]


def lb_lo(x):
    return x["video_clustered"]["ci_lo"] if "video_clustered" in x else x["ci_lo"]


def lb_leader(metric):
    hib = LB["higher_is_better"][metric]
    rows = {e: lb_val(r["metrics"][metric]) for e, r in LB["rows"].items()}
    return (max if hib else min)(rows, key=rows.get)


for metric, w in (("motion_cos", "Mot"), ("skill", "Skill")):
    e = lb_leader(metric)
    mac(f"nIcLb{w}Lead", NAMES[e], f"{LBF} rows.*.metrics.{metric} (best)")
    if e != REF and lb_lo(mr[f"{e}_minus_{REF}"][metric]) <= 0:
        raise RuntimeError(f"G9: the {metric} leader {e} no longer separates from the reference")
ent = [h["entry_auroc"] for v in mr.values() for h in v["entry"] if h["horizon_s"] == 1.0]
mac("nIcLbEntrySep", NUMW[sum(x["ci_lo"] > 0 for x in ent)],
    f"{LBF} minus_reference.*.entry[horizon_s=1].entry_auroc.ci_lo > 0 (count)")
mac("nIcLbNotRun", NUMW[len(LB["disabled"]) + len(LB["not_run"])], f"{LBF} disabled + not_run (count)")

# ---------------------------------------------------------------- G16 forecasting head vs persistence (unseen videos)
FH = load(RES / "g16_forecast_head_summary_1B10k_heldout.json")
FHF = f"{RES_REL}/g16_forecast_head_summary_1B10k_heldout.json"
beat = {}
for tgt in ("occ_1s", "occ_2s"):
    beat[tgt] = sum(a["occupancy"][tgt]["minus_persistence"]["video_clustered"]["ci_hi"] < 0 for a in FH["arms"].values())
mac("nIcFhArms", str(len(FH["arms"])), f"{FHF} arms (count)")
mac("nIcFhBeatOne", NUMW.get(beat["occ_1s"], str(beat["occ_1s"])), f"{FHF} arms.*.occupancy.occ_1s.minus_persistence.video_clustered.ci_hi < 0 (count)")
mac("nIcFhBeatTwo", NUMW.get(beat["occ_2s"], str(beat["occ_2s"])), f"{FHF} arms.*.occupancy.occ_2s.minus_persistence.video_clustered.ci_hi < 0 (count)")
gain2 = max(-a["occupancy"]["occ_2s"]["minus_persistence"]["mean"] for a in FH["arms"].values())
mac("nIcFhGainTwoMax", num(gain2, 4), f"{FHF} arms.*.occupancy.occ_2s.minus_persistence.mean (largest gain)")
FP = load(RES / "g16_forecast_head_method_pairs_1B10k_heldout.json")
FPF = f"{RES_REL}/g16_forecast_head_method_pairs_1B10k_heldout.json"
tests = [t for p in FP["pairs"].values() for t in p.values()]
mac("nIcFhPairTests", str(len(tests)), f"{FPF} pairs.*.* (count)")
mac("nIcFhPairSep", NUMW.get(sum(t["verdict_video"] != "not separable" for t in tests), "some"),
    f"{FPF} pairs.*.*.verdict_video separable (count)")

# ---------------------------------------------------------------- G6 horizon, skill against a token median, contraction
G6 = load(RES / "g6_horizon_1B10k_heldout_v2.json")
G6F = f"{RES_REL}/g6_horizon_1B10k_heldout_v2.json"
mac("nIcGsixClips", str(G6["clips"]["n_shared"]), f"{G6F} clips.n_shared")
sk = G6["skill_vs_token_median"]["methods"]
for fam, w in (("RAW", "Raw"), ("FactorJEPA", "Ours"), ("LoRA", "Lora"), ("plain", "Plain"), ("frozen", "Frozen")):
    mac(f"nIcGsixSkill{w}", num(sk[fam]["mean"], 3, True), f"{G6F} skill_vs_token_median.methods.{fam}.mean")
    mac(f"nIcGsixSkill{w}CI", ci(*sk[fam]["ci"], 3), f"{G6F} skill_vs_token_median.methods.{fam}.ci")
if not (sk["plain"]["ci"][0] < 0 < sk["plain"]["ci"][1] and sk["frozen"]["ci"][0] < 0 < sk["frozen"]["ci"][1]
        and all(sk[f]["ci"][0] > 0 for f in ("RAW", "FactorJEPA", "LoRA"))):
    raise RuntimeError("G6: skill against the token median changed side for a method; reword the horizon text")
hz = G6["horizon"]["causal"]["pairs"]
shrinks = all(abs(hz[p]["mean"][-1]) < abs(hz[p]["mean"][0]) for p in hz if p.startswith("plain:"))
if not shrinks:
    raise RuntimeError("G6: a gain over plain no longer shrinks from the first to the last causal slot")
p = hz["plain:FactorJEPA"]
mac("nIcGsixOursFirst", num(p["mean"][0], 4, True), f'{G6F} horizon.causal.pairs."plain:FactorJEPA".mean[0]')
mac("nIcGsixOursLast", num(p["mean"][-1], 4, True), f'{G6F} horizon.causal.pairs."plain:FactorJEPA".mean[-1]')
cp6 = G6["m2_spread"]["contraction"]["pairs"]["RAW:FactorJEPA"]
mac("nIcGsixContrOursRaw", num(cp6["mean"], 4, True), f'{G6F} m2_spread.contraction.pairs."RAW:FactorJEPA".mean')
mac("nIcGsixContrOursRawCI", ci(*cp6["ci"], 4), f'{G6F} m2_spread.contraction.pairs."RAW:FactorJEPA".ci')

# ---------------------------------------------------------------- road-user entry probe (unseen videos)
RF = load(RES / "road_user_forecast_1B10k_heldout.json")
RFF = f"{RES_REL}/road_user_forecast_1B10k_heldout.json"
auc = [e["auroc_video"]["value"] for a in RF["arms"].values() for e in a["entry"] if e["horizon_s"] == 1.0]
mac("nIcEntryLo", num(min(auc), 2), f"{RFF} arms.*.entry[horizon_s=1].auroc_video.value (min over {len(auc)} models)")
mac("nIcEntryHi", num(max(auc), 2), f"{RFF} arms.*.entry[horizon_s=1].auroc_video.value (max)")
lab = [e["label_probe_auroc"]["value"] for e in RF["reference"]["entry"] if e["horizon_s"] == 1.0][0]
mac("nIcEntryLabel", num(lab, 2), f"{RFF} reference.entry[horizon_s=1].label_probe_auroc.value")


# ---------------------------------------------------------------- write numbers_icml.tex
def write_numbers():
    out = ["% numbers_icml.tex: GENERATED by tools/gen_numbers_icml.py; do not edit by hand, rerun the script.",
           "% Every number the ICML 2027 draft states that common/numbers.tex (shared with the workshop drafts) does not.",
           "% Motion cosine is the encoder-only value everywhere (owner decision Thu Dec 3 2026, plan row N32); the",
           "% shared Motion macros (nPairMot, nRawSeedMeanMot, nLoraSeedMeanMot, nWestOursPlainMotPct) still hold the",
           "% older values with the motion head's outputs and are not used in this draft.", ""]
    for name, value, source in MACROS:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}  % {source}")
    (DRAFT / "numbers_icml.tex").write_text("\n".join(out) + "\n")


def side_caption(lines, cap_w, tab_w):
    """ICWM one-column layout (owner Sun Dec 27 2026: "you are wasting space"): a narrow table gets its caption beside it
    instead of white margins on both sides. Wraps the caption and label in a left minipage, the table in a right one."""
    i = next(k for k, ln in enumerate(lines) if ln.startswith("\\begin{table}"))
    j = next(k for k, ln in enumerate(lines) if ln.startswith("\\label{"))
    e = max(k for k, ln in enumerate(lines) if ln.startswith("\\end{table}"))
    return (lines[:i + 1] + [f"\\begin{{minipage}}[c]{{{cap_w}\\textwidth}}\\small"] + lines[i + 1:j + 1]
            + [f"\\end{{minipage}}\\hfill\\begin{{minipage}}[c]{{{tab_w}\\textwidth}}"] + lines[j + 1:e]
            + ["\\end{minipage}"] + lines[e:])


def write_density():
    """Density axes of the three datasets, one measurement (O14, owner pick Mon Dec 28 2026 "Rewrite to measured")."""
    hdr = ["% tab_density_measured.tex: GENERATED by overleaf/v7_ICWM_2027/draft/tools/gen_numbers_icml.py; do not edit by "
           "hand. Values: numbers_icml.tex (density_axes_*.json).",
           "\\begin{table}[t]",
           "\\caption{Density axes of the drive-through clips of DENSEWORLD-115k (Ours, \\nIcDensDwDriveClips{} clips), "
           "BDD100K (\\nIcDensBddClips{}) and nuScenes (\\nIcDensNusClips{}), all measured with the same detector, masks "
           "and rules: mean and 95\\% interval over source videos. Road-user mix: entropy over six road-user groups. "
           "Truncated: box touches the frame edge. Occluded: another agent's box covers at least \\nIcDensOccCover{} of it. "
           "Bold: the largest value in each row.}",
           "\\label{tab:density}",
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{5pt}",
           "% direction: none",
           "% why: a larger value means a denser, more mixed scene, which describes the data and does not rank methods",
           "\\begin{tabular}{lccc}", "\\toprule",
           "Axis & Ours & BDD100K & nuScenes \\\\", "\\midrule"]
    body = []
    for label, stem, _, _, _ in DENS_ROWS:
        top = max(("Dw", "Bdd", "Nus"), key=lambda k: DENS_VAL[(stem, k)][0])
        cells = []
        for key in ("Dw", "Bdd", "Nus"):
            v = f"\\nIcDens{stem}{key}{{}}"
            cells.append((f"\\textbf{{{v}}}" if key == top else v) + f" \\nIcDens{stem}{key}CI{{}}")
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    tail = ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    # full text width, caption above: three columns of value and interval do not fit beside a side caption (16.8 pt
    # overfull at 0.65 of the text width, build Mon Dec 28 2026)
    (OVERLEAF.parent / "knowledge-base/tables/tab_density_measured.tex").write_text("\n".join(hdr + body + tail) + "\n")


def write_diag():
    hdr = ["% tab_diagnosis.tex: GENERATED by tools/gen_numbers_icml.py; do not edit by hand. Values: numbers_icml.tex.",
           "\\begin{table}[t]",
           "\\caption{FactorJEPA (Ours) against its strongest rival on 13 diagnostics. The upper four rows measure "
           "prediction, the lower nine temporal coherence and semantics. Each row's rival is the best other method on the "
           "same test clips (key under the table). $\\downarrow$ or $\\uparrow$: lower or higher is better. 2B$\\cdot$10k: the 2B model adapted on the 10k set, scored on its \\nIcTenKTestClips{} test clips (1B$\\cdot$115k: \\nIcFullClips{}). L1 rows are embedding errors, probe rows accuracies or correlations, all unitless. "
           "Motion cosine on encoder features only. \\added{L5}{One training run (seed 1) per cell: the seed term "
           "of each gap is in \\cref{sec:mone}.} Bold: the better of each pair (neither when equal).}",
           "\\label{tab:diagnosis}",
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{1.5pt}",
           "\\begin{tabular}{lrrrrrr}", "\\toprule",
           " & \\multicolumn{2}{c}{2B$\\cdot$10k} & \\multicolumn{2}{c}{1B$\\cdot$10k} & \\multicolumn{2}{c}{1B$\\cdot$115k} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
           "Diagnostic & Ours & Rival & Ours & Rival & Ours & Rival \\\\", "\\midrule"]
    body = []
    for i, (word, _, label, _) in enumerate(ROWS):
        cells = []
        for sc in SCALES:
            _, _, letter, better = diag_cells[(word, sc)]
            o, r = f"\\nIcDiag{word}{sc}Ours", f"\\nIcDiag{word}{sc}Riv"
            cells.append(f"\\textbf{{{o}}}" if better is True else o)
            cells.append((f"\\textbf{{{r}}}" if better is False else r) + f"\\,{letter}")  # full-size rival letter (page audit Dec 27: superscripts unreadable)
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if i == 3:
            body.append("\\midrule")
    tail = ["\\midrule", "\\multicolumn{7}{@{}p{0.62\\textwidth}@{}}{Rival: L LoRA, D DoRA, F full fine-tuning, C plain continued "
            "pretraining, Z frozen backbone. At 115k the rivals are LoRA and the frozen backbone.} \\\\",
            "\\bottomrule", "\\end{tabular}", "\\end{table}"]  # key in the table: the side caption stays no taller than the table
    (DRAFT / "tab_diagnosis.tex").write_text("\n".join(side_caption(hdr + body + tail, 0.34, 0.64)) + "\n")


def write_ladder():
    hdr = ["% tab_ladder.tex: GENERATED by tools/gen_numbers_icml.py; do not edit by hand. Values: numbers_icml.tex.",
           "\\begin{table}[t]",
           "\\caption{The controlled ladder: training on raw clips gives most of the Future-frame L1 gain over plain. Plain: continued pretraining, the start of every trained method. RAW: the "
           "staged schedule on raw clips only. Ours: the same schedule on the curriculum's clips. 2B and 1B: \\nIcTenKTestClips{} "
           "test clips of the 10k set (seed 1). 1B$^{\\ast}$: \\nHeldoutClips{} clips from \\nHeldoutVideos{} unseen "
           "videos, means over \\nIcOursSeeds{} seeds (LoRA \\nIcLoraSeeds{}). $\\Delta$: Ours minus RAW, mean of the "
           "seed-matched pairs. "
           "$^{\\S}$Ours minus RAW by tagged crowd density on the unseen-video clips (seed 1, video-clustered intervals). "
           "$^{\\circ}$: interval includes zero. 1B$^{\\dagger}$: \\nWestClips{} Western reference clips from "
           "\\nWestVideos{} videos in \\nWestCities{} cities (seed 1). "
           "Fut.\\ and Fwd.\\ L1: Future-frame and Forward L1. Mask: Mask-ratio slope. $\\downarrow$ or $\\uparrow$: lower or "
           "higher is better. Motion cosine on encoder features only. Bold: best of each block.}",
           "\\label{tab:ladder}",
           "\\centering\\small\\setlength{\\tabcolsep}{2pt}",
           "\\begin{tabular}{llrrrr}", "\\toprule",
           " & Method & Fut.\\ L1$\\downarrow$ & Fwd.\\ L1$\\downarrow$ & Mask$\\downarrow$ & Motion$\\uparrow$ \\\\",
           "\\midrule"]
    vals = {n: v for n, v, _ in MACROS}
    blocks = {}
    for blk, label, word in ladder:
        blocks.setdefault((blk, "mean" in label), []).append((label, word))
    body, first = [], True
    for (blk, is_mean), rows in blocks.items():
        if not first:
            body.append("\\cmidrule(l){2-6}" if is_mean else "\\midrule")
        first = False
        best = {}
        for col, low in (("Fut", True), ("Fwd", True), ("Mask", True), ("Mot", False)):
            xs = [float(vals[f"nIcLad{w}{col}"].replace("$-$", "-")) for _, w in rows]
            best[col] = (min if low else max)(xs)
        for j, (label, word) in enumerate(rows):
            cells = []
            for col in ("Fut", "Fwd", "Mask", "Mot"):
                m = f"\\nIcLad{word}{col}"
                x = float(vals[m[1:]].replace("$-$", "-"))
                cells.append(f"\\textbf{{{m}}}" if x == best[col] and len(rows) > 1 else m)
            tag = blk if (j == 0 and not is_mean) else ""
            body.append(f"{tag} & {label} & " + " & ".join(cells) + " \\\\")
        if blk == "1B*" and is_mean:
            body.append(" & $\\Delta$ & \\nIcPairFut & \\nIcPairFwd & \\nIcPairMask & \\nIcPairMot \\\\")
            body.append("\\cmidrule(l){2-6}")
            for label, word in density_rows:
                body.append(f" & {label} & " + " & ".join(f"\\nIcDens{word}{c}" for c in ("Fut", "Fwd", "Mask", "Mot"))
                            + " \\\\")
    body = [b.replace("1B* &", "1B$^{\\ast}$ &", 1) if b.startswith("1B*") else b for b in body]
    body = [b.replace("1B+ &", "1B$^{\\dagger}$ &", 1) if b.startswith("1B+") else b for b in body]
    tail = ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (DRAFT / "tab_ladder.tex").write_text("\n".join(side_caption(hdr + body + tail, 0.405, 0.575)) + "\n")


# Answered checks that print only while slots are shown: the clean build (\slotsfalse: page check and arXiv, owner Mon
# Dec 28 2026) still names the second human check (H1) only as upcoming work, so its rows stay out of it until the owner
# moves H1 into that build (rater 3 finished Tue Dec 29 2026).
SLOTS_ONLY = {"Do raters confirm the H1 candidate interactions?", "Does a large box overlap mark a hidden road user?"}


def write_ablations():
    """Every ablation as Check | Answer | Evidence (research-skills check-table-yesno). Each answer rests on a guard
    above (the script stops when the numbers move to the other side), so a rerun cannot keep a stale Yes or No."""
    groups = [
        ("Where the predictive gain comes from (\\cref{sec:interventions})", [
            ("Does a one-stage update keep most of the predictive gain?", "Yes",
             "\\nIcGtenKeptFut{} of RAW's Future-frame L1 gain over plain (\\nIcGtenKeptFutCI{}), \\nIcGtenKeptFwd{} of its "
             "Forward L1 gain, three seeds"),
            ("Do scene-structured views flatten the Mask-ratio slope across seeds?", "No",
             "five seeds split \\nIcSeedMaskNeg{} to \\nIcSeedMaskPos{} in sign, interval \\nIcMOneMaskCI{}"),
            ("Do the views lower encoder Motion cosine in every seed?", "Yes",
             "five of five seeds, mean \\nIcPairMot{} (\\nIcPairMotCI{})"),
            ("Are the views flatter than random views in every seed?", "Yes",
             "\\nIcRvOursRandMaskPcts{}, three-seed interval \\nIcRvOursRandMaskCI{} includes zero"),
            ("Do random views flatten the slope relative to RAW?", "No",
             "\\nIcRvRandRawMaskPcts{} per seed (\\nIcRvRandRawMaskCI{}), Forward L1 worse (\\nIcRvRandRawFwdCI{})"),
            ("Do the views change how the model uses scene context?", "No",
             "background swap: road-user error rise matches RAW's (\\nSwapOursRaw{})"),
            # owner approval Sun Dec 27 2026 (L7, other_papers/TODOs.md): one part off at a time, three seeds each
            ("Does the one-stage gain survive without the frozen teacher?", "Yes",
             "EMA teacher: Future-frame L1 \\nIcLsevenFutEma{} against plain (\\nIcLsevenFutEmaCI{}), three seeds"),
            ("Does it survive with the whole encoder trained?", "Yes",
             "every block trained: \\nIcLsevenFutAll{} (\\nIcLsevenFutAllCI{}), three seeds"),
            ("Does it survive without selective projection decay?", "Yes",
             "no projection decay: \\nIcLsevenFutNospd{} (\\nIcLsevenFutNospdCI{}), three seeds"),
        ]),
        ("Seeds (M1, \\cref{sec:mone})", [
            ("Did three seeds predict the five-seed interval width?", "Yes",
             "half-width projected \\nIcMOneHalfFivePred{}, measured \\nIcMOneHalfMeas{}"),
            ("Can a one-seed interval show the seed term?", "No",
             "seeds hold \\nIcMOneSeedShare{} of the variance of the Mask-ratio gap"),
        ]),
        ("Contraction (M2, \\cref{sec:mtwo}) and its preregistered fix", [
            ("Do adapted encoders contract on unseen cities?", "Yes",
             "C1 and C2 each hold in \\nIcMTwoCityCOne{} of \\nIcMTwoCityPairs{} core pairs "
             "(\\nIcGfourClips{} clips)"),
            ("Do they contract in seeds trained after the claim?", "Yes",
             "C1 and C2 each hold in \\nIcMTwoSeedCOne{} of \\nIcMTwoSeedPairs{} testable pairs, seeds 4 and 5"),
            ("Does the dispersion penalty keep the predictive gain?", "Yes",
             "Future-frame L1 \\nIcGfifFutPlain{} against plain (\\nIcGfifFutPlainCI{}), three seeds"),
            ("Does the penalty stop contraction on test clips?", "No",
             "$D$ \\nIcGfifDFix{} against \\nIcGfifDRaw{} for RAW (\\nIcGfifDFixRawCI{})"),
            ("Does the penalty shrink the coherence cost, part (ii)?", "No",
             "gap to frozen shrinks in \\nIcLnineShrink{} of \\nIcLnineRows{} rows and widens in \\nIcLnineWiden{}"),
            ("Do VideoMAE V2 encoders contract too?", "Yes",
             "C1 in every seed of RAW, LoRA and the fix; RAW's Motion cosine \\nIcLsixbRawMot{}"),
            ("Does a second spread score show the same contraction?", "Yes",
             "Vendi score: C1 holds in all core pairs on unseen videos, cities and Western clips, "
             "\\nIcVendiSeedHeld{} of \\nIcVendiSeedPairs{} on seeds 4 and 5"),
        ]),
        ("Unseen cities, common targets and probes (\\cref{sec:diagnosis})", [
            ("Do the models rank alike on unseen cities and unseen videos?", "Yes",
             "same order on all four headline diagnostics (\\nIcGfourClips{} clips, \\nIcGfourVideos{} videos)"),
            ("Does training on a city buy city-specific prediction?", "No",
             "\\nIcGfourLOneCitySep{} of eight L1 gaps, but Motion cosine does (RAW \\nIcGfourMotCityRaw{}, "
             "\\nIcGfourMotCityRawCI{})"),
            # L1 (other_papers/TODOs.md): plain continued pretraining is adapted too and does not pass, so the row names
            # the three that do and a second row gives plain and frozen
            ("Do RAW, FactorJEPA and LoRA beat a token-median prediction?", "Yes",
             "skill RAW \\nIcGsixSkillRaw{}, Ours \\nIcGsixSkillOurs{}, LoRA \\nIcGsixSkillLora{}"),
            ("Does plain continued pretraining beat a token-median prediction?", "No",
             "skill \\nIcGsixSkillPlain{}, frozen \\nIcGsixSkillFrozen{}, both intervals include zero"),
            ("Do gains over plain grow with the prediction horizon?", "No",
             "Ours minus plain \\nIcGsixOursFirst{} at the first slot, \\nIcGsixOursLast{} at the fourth"),
            ("Does any forecasting head beat persistence at one second?", "No",
             "\\nIcFhBeatOne{} of \\nIcFhArms{} models, \\nIcFhPairSep{} of \\nIcFhPairTests{} method pairs separate"),
            ("Does V-JEPA 2.1 lead other frozen encoders on Action top-1?", "Yes",
             "\\nIcLbActRef{}, every other encoder's interval below it"),
            ("Does FactorJEPA predict better than plain on Western clips?", "Yes",
             "Future-frame L1 \\nWestOursPlainFutPct{} lower"),
            ("Do RAW and FactorJEPA keep skill on Kinetics-700 clips?", "Yes",
             "skill change $\\times 10^3$: plain \\nRetSkillPlain{}, LoRA \\nRetSkillLora{}, RAW and FactorJEPA intervals "
             "include zero"),
            ("Does the ladder hold for a second model family?", "Yes",
             "VideoMAE V2: RAW \\nIcLsixbRawFut{} against plain (\\nIcLsixbRawFutCI{}), LoRA \\nIcLsixbLoraFutCI{}"),
        ]),
        # owner approval Sun Dec 27 2026: H1 raters 2 and 3, O9 reappearance labels, O14 matched occlusion (N35; measured
        # Mon Dec 28 2026, the row answers from the guarded macros of the density block above)
        ("The evaluation set (\\cref{sec:benchmark})", [
            # all three raters (Tue Dec 29 2026); answers rest on the two H1 guards above
            ("Do raters confirm the H1 candidate interactions?", "No",
             "majority of 3: \\nIcHOneCandInt{} of \\nIcHOneNCand{} candidates, Fleiss $\\kappa$ \\nIcHOneKappaInt{}"),
            ("Does a large box overlap mark a hidden road user?", "No",
             "majority of 3: \\nIcHOneOverlapOcc{} of \\nIcHOneOverlapN{} pairs with box IoU of at least one half"),
            ("Is a road user predicted well after a real occlusion?", "TODO",
             "\\pend{O9}{reappearance times by raters, against a synthetic mask of the same length}"),
            ("Is DENSEWORLD more occluded than BDD100K and nuScenes?", "No",
             "occluded agents, same detector and rules: Ours \\nIcDensOccDw{}\\% \\nIcDensOccDwCI{} (drive clips), "
             "BDD100K \\nIcDensOccBdd{}\\% \\nIcDensOccBddCI{}, nuScenes \\nIcDensOccNus{}\\% \\nIcDensOccNusCI{}"),
        ]),
    ]
    # ICWM one-column layout (Sun Dec 27 2026): the table sits in the appendix and is split in two floats, since one
    # float of all groups is taller than a page
    split = 3  # groups in the first float
    spec = "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.35in}c>{\\raggedright\\arraybackslash}p{2.62in}@{}}"
    caps = [("\\caption{Every ablation as a yes/no question, its answer and the evidence. 1B models trained on the 10k "
             "set, scored on unseen-video clips unless the row names another set. Intervals are 95\\%, over seeds when a "
             "method has several and over source videos otherwise. RAW: the same staged update on raw clips. $D$: feature "
             "dispersion (\\cref{eq:dispersion}). C1 and C2: the M2 claims that an update lowers $D$ and encoder Motion "
             "cosine.\\slotnote{ Red n/a: an open check, named in brackets.}}", "\\label{tab:ablations}"),
            ("\\caption{Every ablation, continued from \\cref{tab:ablations}, with the same conventions.}",
             "\\label{tab:ablationsb}")]
    out = ["% tab_ablations.tex: GENERATED by overleaf/v7_ICWM_2027/draft/tools/gen_numbers_icml.py; do not edit by hand.",
           "% Answers rest on the generator's guards; values in numbers_icml.tex and common/numbers.tex."]
    for part, chunk in enumerate((groups[:split], groups[split:])):
        out += ["\\begin{table*}[!t]", caps[part][0], caps[part][1],
                "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}", spec,
                "\\toprule", "Check & Answer & Evidence \\\\", "\\midrule"]
        for gi, (title, rows) in enumerate(chunk):
            # a group whose every check is still open prints only while slots are shown (\pendrow, preamble_icwm.tex)
            wrap = (lambda s: f"\\pendrow{{{s}}}") if all(a == "TODO" for _, a, _ in rows) else (lambda s: s)
            if gi:
                out.append(wrap("\\midrule"))
            out.append(wrap(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"))
            for q, a, e in rows:
                # TODO: an approved check whose result is pending (owner Sun Dec 27 2026: red n/a until it lands); the
                # draft is never submitted with one (check_draft.py counts them as open slots). The row is a \pendrow,
                # so the clean build (\slotsfalse: page check and arXiv, owner Mon Dec 28 2026) drops it, never
                # leaving a blank answer
                if len(q.split()) > 12 or not q.endswith("?") or a not in ("Yes", "No", "TODO"):
                    raise ValueError(f"ablation row breaks the yes/no format: {q!r} {a!r}")
                cell = {"Yes": "\\textbf{Yes}", "No": "No", "TODO": "\\todona{}"}[a]
                row = f"{q} & {cell} & {e} \\\\"
                out.append(f"\\pendrow{{{row}}}" if a == "TODO" or q in SLOTS_ONLY else row)
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OVERLEAF.parent / "knowledge-base/tables/tab_ablations.tex").write_text("\n".join(out) + "\n")


def resolve_cfg(name: str) -> dict:
    """A training config with its 'extends' chain merged, as the trainers read it."""
    def deep(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = deep(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    with open(OVERLEAF.parent / "configs/train" / name) as fh:
        d = yaml.safe_load(fh) or {}
    parent = d.pop("extends", None)
    return deep(resolve_cfg(parent), d) if parent else d


def write_settings():
    """Settings of every 1B method on the 10k set, read from the run configs (L8 and L15 of
    official_review/other_papers/TODOs.md, plan row T3). Hours are measured only for the staged schedule
    (overleaf/run_times.json); the other cells print a red n/a until their job logs are read."""
    rt = load(OVERLEAF / "run_times.json")
    staged_h = [r for r in rt["run_types"] if r["run_type"].startswith("Training, 1B (V-JEPA 2.1 ViT-g) staged")]
    if len(staged_h) != 1:
        raise RuntimeError("run_times.json: expected one 1B staged-schedule row")
    staged_h = f"{staged_h[0]['median_h']:.1f}"
    depth = 40  # V-JEPA 2.1 ViT-g (1B) encoder blocks, as the method text states
    rows = []
    arms = [("Plain continued pretraining", "pretrain_encoder.yaml"), ("Full fine-tuning", "full_ft_encoder.yaml"),
            ("LP-FT", "lpft_encoder.yaml"), ("LoRA", "peft_lora_encoder.yaml"), ("DoRA", "peft_dora_encoder.yaml"),
            ("Auto-RGN", "surgical_autorgn_encoder.yaml"), ("RAW", "surgery_raw_encoder.yaml"),
            ("FactorJEPA (Ours)", "surgery_3stage_DI_diheavy_encoder.yaml"),
            ("One-stage RAW", "surgery_raw_onestage_encoder.yaml")]
    for label, f in arms:
        c = resolve_cfg(f)
        o = c["optimization"]
        sg = c.get("surgery", {})
        # plain continued pretraining (m09a1) updates its teacher by EMA in code; every other arm names it
        teacher = sg.get("teacher_mode", "EMA" if f == "pretrain_encoder.yaml" else None)
        if teacher is None:
            raise RuntimeError(f"{f}: no surgery.teacher_mode")
        teacher = {"EMA": "EMA", "FROZEN": "frozen"}[teacher]
        if f == "pretrain_encoder.yaml":
            lf = c["layer_freeze"]
            part = f"blocks {lf['freeze_below']} and up" if lf["enabled"] else "all blocks"
        elif "peft" in c:
            part = f"rank-{c['peft']['r']} {'DoRA' if c['peft'].get('use_dora') else 'LoRA'} adapters"
        elif sg.get("freeze_rule") == "auto_rgn":
            part = f"{sg['auto_rgn']['k_blocks']} blocks picked by gradient"
        else:
            ub = [st["unfreeze_below"] for st in sg["stages"]]
            ks = sorted({int(u * depth) for u in ub})
            part = "all blocks" if ks == [depth] else (
                f"first {ks[0]}, then {ks[-1]} of {depth}" if len(ks) > 1 else f"first {ks[0]} of {depth}")
            if sg.get("lp_ft_stage0", {}).get("enabled"):  # a linear-probe warm-up of the head comes first
                part = "probe, then " + part
        lr = f"{o['lr']:.0e}".replace("e-0", "e-")
        lr = f"${lr.split('e')[0]}\\times 10^{{{lr.split('e')[1]}}}$"
        spd = "yes" if o.get("spd", {}).get("enabled") else "no"
        hours = staged_h if f in ("surgery_raw_encoder.yaml", "surgery_3stage_DI_diheavy_encoder.yaml") else "\\todona{}"
        rows.append((f"{label} & {teacher} & {part} & {lr} & {o['batch_size']} & {o['max_epochs']['poc']} & {spd}",
                     hours))
    wds = {resolve_cfg(f)["optimization"]["weight_decay"] for _, f in arms}
    if len(wds) != 1:
        raise RuntimeError(f"methods differ in weight decay {wds}; the caption says they share it")
    wd = wds.pop()
    out = ["% tab_settings.tex: GENERATED by tools/gen_numbers_icml.py from configs/train/*.yaml (extends merged) and",
           "% overleaf/run_times.json; do not edit by hand.",
           "\\begin{table}[t]",
           "\\caption{Training settings of every 1B method on the 10k set. All share "
           f"the clips, splits, V-JEPA masks, optimization budget, weight decay ({wd}) and a cosine learning-rate "
           "schedule. Teacher: target encoder of the prediction loss. SPD: selective projection decay toward "
           "the start weights.\\slotnote{ Hours: median wall time of one run on one 96 GB GPU, measured for the staged "
           "schedule. Red n/a: hours not reported.}}",
           "\\label{tab:settings}",
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
           "% direction: none",
           "% why: settings of each method, not a ranking",
           # the Hours column waits on job logs for most methods (T3), so the clean build (\slotsfalse: page check and
           # arXiv, owner Mon Dec 28 2026) prints the table without it; the measured hours are in the methods text
           "\\ifslots",
           "\\begin{tabular}{lllccccc}",
           "\\toprule",
           "Method & Teacher & Trained part & Peak lr & Batch & Epochs & SPD & Hours \\\\",
           "\\midrule"] + [f"{r} & {h} \\\\" for r, h in rows] + ["\\bottomrule", "\\end{tabular}",
           "\\else",
           "\\begin{tabular}{lllcccc}",
           "\\toprule",
           "Method & Teacher & Trained part & Peak lr & Batch & Epochs & SPD \\\\",
           "\\midrule"] + [f"{r} \\\\" for r, _ in rows] + ["\\bottomrule", "\\end{tabular}",
           "\\fi",
           "\\end{table}"]
    (DRAFT / "tab_settings.tex").write_text("\n".join(out) + "\n")



# shared training settings stated in the body (L8, owner Sun Dec 27 2026: reviewers are assumed not to read the
# separate appendix, so the values that show the rivals were set up alike live in the text)
SET_ARMS = ["pretrain_encoder.yaml", "full_ft_encoder.yaml", "lpft_encoder.yaml", "peft_lora_encoder.yaml",
            "peft_dora_encoder.yaml", "surgical_autorgn_encoder.yaml", "surgery_raw_encoder.yaml",
            "surgery_3stage_DI_diheavy_encoder.yaml"]
SET_CFG = {f: resolve_cfg(f)["optimization"] for f in SET_ARMS}
for key in ("batch_size", "weight_decay"):
    if len({o[key] for o in SET_CFG.values()}) != 1:
        raise RuntimeError(f"the methods differ in {key}; the methods paragraph says they share it")
if len({o["max_epochs"]["poc"] for o in SET_CFG.values()}) != 1:
    raise RuntimeError("the methods differ in epochs; the methods paragraph says they share them")
LRS = {f: o["lr"] for f, o in SET_CFG.items()}
OTHERS = {lr for f, lr in LRS.items() if f not in ("pretrain_encoder.yaml", "lpft_encoder.yaml")}
if len(OTHERS) != 1:
    raise RuntimeError(f"the six other methods do not share one peak learning rate: {LRS}")
mac("nIcSetBatch", str(SET_CFG["surgery_raw_encoder.yaml"]["batch_size"]), "configs/train/*.yaml optimization.batch_size")
LR = OTHERS.pop()
mant, ex = f"{LR:.0e}".split("e")
mac("nIcSetLr", f"${mant}\\times 10^{{{int(ex)}}}$", "configs/train/*.yaml optimization.lr (all but plain and LP-FT)")

write_numbers()
write_diag()
write_ladder()
write_ablations()
write_settings()
write_density()
print(f"wrote {len(MACROS)} macros, tab_diagnosis.tex, tab_ladder.tex in {DRAFT}")
