"""Write the ICML 2027 draft's number macros and its two generated tables from the saved results.

    /usr/bin/python3 -I overleaf/v6_ICML_2027/draft/tools/gen_numbers_icml.py

Outputs (next to 0_main.tex; never edit them by hand):
  numbers_icml.tex   one \\newcommand per number the ICML draft states that common/numbers.tex does not, each with a
                     source comment naming the JSON file and field
  tab_diagnosis.tex  13 diagnostics, FactorJEPA against its strongest rival at 2B 10k, 1B 10k and 1B 115k
  tab_ladder.tex     plain continued pretraining, RAW and FactorJEPA (the controlled ladder) with seed means, Ours minus
                     RAW by crowd density and the four models on the Western reference clips

Inputs: overleaf/v4_AAAI_workshop/common/results/*.json (shared with the workshop drafts, read only),
overleaf/v6_ICML_2027/release/ (city split, H1 sample) and data/diag13_eval_metrics.json (the 12 non-Motion rows of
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
REL = OVERLEAF / "v6_ICML_2027/release"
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
sp = E["seed_pairs"]["Ours_minus_RAW"]["new"]
mac("nIcPairMot", num(sp["mean"], 4, True), f"{EF} seed_pairs.Ours_minus_RAW.new.mean")
mac("nIcPairMotCI", ci(*sp["seed_t_interval"], 4), f"{EF} seed_pairs.Ours_minus_RAW.new.seed_t_interval (t, 2 df)")
if not sp["all_same_sign"]:
    raise RuntimeError("encoder-only Motion cosine seed pairs changed sign; the draft text says all three are negative")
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

# ---------------------------------------------------------------- ladder table
L2 = load(RES / "vjepa_2_1_vitG_2B.json")
L1 = load(RES / "vjepa_2_1_vitg_1B.json")
HV = load(RES / "heldout_video_1B10k_paired.json")
RV = load(RES / "randview_heldout_1B10k_paired.json")
M1 = load(RES / "m1_variance_split_1B10k_heldout.json")
M1F = f"{RES_REL}/m1_variance_split_1B10k_heldout.json"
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
    efam = {"FactorJEPA": "Ours"}.get(fam, fam)
    lad("1B*", lab, w, M1["metrics"]["future"]["families"][fam]["mean"],
        M1["metrics"]["forward"]["families"][fam]["mean"], M1["metrics"]["maskratio"]["families"][fam]["mean"],
        E["seed_families"][efam]["new"]["mean"],
        [f"{M1F} metrics.future.families.{fam}.mean", f"{M1F} metrics.forward.families.{fam}.mean",
         f"{M1F} metrics.maskratio.families.{fam}.mean", f"{EF} seed_families.{efam}.new.mean"])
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
mac("nIcMOneHalfFive", num(mk["half_width_at_seeds"]["5"], 4), f"{base}.half_width_at_seeds.5")
mac("nIcMOneHalfTen", num(mk["half_width_at_seeds"]["10"], 4), f"{base}.half_width_at_seeds.10")
mac("nIcMOneAnovaCI", ci(*mk["anova"]["ci_seeds_and_videos_random"], 4), f"{base}.anova.ci_seeds_and_videos_random")
for col, key in (("Fut", "future"), ("Fwd", "forward")):
    q = M1["metrics"][key]["pairs"]["RAW:FactorJEPA"]
    b = f'{M1F} metrics.{key}.pairs."RAW:FactorJEPA"'
    mac(f"nIcMOne{col}Ratio", num(q["one_seed_view"]["seed_sd_over_video_se"], 1), f"{b}.one_seed_view.seed_sd_over_video_se")
    mac(f"nIcMOne{col}CI", ci(*q["seed_level"]["t_ci"], 4), f"{b}.seed_level.t_ci")
    mac(f"nIcMOne{col}Seeds", str(q["seeds_needed_to_exclude_zero"]), f"{b}.seeds_needed_to_exclude_zero")
q = M1["metrics"]["maskratio"]["pairs"]["LoRA:FactorJEPA"]
mac("nIcMOneLoraSeeds", str(q["seeds_needed_to_exclude_zero"]),
    f'{M1F} metrics.maskratio.pairs."LoRA:FactorJEPA".seeds_needed_to_exclude_zero')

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

# ---------------------------------------------------------------- human check v0 and the H1 sample
HC = load(RES / "human_label_check_yesno.json")
HCF = f"{RES_REL}/human_label_check_yesno.json"
mac("nIcHumanReal", pct(100 * HC["real_by_stratum"]["candidate"]["value"], 0), f"{HCF} real_by_stratum.candidate.value")
for st, w in (("near_negative", "Near"), ("far_negative", "Far")):
    x = HC["interact_by_stratum"][st]
    mac(f"nIcHuman{w}", pct(100 * x["value"], 0), f"{HCF} interact_by_stratum.{st}.value")
    lo, hi = (math.floor(100 * v + 0.5 + 1e-9) for v in x["ci95"])  # half up, as common/sec_data.tex prints them
    mac(f"nIcHuman{w}CI", f"[{lo}, {hi}]", f"{HCF} interact_by_stratum.{st}.ci95")
mac("nIcHumanKappaReal", num(HC["agreement"]["real"]["fleiss_kappa"], 2), f"{HCF} agreement.real.fleiss_kappa")
H1 = load(REL / "human_check_v1/strata_counts_v1.json")
H1F = "v6_ICML_2027/release/human_check_v1/strata_counts_v1.json"
mac("nIcHOneClips", str(H1["n_items"]), f"{H1F} n_items")
mac("nIcHOneCities", str(len(H1["by_city"])), f"{H1F} by_city (count)")

# ---------------------------------------------------------------- city-disjoint split (N16, for G4)
CS = load(REL / "city_heldout/city_heldout_split.json")
CSF = "v6_ICML_2027/release/city_heldout/city_heldout_split.json"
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


def write_diag():
    hdr = ["% tab_diagnosis.tex: GENERATED by tools/gen_numbers_icml.py; do not edit by hand. Values: numbers_icml.tex.",
           "\\begin{table}[t]",
           "\\caption{FactorJEPA (Ours) against its strongest rival on 13 diagnostics. The upper four rows measure "
           "prediction, the lower nine temporal coherence and semantics. Each row's rival is the best other method on the "
           "same test clips, a conservative reference chosen on the test set. Rival: L LoRA, D DoRA, F full fine-tuning, "
           "C plain continued pretraining, Z frozen backbone. At 115k only LoRA and the frozen backbone were trained or "
           "scored. Motion cosine on encoder features only. Bold: the better of each pair (neither when equal).}",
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
            cells.append((f"\\textbf{{{r}}}" if better is False else r) + f"\\textsuperscript{{{letter}}}")
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if i == 3:
            body.append("\\midrule")
    tail = ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (DRAFT / "tab_diagnosis.tex").write_text("\n".join(hdr + body + tail) + "\n")


def write_ladder():
    hdr = ["% tab_ladder.tex: GENERATED by tools/gen_numbers_icml.py; do not edit by hand. Values: numbers_icml.tex.",
           "\\begin{table}[t]",
           "\\caption{The controlled ladder. Plain: continued pretraining, the start of every trained method. RAW: the "
           "staged schedule on raw clips only. Ours: the same schedule on the curriculum's clips. 2B and 1B: \\nIcTenKTestClips{} "
           "test clips of the 10k set (seed 1). 1B$^{\\ast}$: \\nHeldoutClips{} clips from \\nHeldoutVideos{} unseen "
           "videos, means over \\nOursSeeds{} seeds. $\\Delta$: Ours minus RAW, mean of the seed-matched pairs. "
           "$^{\\S}$Ours minus RAW by tagged crowd density on the unseen-video clips (seed 1, video-clustered intervals). "
           "$^{\\circ}$: interval includes zero. 1B$^{\\dagger}$: \\nWestClips{} Western reference clips from "
           "\\nWestVideos{} videos in \\nWestCities{} cities (seed 1). "
           "Motion cosine on encoder features only. Bold: best of each block.}",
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
    (DRAFT / "tab_ladder.tex").write_text("\n".join(hdr + body + tail) + "\n")


write_numbers()
write_diag()
write_ladder()
print(f"wrote {len(MACROS)} macros, tab_diagnosis.tex, tab_ladder.tex in {DRAFT}")
