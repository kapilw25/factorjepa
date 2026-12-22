"""Score the yes/no human check of the automatic road-user and interaction labels. CPU only, standard library.

Kit v2 (owner pick Sun Nov 29 2026 ~9:45 PM PST): raters answered two yes/no questions per clip, "Are red and blue two
different real road users?" (real) and "Do red and blue interact?" (interact). This scorer replaces the v1 multi-part
scorer (src/utils/human_label_check.py) for that format; v1 answers are never mixed in.

Kit v1 round H1 (owner ask Mon Dec 21 2026): 300 blinded clips c001..c300 and a third question, "Is part of red or blue
hidden behind another road user?" (occluded, TODOs N28). The rating page now has round tabs (R1 = the Nov 30 trial,
closed and read-only; H1 = this round) and its owner export is human-rating-yesno/v5, every round in one file: pick the
round with --round. The occlusion yes-share is reported per stratum, per density level and per pair overlap bin
(render.pair_mean_iou at or above --occlusion-iou-split versus below, where N28 saw duplicate and group boxes).

Inputs: --answers, the rater export in the human-rating-yesno/v3 shape (format, questions, item_ids, raters[{rater,
answers[{item_id, answers{real, interact[, occluded]}}]}]), assembled from the Artifact export or ArtifactData reads;
--manifest, the private sampling manifest of src/utils/human_label_kit.py (stratum, density, sampling cell, design weight
per item; never shown to raters; for H1 the blinded manifest, whose ids are the page ids).

Per item the consensus is the strict majority of the raters. Reported with BCa bootstrap 95% intervals (items
resampled within their stratum x density cell, --n-boot resamples, jackknife acceleration):
  agreement   Fleiss kappa and all-raters-agree share, per question
  real        share of pairs judged two different real road users, per stratum
  precision   share of automatic interaction candidates the raters call an interaction (plain and design-weighted),
              overall and per crowd-density level; also the strict version that requires real = yes as well
  controls    the same yes-share for near-miss and far pairs, and the candidate-minus-near difference
  recall      detection-conditional recall T_cand / (T_cand + T_near + T_far), T_s = sum of design weight x consensus
              yes over the sampled items of stratum s

USAGE (--occlusion-iou-split = configs/human_label_check.yaml analysis.occlusion_iou_split):
    /usr/bin/python3 -I src/utils/human_label_check_yesno.py --answers <answers_v3.json> \\
        --manifest data/human_label_check/kit/manifest_private.json --n-boot 10000 --seed 20261128 \\
        --occlusion-iou-split 0.5 --out knowledge-base/results/human_label_check_yesno.json \\
        2>&1 | tee logs/human_label_check_yesno_$(date +%Y%m%d_%H%M%S).log
    /usr/bin/python3 -I src/utils/human_label_check_yesno.py --answers data/human_check_v1_local/factorjepa_roaduser_check_answers.json \\
        --round H1 --manifest data/human_check_v1_local/manifest_private_blinded.json --n-boot 10000 --seed 20261221 \\
        --occlusion-iou-split 0.5 --out knowledge-base/results/human_check_v1_yesno.json \\
        2>&1 | tee logs/human_check_v1_yesno_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import random
from collections import defaultdict
from statistics import NormalDist

STRATA = ("candidate", "near_negative", "far_negative")
DENSITIES = ("low", "med", "high")
QUESTION_SETS = (("real", "interact"), ("real", "interact", "occluded"))
ND = NormalDist()


def fleiss(rows):
    n, m = len(rows), len(rows[0])
    p_yes = sum(sum(r) for r in rows) / (n * m)
    pbar = sum((sum(r) ** 2 + (m - sum(r)) ** 2 - m) / (m * (m - 1)) for r in rows) / n
    pe = p_yes ** 2 + (1 - p_yes) ** 2
    if pe == 1:
        raise RuntimeError("Fleiss kappa undefined: every rating is the same")
    return (pbar - pe) / (1 - pe)


def bca(items, stat, cells, n_boot, rng):
    """BCa 95% interval of stat(items); resampling is stratified by cells[i]."""
    theta = stat(items)
    by = defaultdict(list)
    for it, c in zip(items, cells):
        by[c].append(it)
    groups = list(by.values())
    boots = []
    for _ in range(n_boot):
        s = [g[rng.randrange(len(g))] for g in groups for _ in range(len(g))]
        boots.append(stat(s))
    boots.sort()
    below = sum(b < theta for b in boots) + 0.5 * sum(b == theta for b in boots)
    z0 = ND.inv_cdf(min(max(below / n_boot, 1e-6), 1 - 1e-6))
    jack = [stat(items[:i] + items[i + 1:]) for i in range(len(items))]
    jm = sum(jack) / len(jack)
    num = sum((jm - j) ** 3 for j in jack)
    den = 6 * (sum((jm - j) ** 2 for j in jack) ** 1.5)
    a = num / den if den else 0.0
    out = []
    for q in (0.025, 0.975):
        z = ND.inv_cdf(q)
        adj = ND.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(boots[min(n_boot - 1, max(0, int(adj * n_boot)))])
    return {"value": round(theta, 4), "ci95": [round(out[0], 4), round(out[1], 4)], "n": len(items)}


def share(key, weighted=False):
    def f(s):
        if weighted:
            w = sum(x["weight"] for x in s)
            return sum(x["weight"] * x[key] for x in s) / w
        return sum(x[key] for x in s) / len(s)
    return f


def load_answers(ans, rnd):
    """(questions, item ids, rater names, rater -> item -> answers) from a v3 export, or from one round of a v5 export
    (the rating page with round tabs: every round in one file, answers to other rounds and practice answers left out, a
    rater with no answer in the round left out, a rater button used under two accounts named rater@account)."""
    if ans["format"] == "human-rating-yesno/v3":
        if rnd is not None:
            raise RuntimeError("--round is only for human-rating-yesno/v5 exports")
        qs = tuple(ans["questions"])
        if qs not in QUESTION_SETS:
            raise RuntimeError(f"unexpected questions {ans['questions']}")
        return qs, ans["item_ids"], [r["rater"] for r in ans["raters"]], \
            {r["rater"]: {x["item_id"]: x["answers"] for x in r["answers"]} for r in ans["raters"]}
    if ans["format"] != "human-rating-yesno/v5":
        raise RuntimeError(f"unexpected answers format {ans['format']}")
    if rnd not in ans["rounds"]:
        raise RuntimeError(f"pick a round with --round: {list(ans['rounds'])} (got {rnd!r})")
    spec = ans["rounds"][rnd]
    qs = tuple(spec["questions"])
    if qs not in QUESTION_SETS or spec["question_sets"]:
        raise RuntimeError(f"round {rnd}: unexpected questions {spec['questions']} / question sets {list(spec['question_sets'])}")
    in_round = set(spec["item_ids"])
    names = [r["rater"] for r in ans["raters"]]
    lab = {}
    for r in ans["raters"]:
        got = {x["item_id"]: x["answers"] for x in r["answers"] if x["item_id"] in in_round and not x["practice"]}
        if got:
            lab[r["rater"] if names.count(r["rater"]) == 1 else f'{r["rater"]}@{r["account"][:6]}'] = got
    if not lab:
        raise RuntimeError(f"round {rnd}: no rater answered any item")
    return qs, spec["item_ids"], sorted(lab), lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n-boot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--occlusion-iou-split", type=float, required=True,
                    help="configs/human_label_check.yaml analysis.occlusion_iou_split")
    ap.add_argument("--round", help="round key of a human-rating-yesno/v5 export (the page with round tabs); not used for v3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ans = json.load(open(a.answers))
    qs, item_ids, raters, lab = load_answers(ans, a.round)
    man = {x["id"]: x for x in json.load(open(a.manifest))["items"]}
    ids = sorted(set.intersection(*(set(v) for v in lab.values())))
    missing = [i for i in item_ids if i not in ids]
    if missing:
        raise RuntimeError(f"{len(missing)} items not rated by every rater, e.g. {missing[:5]}")
    unknown = [i for i in ids if i not in man]
    if unknown:
        raise RuntimeError(f"rated items missing from the manifest: {unknown[:5]}")
    rng = random.Random(a.seed)
    items = []
    for i in ids:
        bad = [(r, q, lab[r][i][q]) for r in raters for q in qs if lab[r][i][q] not in ("yes", "no")]
        if bad:
            raise RuntimeError(f"item {i}: answers that are not yes or no: {bad}")
        votes = {q: [int(lab[r][i][q] == "yes") for r in raters] for q in qs}
        m = man[i]
        x = {"id": i, "stratum": m["stratum"], "density": m["density"], "weight": float(m["weight"]),
             "cell": f'{m["stratum"]}|{m["density"]}', "votes": votes,
             "overlap": "iou_at_or_above_split" if m["render"]["pair_mean_iou"] >= a.occlusion_iou_split else "iou_below_split"}
        for q in qs:
            x[q] = int(sum(votes[q]) * 2 > len(raters))
        items.append(x)
    for x in items:
        x["both"] = x["real"] * x["interact"]
    rep = {"raters": raters, "questions": list(qs), "n_items": len(items), "n_boot": a.n_boot,
           "n_by_stratum": {s: sum(x["stratum"] == s for x in items) for s in STRATA}, "agreement": {}}
    for q in qs:
        rows = [x["votes"][q] for x in items]
        rep["agreement"][q] = {"fleiss_kappa": round(fleiss(rows), 3),
                               "all_agree": round(sum(len(set(r)) == 1 for r in rows) / len(rows), 3)}
    by_s = {s: [x for x in items if x["stratum"] == s] for s in STRATA}
    cells = lambda s: [x["cell"] for x in s]  # noqa: E731
    rep["real_by_stratum"] = {s: bca(v, share("real"), cells(v), a.n_boot, rng) for s, v in by_s.items()}
    rep["interact_by_stratum"] = {s: bca(v, share("interact"), cells(v), a.n_boot, rng) for s, v in by_s.items()}
    if "occluded" in qs:
        by_d = {d: [x for x in items if x["density"] == d] for d in DENSITIES}
        by_o = {o: [x for x in items if x["overlap"] == o] for o in ("iou_at_or_above_split", "iou_below_split")}
        rep["occluded"] = {
            "iou_split": a.occlusion_iou_split,
            "overall": bca(items, share("occluded"), cells(items), a.n_boot, rng),
            "by_stratum": {s: bca(v, share("occluded"), cells(v), a.n_boot, rng) for s, v in by_s.items() if v},
            "by_density": {d: bca(v, share("occluded"), cells(v), a.n_boot, rng) for d, v in by_d.items() if v},
            "by_pair_overlap": {o: bca(v, share("occluded"), cells(v), a.n_boot, rng) for o, v in by_o.items() if v}}
    cand = by_s["candidate"]
    rep["precision"] = {
        "plain": bca(cand, share("interact"), cells(cand), a.n_boot, rng),
        "design_weighted": bca(cand, share("interact", True), cells(cand), a.n_boot, rng),
        "strict_real_and_interact": bca(cand, share("both"), cells(cand), a.n_boot, rng),
        "by_density": {d: bca(v, share("interact"), cells(v), a.n_boot, rng)
                       for d in DENSITIES for v in [[x for x in cand if x["density"] == d]] if v}}
    pool = cand + by_s["near_negative"]
    rep["candidate_minus_near"] = bca(
        pool, lambda s: (sum(x["interact"] for x in s if x["stratum"] == "candidate") / max(1, sum(x["stratum"] == "candidate" for x in s))
                         - sum(x["interact"] for x in s if x["stratum"] == "near_negative") / max(1, sum(x["stratum"] == "near_negative" for x in s))),
        cells(pool), a.n_boot, rng)
    def recall(s):
        t = {k: sum(x["weight"] * x["interact"] for x in s if x["stratum"] == k) for k in STRATA}
        tot = sum(t.values())
        if tot == 0:
            raise RuntimeError("recall undefined: no consensus-yes item in any stratum")
        return t["candidate"] / tot
    rep["recall_detection_conditional"] = bca(items, recall, cells(items), a.n_boot, rng)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
