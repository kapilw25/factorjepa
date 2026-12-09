"""G16 forecasting head: a small nonlinear head on cached first-half encoder features that forecasts road-user occupancy
1 s and 2 s ahead (and over the second half) and road-user entry into the camera's path. CPU or GPU, cached .npy only.

Plan row G16 (overleaf/TODOs.md, Tue Dec 8 2026; Claude v3 L3). Table 14 (src/m12h_road_user_forecast.py, 1B, 10k,
1,702 unseen-video clips) found every linear readout of the encoders worse than persistence on the road-user grid
(+2.50 to +2.57 x 1e-3 L1). G16 asks whether a small nonlinear head can beat persistence: heads train on the 10k
training pool, are selected on its validation clips and are tested once on the 1,702 unseen-video test clips, against
persistence and the grid-alone probe of Table 14, with video-clustered paired intervals. Head training only: no
encoder is trained, and the 115k pool is never read (owner data rule, Tue Dec 8 2026).

Why a new module and not a head type in m12h's YAML: m12h --stage probe cross-fits closed-form ridge / logistic
probes inside the test clips (5 video-grouped folds); G16 trains torch heads on one split, selects on a second and
tests on a third, so its inputs (three labels files, three feature files), stages and outputs differ. The GPU part
is shared instead: m12h --stage features caches the pooled first-half token grid for ANY labels file, so the train,
val and test features come from the unchanged m12h code (same frames, crop, pooling and checkpoints as Table 14).

Inputs (every path is a CLI arg; runner scripts/forecast_head_eval.sh):
  labels    three files from src/utils/road_user_forecast.py labels: train (--clip-keys <10k>/train_pool.json),
            val (--clip-keys <10k>/val_split.json), test (--action-labels <heldout>/action_labels.json = Table 14's
            1,702 clips, with its folds). Targets: occ_h (N, H, G) the grid h s after the last observed frame
            (road_user_forecast.yaml occupancy.horizons_s), occ_future (N, G) the grid over the whole second half
            (Table 14's target), entry (N, H) path entry within h s (NaN = not eligible), occ_last (N, G).
  features  <features-root>/<variant>/features.npy (N, cells, D) fp16 + feature_keys.npy in the labels' clip order
            (m12h --stage features --labels <that split> --output-root <features-root>).

Heads (configs/eval/forecast_head.yaml head.*): a token encoder, then one 2-layer MLP readout
  mlp          each cell's D-dim token -> proj_dim by one shared linear map; the flattened grid (+ label inputs) ->
               Linear -> GELU -> Dropout -> Linear
  transformer  the same projection plus a learned (t, h, w) cell embedding and n_layers pre-norm transformer layers
               over the cells of the first-half token grid, flattened -> the same MLP
  label inputs (head.label_inputs) = utils.road_user_forecast.label_only_inputs: the last observed grid and the path
               occupancy at the last observed frame (the grid-alone probe's inputs). Features and label inputs are
               z-scored with training-split statistics.
  occupancy    one head for every occupancy target; residual on persistence, pred = clip(occ_last + out, 0, 1); the last
               layer starts at zero, so the untrained head IS persistence; L1 loss on the unclipped prediction
  entry        one head, a logit per horizon, BCE on eligible (clip, horizon) pairs; last layer zero weights, bias =
               the training base rate's logit
  selection    every (type, lr, weight decay) of train.* trains with early stopping on its validation score
               (occupancy: mean L1 of the clipped prediction; entry: log loss), epoch 0 (the initial head) included;
               the best one is scored once on the test clips. A pick at epoch 0 is flagged (fell_back_to_init).
Head training changes no data or encoder and runs on a fixed batch size (train.batch_size), so there is no adaptive
GPU batch sizer here: the batch size is part of the optimisation recipe (as for the m09 trainers).

Subcommands:
  arms     print "<variant>|<hf_dir>" for every arm of the head config (empty dir = reference encoder): the runner's
           arm list. FATAL on a token the arm registry or probe_encoders.yaml does not know.
  train    one arm: select and test both heads -> <output-root>/<variant>/ (per-clip test arrays, selection.json,
           head_occupancy.pt, head_entry.pt)
  summary  every arm of the config -> --out JSON. References on the test clips: persistence; grid-alone linear (Table
           14's probe, ridge / logistic on the label inputs, here trained on train and selected on val); grid-alone
           MLP (the mlp head on the label inputs only, same selection); Table 14's cross-fitted grid-alone probe
           (utils.road_user_forecast.label_probe, exact reproduction). Per arm: occupancy L1 per target and head minus
           persistence / grid-alone linear / grid-alone MLP (clip BCa and video-clustered paired intervals,
           utils.road_user_forecast.interval); entry AUROC (video cluster bootstrap) and AUROC minus each grid-alone
           reference (paired: the same video draws for both), Brier and Brier minus grid-alone linear. Per family
           (seeds pooled): the occupancy and Brier differences with the crossed seed x video bootstrap of
           utils.g6_horizon_report. Bootstrap size, level and seed come from configs/pipeline.yaml.

USAGE (repo root; box runner: scripts/forecast_head_eval.sh):
    python -u src/m12i_forecast_head.py arms --config configs/eval/forecast_head.yaml
    python -u src/m12i_forecast_head.py train --POC --variant vjepa_2_1_vitg_surgery_raw_encoder --device cuda \\
        --config configs/eval/forecast_head.yaml --forecast-config configs/eval/road_user_forecast.yaml \\
        --labels-train outputs/heldout_video/forecast_head/labels_train.npz \\
        --labels-val outputs/heldout_video/forecast_head/labels_val.npz \\
        --labels-test outputs/heldout_video/forecast_head/labels_test.npz \\
        --features-train outputs/heldout_video/forecast_head/features_train \\
        --features-val outputs/heldout_video/forecast_head/features_val \\
        --features-test outputs/heldout_video/forecast_head/features_test \\
        --output-root outputs/heldout_video/forecast_head/heads --cache-policy 1 --no-wandb \\
        2>&1 | tee logs/m12i_train_$(date +%Y%m%d_%H%M%S).log
    python -u src/m12i_forecast_head.py summary --POC --device cuda --config configs/eval/forecast_head.yaml \\
        --forecast-config configs/eval/road_user_forecast.yaml \\
        --labels-train outputs/heldout_video/forecast_head/labels_train.npz \\
        --labels-val outputs/heldout_video/forecast_head/labels_val.npz \\
        --labels-test outputs/heldout_video/forecast_head/labels_test.npz \\
        --heads-root outputs/heldout_video/forecast_head/heads \\
        --out outputs/heldout_video/forecast_head/summary.json --cache-policy 1 \\
        2>&1 | tee logs/m12i_summary_$(date +%Y%m%d_%H%M%S).log
    --SANITY / --POC / --FULL only name the run; the clip sets are the labels files' (labels --sanity for a smoke).
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
from utils.arm_registry import dir_for_token, reference_encoders
from utils.bootstrap import _DEFAULT_SEED, CI_LEVEL, N_BOOTSTRAP
from utils.cache_policy import add_cache_policy_arg, guarded_delete, is_recompute, resolve_cache_policy_interactive
from utils.cgroup_monitor import read_cgroup_cpu_limit
from utils.checkpoint import save_json_checkpoint
from utils.config import check_gpu, get_pipeline_config
from utils.g6_horizon_report import mean_fn, seed_video_interval
from utils.paired_ladder import video_clustered_ci
from utils.progress import make_pbar
from utils.road_user_forecast import (LABEL_KEYS, auc_interval, interval, label_only_inputs, label_probe, load_config,
                                      load_labels, logistic_predict, persistence_l1, ridge_predict, standardize)
from utils.wandb_utils import add_wandb_args, finish_wandb, init_wandb, log_metrics

SPLITS = ("train", "val", "test")
TASKS = ("occupancy", "entry")
# forecast-config blocks that define the targets; every labels file must have been built with these values
TARGET_KEYS = LABEL_KEYS + ("occupancy",)
# per-arm outputs of `train`; `summary` reads exactly these
ARM_ARRAYS = ("test_occ_pred", "test_occ_l1", "test_entry_prob", "test_entry_brier", "clip_keys")


# ── config, roster, inputs ────────────────────────────────────────────────────────────────────────────────────────

def load_head_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def roster(hcfg: dict) -> list:
    """[(family, token, variant)] in config order; FATAL on an empty family or a token listed twice."""
    out, seen = [], set()
    for fam, tokens in hcfg["families"].items():
        if not tokens:
            raise ValueError(f"family {fam} lists no arms")
        for t in tokens:
            if t in seen:
                raise ValueError(f"arm token {t} is listed twice in families")
            seen.add(t)
            out.append((fam, t, hcfg["arm_prefix"] + t))
    return out


def probe_encoder_names() -> set:
    """Variant names m12h can load (configs/eval/probe_encoders.yaml, via pipeline.yaml config_paths)."""
    path = Path(__file__).resolve().parent.parent / get_pipeline_config()["config_paths"]["probe_encoders_registry"]
    return set(yaml.safe_load(path.read_text())["encoders"])


def arm_specs(hcfg: dict) -> list:
    """["<variant>|<hf_dir>"] for the runner; hf_dir is empty for reference encoders (local checkpoint)."""
    known, refs, specs = probe_encoder_names(), reference_encoders(), []
    for _fam, token, variant in roster(hcfg):
        if variant not in known:
            raise RuntimeError(f"{variant} is not in configs/eval/probe_encoders.yaml; register it before caching")
        d = "" if token in refs else dir_for_token(token)
        if token not in refs and not d:
            raise RuntimeError(f"arm token {token} is neither in configs/arm_registry.yaml arms nor a reference encoder")
        specs.append(f"{variant}|{d}")
    return specs


def load_splits(paths: dict, fcfg: dict) -> dict:
    """{split: labels} for train, val, test. FATAL when a file was built with other target settings, lacks the G16
    targets, the splits share a clip, or a test video also appears in train or val (the test set is video-disjoint)."""
    labs = {}
    for s in SPLITS:
        lab = load_labels(paths[s])
        conf = lab["meta"]["config"]
        stale = [k for k in TARGET_KEYS if k not in conf or conf[k] != fcfg[k]]
        if stale:
            sys.exit(f"FATAL: {paths[s]} was built with other {stale} than the forecast config; rebuild the labels")
        if "occ_h" not in lab:
            sys.exit(f"FATAL: {paths[s]} has no occ_h (built before G16); rebuild it with road_user_forecast.py labels")
        labs[s] = lab
    crops = {s: (int(labs[s]["crop"]), int(labs[s]["patch"])) for s in SPLITS}
    if len(set(crops.values())) != 1:
        sys.exit(f"FATAL: the labels files use different crop / patch: {crops}")
    keys = {s: set(labs[s]["clip_keys"].tolist()) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if keys[a] & keys[b]:
            sys.exit(f"FATAL: {len(keys[a] & keys[b])} clips sit in both {a} and {b}")
    seen = set(labs["train"]["video_ids"].tolist()) | set(labs["val"]["video_ids"].tolist())
    shared = seen & set(labs["test"]["video_ids"].tolist())
    if shared:
        sys.exit(f"FATAL: {len(shared)} test videos also appear in train or val (first: {sorted(shared)[0]}); "
                 f"the test set must be video-disjoint")
    return labs


def occupancy_targets(lab: dict) -> tuple:
    """(target names, y (N, K, G)): the grid at each occupancy horizon, then the second-half mean (Table 14's)."""
    names = [f"occ_{h:g}s" for h in lab["occupancy_horizons_s"]] + ["occ_second_half"]
    return names, np.concatenate([lab["occ_h"], lab["occ_future"][:, None, :]], axis=1)


def persistence_by_target(lab: dict) -> np.ndarray:
    """(K, N) per-clip persistence L1 per occupancy target (NaN where the target is out of reach)."""
    _, y = occupancy_targets(lab)
    return persistence_l1(lab["occ_last"][:, None, :], y).T


def load_features(root: Path, variant: str, lab: dict, n_cells: int) -> np.ndarray:
    """(N, cells, D) float32 in the labels' clip order; FATAL on another order or another pooling."""
    d = Path(root) / variant
    fk = np.load(d / "feature_keys.npy", allow_pickle=False)
    if not np.array_equal(fk, lab["clip_keys"]):
        sys.exit(f"FATAL: {d}/features.npy is not in the clip order of its labels file (re-run m12h --stage features)")
    f = np.load(d / "features.npy")
    if f.ndim != 3 or f.shape[:2] != (len(fk), n_cells):
        sys.exit(f"FATAL: {d}/features.npy has shape {f.shape}, expected ({len(fk)}, {n_cells}, D)")
    return f.astype(np.float32)


def fit_scaler(x: np.ndarray) -> tuple:
    """Per-column mean and sd over the rows (axis 0). A constant column keeps sd 1: it is exactly 0 after centring."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    return mu, np.where(sd > 0, sd, 1.0).astype(x.dtype)


def make_inputs(labs: dict, feats, label_inputs: bool, device: str) -> dict:
    """{split: tensors}: tok (N, cells, D) or None, lab (N, 17) or None, base = occ_last, y / ym occupancy targets and
    their finite mask, e / em entry and its eligibility mask. feats = {split: array} or None (label inputs only)."""
    if feats is None and not label_inputs:
        raise ValueError("a head needs tokens or label inputs")
    tok_scale = fit_scaler(feats["train"]) if feats is not None else None
    lab_x = {s: label_only_inputs(labs[s]).astype(np.float32) for s in SPLITS}
    lab_scale = fit_scaler(lab_x["train"])
    out = {}
    for s in SPLITS:
        _, y = occupancy_targets(labs[s])
        e = labs[s]["entry"]
        d = {"tok": None, "lab": None,
             "base": torch.tensor(labs[s]["occ_last"], dtype=torch.float32, device=device),
             "y": torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=device),
             "ym": torch.tensor(np.isfinite(y), dtype=torch.float32, device=device),
             "e": torch.tensor(np.nan_to_num(e), dtype=torch.float32, device=device),
             "em": torch.tensor(np.isfinite(e), dtype=torch.float32, device=device)}
        if feats is not None:
            d["tok"] = torch.tensor((feats[s] - tok_scale[0]) / tok_scale[1], dtype=torch.float32, device=device)
        if label_inputs:
            d["lab"] = torch.tensor((lab_x[s] - lab_scale[0]) / lab_scale[1], dtype=torch.float32, device=device)
        out[s] = d
    return out


# ── head ──────────────────────────────────────────────────────────────────────────────────────────────────────────

class ForecastHead(nn.Module):
    """Token encoder (mlp: shared per-cell projection; transformer: projection + cell embedding + transformer layers)
    then a 2-layer MLP readout over the flattened cells and the label inputs. n_cells = 0: label inputs only."""

    def __init__(self, kind: str, n_cells: int, d_in: int, n_label: int, n_out: int, hcfg: dict):
        super().__init__()
        if kind not in ("mlp", "transformer"):
            raise ValueError(f"unknown head type {kind!r}")
        if n_cells == 0 and n_label == 0:
            raise ValueError("a head needs tokens or label inputs")
        if kind == "transformer" and n_cells == 0:
            raise ValueError("the transformer head needs tokens")
        p = hcfg["proj_dim"]
        self.kind, self.n_cells, self.n_label = kind, n_cells, n_label
        n_flat = 0
        if n_cells:
            self.proj = nn.Linear(d_in, p)
            n_flat = n_cells * p
            if kind == "transformer":
                tc = hcfg["transformer"]
                self.cell_emb = nn.Parameter(torch.zeros(1, n_cells, p))
                nn.init.trunc_normal_(self.cell_emb, std=tc["cell_emb_init_std"])
                layer = nn.TransformerEncoderLayer(p, tc["n_heads"], tc["ff_mult"] * p, hcfg["dropout"],
                                                   activation="gelu", batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, tc["n_layers"], enable_nested_tensor=False)
                self.norm = nn.LayerNorm(p)
        self.fc1 = nn.Linear(n_flat + n_label, hcfg["hidden"])
        self.drop = nn.Dropout(hcfg["dropout"])
        self.fc2 = nn.Linear(hcfg["hidden"], n_out)
        nn.init.zeros_(self.fc2.weight)                  # the untrained head outputs its bias only
        nn.init.zeros_(self.fc2.bias)

    def forward(self, tok, lab) -> torch.Tensor:
        parts = []
        if self.n_cells:
            z = self.proj(tok)
            if self.kind == "transformer":
                z = self.norm(self.encoder(z + self.cell_emb))
            parts.append(z.flatten(1))
        if self.n_label:
            parts.append(lab)
        return self.fc2(self.drop(F.gelu(self.fc1(torch.cat(parts, dim=1)))))


def _rows(sp: dict, idx) -> tuple:
    return (None if sp["tok"] is None else sp["tok"][idx]), (None if sp["lab"] is None else sp["lab"][idx])


def task_sums(task: str, model: nn.Module, sp: dict, idx, clip: bool) -> tuple:
    """(summed loss, count) of a batch. occupancy: L1 of occ_last + out (clipped to [0, 1] when clip=True, as scored);
    entry: BCE on eligible (clip, horizon) pairs (= log loss)."""
    out = model(*_rows(sp, idx))
    if task == "occupancy":
        y, m = sp["y"][idx], sp["ym"][idx]
        pred = sp["base"][idx][:, None, :] + out.view(y.shape)
        if clip:
            pred = pred.clamp(0.0, 1.0)
        return ((pred - y).abs() * m).sum(), m.sum()
    e, m = sp["e"][idx], sp["em"][idx]
    return (F.binary_cross_entropy_with_logits(out, e, reduction="none") * m).sum(), m.sum()


@torch.no_grad()
def score(task: str, model: nn.Module, sp: dict, bs: int) -> float:
    """Validation score over the whole split: mean clipped L1 (occupancy) or mean log loss (entry)."""
    model.eval()
    n = sp["base"].shape[0]
    tot = torch.zeros((), dtype=torch.float64, device=sp["base"].device)
    cnt = torch.zeros((), dtype=torch.float64, device=sp["base"].device)
    for i in range(0, n, bs):
        s, c = task_sums(task, model, sp, slice(i, i + bs), clip=True)
        tot += s.double()
        cnt += c.double()
    if cnt.item() == 0:
        raise RuntimeError(f"{task}: no scorable rows in the split")
    return float(tot / cnt)


@torch.no_grad()
def predict(model: nn.Module, sp: dict, bs: int) -> np.ndarray:
    model.eval()
    n = sp["base"].shape[0]
    return torch.cat([model(*_rows(sp, slice(i, i + bs))) for i in range(0, n, bs)]).cpu().numpy()


def task_rows(task: str, sp: dict) -> dict:
    """The rows a task trains and scores on: every clip for occupancy (the second-half target always exists), clips
    with at least one eligible horizon for entry."""
    if task == "occupancy":
        return sp
    keep = sp["em"].sum(dim=1) > 0
    if not bool(keep.any()):
        raise RuntimeError("entry: no clip has an eligible horizon")
    return {k: (None if v is None else v[keep]) for k, v in sp.items()}


def n_outputs(task: str, sp: dict) -> int:
    return int(sp["y"].shape[1] * sp["y"].shape[2]) if task == "occupancy" else int(sp["e"].shape[1])


def train_head(task: str, kind: str, lr: float, wd: float, tr: dict, va: dict, hcfg: dict, tcfg: dict,
               device: str) -> dict:
    """Train one head with early stopping on the validation score; returns the best state (epoch 0 included)."""
    tr, va = task_rows(task, tr), task_rows(task, va)
    torch.manual_seed(tcfg["seed"])
    n_cells, d_in = (0, 0) if tr["tok"] is None else tuple(tr["tok"].shape[1:])
    n_label = 0 if tr["lab"] is None else int(tr["lab"].shape[1])
    model = ForecastHead(kind, n_cells, d_in, n_label, n_outputs(task, tr), hcfg).to(device)
    if task == "entry":                                  # start at the training base rate per horizon
        rate = (tr["e"] * tr["em"]).sum(dim=0) / tr["em"].sum(dim=0)
        if not bool(((rate > 0) & (rate < 1)).all()):
            raise RuntimeError(f"entry: a horizon has one class only on the training clips (base rates {rate.tolist()})")
        with torch.no_grad():
            model.fc2.bias.copy_(torch.log(rate / (1 - rate)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator().manual_seed(tcfg["seed"])
    bs, n = tcfg["batch_size"], tr["base"].shape[0]
    best = score(task, model, va, bs)
    init_score, best_state, best_epoch, since, history = best, copy.deepcopy(model.state_dict()), 0, 0, [best]
    epoch = 0
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(n, generator=gen).split(bs):
            s, c = task_sums(task, model, tr, idx.to(device), clip=False)
            loss = s / c                                 # c >= 1: task_rows keeps rows with a target to score
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v = score(task, model, va, bs)
        history.append(v)
        if v < best:
            best, best_state, best_epoch, since = v, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            since += 1
            if since >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)
    return {"model": model, "val_score": best, "val_init_score": init_score, "best_epoch": best_epoch,
            "epochs_run": epoch, "history": [round(h, 7) for h in history]}


def select_and_test(task: str, kinds: list, data: dict, hcfg: dict, tcfg: dict, device: str, pbar=None) -> dict:
    """Train every (kind, lr, weight decay); keep the best validation score; predict the test clips once."""
    trace, best = [], None
    for kind in kinds:
        for lr in tcfg["lrs"]:
            for wd in tcfg["weight_decays"]:
                r = train_head(task, kind, lr, wd, data["train"], data["val"], hcfg, tcfg, device)
                trace.append({"type": kind, "lr": lr, "weight_decay": wd, "val_score": round(r["val_score"], 7),
                              "val_init_score": round(r["val_init_score"], 7), "best_epoch": r["best_epoch"],
                              "epochs_run": r["epochs_run"], "history": r["history"]})
                if best is None or r["val_score"] < best[1]["val_score"]:
                    best = ((kind, lr, wd), r)
                if pbar is not None:
                    pbar.update(1)
    (kind, lr, wd), r = best
    raw = predict(r["model"], data["test"], tcfg["batch_size"])
    chosen = {"type": kind, "lr": lr, "weight_decay": wd, "val_score": round(r["val_score"], 7),
              "val_init_score": round(r["val_init_score"], 7), "best_epoch": r["best_epoch"],
              "fell_back_to_init": r["best_epoch"] == 0}
    return {"chosen": chosen, "trace": trace, "raw_test": raw, "model": r["model"]}


def test_outputs(labs: dict, occ_raw: np.ndarray, entry_raw: np.ndarray) -> dict:
    """Per-clip test arrays from the raw head outputs: occupancy prediction (N, K, G) and L1 (K, N), entry probability
    and Brier (H, N), NaN where a target is out of reach or a clip is not eligible."""
    lab = labs["test"]
    _, y = occupancy_targets(lab)
    pred = np.clip(lab["occ_last"][:, None, :] + occ_raw.reshape(y.shape), 0.0, 1.0)
    e = lab["entry"]
    prob = 1.0 / (1.0 + np.exp(-entry_raw.astype(np.float64)))
    prob[~np.isfinite(e)] = np.nan
    return {"test_occ_pred": pred.astype(np.float32), "test_occ_l1": np.abs(pred - y).mean(axis=-1).T,
            "test_entry_prob": prob.T, "test_entry_brier": ((prob - e) ** 2).T}


# ── stage: train (one arm) ────────────────────────────────────────────────────────────────────────────────────────

def run_train(args, wb, hcfg: dict, fcfg: dict, labs: dict) -> None:
    out_dir = args.output_root / args.variant
    finals = ([out_dir / f"{n}.npy" for n in ARM_ARRAYS]
              + [out_dir / f"head_{t}.pt" for t in TASKS] + [out_dir / "selection.json"])
    if all(f.exists() for f in finals) and not is_recompute(args.cache_policy):
        print(f"  [keep] {out_dir} heads complete -- skipping (--cache-policy 2 to redo)")
        return
    for f in finals:
        guarded_delete(f, args.cache_policy, f.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    fc = fcfg["features"]
    n_cells = fc["pool_t"] * fc["pool_h"] * fc["pool_w"]
    roots = {"train": args.features_train, "val": args.features_val, "test": args.features_test}
    feats = {s: load_features(roots[s], args.variant, labs[s], n_cells) for s in SPLITS}
    dims = {s: feats[s].shape[2] for s in SPLITS}
    if len(set(dims.values())) != 1:
        sys.exit(f"FATAL: {args.variant} features have different widths per split: {dims}")
    data = make_inputs(labs, feats, hcfg["head"]["label_inputs"], args.device)
    del feats
    kinds, tcfg = hcfg["head"]["types"], hcfg["train"]
    n_runs = len(TASKS) * len(kinds) * len(tcfg["lrs"]) * len(tcfg["weight_decays"])
    print(f"G16 heads: {args.variant}, train/val/test = {len(labs['train']['clip_keys'])}/"
          f"{len(labs['val']['clip_keys'])}/{len(labs['test']['clip_keys'])} clips, {n_cells} cells x {dims['train']}, "
          f"{n_runs} head trainings on {args.device}")
    t0 = time.time()
    pbar = make_pbar(total=n_runs, desc="m12i_heads", unit="head")
    res = {t: select_and_test(t, kinds, data, hcfg["head"], tcfg, args.device, pbar) for t in TASKS}
    pbar.close()
    arrays = test_outputs(labs, res["occupancy"]["raw_test"], res["entry"]["raw_test"])
    arrays["clip_keys"] = labs["test"]["clip_keys"]
    for n in ARM_ARRAYS:
        np.save(out_dir / f"{n}.npy", arrays[n])
    for t in TASKS:
        torch.save({"state_dict": res[t]["model"].state_dict(), "chosen": res[t]["chosen"], "head": hcfg["head"]},
                   out_dir / f"head_{t}.pt")
    names, _ = occupancy_targets(labs["test"])
    pers = persistence_by_target(labs["test"])
    test_means = {"occupancy_l1": {n: round(float(np.nanmean(arrays["test_occ_l1"][k])), 7) for k, n in enumerate(names)},
                  "persistence_l1": {n: round(float(np.nanmean(pers[k])), 7) for k, n in enumerate(names)},
                  "entry_brier": [round(float(np.nanmean(b)), 7) for b in arrays["test_entry_brier"]]}
    sel = {"variant": args.variant, "n_clips": {s: int(len(labs[s]["clip_keys"])) for s in SPLITS},
           "feature_shape": [n_cells, int(dims["train"])], "device": args.device,
           "tasks": {t: {"chosen": res[t]["chosen"], "trace": res[t]["trace"]} for t in TASKS},
           "test_means": test_means, "seconds": round(time.time() - t0, 1)}
    save_json_checkpoint(sel, out_dir / "selection.json")
    for t in TASKS:
        c = res[t]["chosen"]
        flag = "  NOTE: picked the untrained head (epoch 0)" if c["fell_back_to_init"] else ""
        print(f"  {t}: {c['type']} lr={c['lr']} wd={c['weight_decay']} epoch {c['best_epoch']} "
              f"val {c['val_score']:.6f} (initial {c['val_init_score']:.6f}){flag}")
    occ = "  ".join(f"{n} {test_means['occupancy_l1'][n]:.5f} (persistence {test_means['persistence_l1'][n]:.5f})"
                    for n in names)
    print(f"  test occupancy L1: {occ}  ({sel['seconds']}s)")
    log_metrics(wb, {f"test_{n}_l1": v for n, v in test_means["occupancy_l1"].items()})


# ── stage: summary (every arm) ────────────────────────────────────────────────────────────────────────────────────

def grid_alone_linear(labs: dict, pcfg: dict) -> dict:
    """Table 14's grid-alone probe under G16's protocol: ridge on the label inputs for the residual from persistence
    (alpha picked by validation L1) per occupancy target, L2 logistic per entry horizon (C picked by validation log
    loss); fitted on train, scored on test. Same inputs, grids and clipping as utils.road_user_forecast.fit_fold."""
    x = {s: label_only_inputs(labs[s]) for s in SPLITS}
    z_tr, z_va = standardize(x["train"], x["val"])
    _, z_te = standardize(x["train"], x["test"])
    y = {s: occupancy_targets(labs[s])[1] for s in SPLITS}
    last = {s: labs[s]["occ_last"] for s in SPLITS}
    alphas, cs = pcfg["ridge_alphas"], pcfg["logistic_Cs"]
    pred = np.full(y["test"].shape, np.nan)
    chosen_alpha = []
    for k in range(y["train"].shape[1]):
        tr, va = np.isfinite(y["train"][:, k, 0]), np.isfinite(y["val"][:, k, 0])
        res = y["train"][tr, k] - last["train"][tr]
        pv = np.clip(last["val"][va][None] + ridge_predict(z_tr[tr], res, z_va[va], alphas), 0.0, 1.0)
        ia = int(np.argmin(np.abs(pv - y["val"][va, k][None]).mean(axis=(1, 2))))
        chosen_alpha.append(alphas[ia])
        pred[:, k] = np.clip(last["test"] + ridge_predict(z_tr[tr], res, z_te, [alphas[ia]])[0], 0.0, 1.0)
    e = {s: labs[s]["entry"] for s in SPLITS}
    prob = np.full(e["test"].shape, np.nan)
    chosen_c = []
    for h in range(e["train"].shape[1]):
        tr, va, te = (np.isfinite(e[s][:, h]) for s in SPLITS)
        loss = [log_loss(e["val"][va, h], logistic_predict(z_tr[tr], e["train"][tr, h], z_va[va], c, pcfg),
                         labels=[0, 1]) for c in cs]
        ic = int(np.argmin(loss))
        chosen_c.append(cs[ic])
        prob[te, h] = logistic_predict(z_tr[tr], e["train"][tr, h], z_te[te], cs[ic], pcfg)
    return {"occ_l1": np.abs(pred - y["test"]).mean(axis=-1).T, "entry_prob": prob.T,
            "alpha": chosen_alpha, "C": chosen_c}


DEGENERATE = "every clip has the same difference (e.g. a head that kept its untrained, persistence output)"


def paired_interval(head: np.ndarray, ref: np.ndarray, keys: np.ndarray) -> dict:
    """Head minus reference per clip: mean with clip BCa and video-clustered paired intervals (the same clips for
    both). FATAL when the two cover different clips. When every difference is the same value c (BCa is undefined on
    a constant sample) both intervals are exactly [c, c] and the record says so."""
    if head.shape != ref.shape:
        raise RuntimeError(f"head {head.shape} and reference {ref.shape} differ in shape")
    if not np.array_equal(np.isfinite(head), np.isfinite(ref)):
        raise RuntimeError("head and reference cover different clips")
    delta = head - ref
    ok = np.isfinite(delta)
    if ok.any() and np.all(delta[ok] == delta[ok][0]):
        c = round(float(delta[ok][0]), 6)
        k = [str(x) for x in keys[ok]]
        return {"mean": c, "n": int(ok.sum()), "degenerate": DEGENERATE,
                "clip_bca": {"mean": c, "ci_lo": c, "ci_hi": c, "ci_half": 0.0, "n": int(ok.sum())},
                "video_clustered": video_clustered_ci(delta[ok], k, N_BOOTSTRAP, CI_LEVEL, _DEFAULT_SEED)}
    return interval(delta, keys)


def family_interval(deltas: np.ndarray, vids: np.ndarray) -> dict:
    """deltas (S, N): one family's per-clip differences, a row per seed, on the same clips. Crossed seed x video
    bootstrap (utils.g6_horizon_report.seed_video_interval; one seed = videos only). A constant table (every seed and
    clip the same value c) has the exact interval [c, c], recorded as degenerate."""
    ok = np.isfinite(deltas)
    if not (ok == ok[0]).all():
        raise RuntimeError("the seeds of a family cover different clips")
    d, v = deltas[:, ok[0]], vids[ok[0]]
    if d.size and np.all(d == d.flat[0]):
        c = round(float(d.flat[0]), 7)
        return {"n_seeds": int(d.shape[0]), "interval_method": "degenerate", "mean": c, "ci": [c, c],
                "degenerate": DEGENERATE}
    uniq, inv = np.unique(v, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    sums = np.stack([np.bincount(inv, weights=row, minlength=len(uniq)) for row in d])
    return seed_video_interval(mean_fn(sums, counts), d.shape[0], len(uniq))


def verdict(entry: dict, lower_better: bool) -> str:
    """From the video-clustered interval of head minus reference."""
    lo, hi = entry["video_clustered"]["ci_lo"], entry["video_clustered"]["ci_hi"]
    if (hi < 0) if lower_better else (lo > 0):
        return "head better"
    if (lo > 0) if lower_better else (hi < 0):
        return "head worse"
    return "not separable"


def load_arm(root: Path, variant: str, keys: np.ndarray) -> dict:
    d = Path(root) / variant
    got = np.load(d / "clip_keys.npy", allow_pickle=False)
    if not np.array_equal(got, keys):
        raise RuntimeError(f"{variant}: test clip keys differ from the labels file (re-run its train stage)")
    out = {n: np.load(d / f"{n}.npy", allow_pickle=False) for n in ARM_ARRAYS if n != "clip_keys"}
    out["selection"] = json.loads((d / "selection.json").read_text())
    return out


def run_summary(args, hcfg: dict, fcfg: dict, labs: dict) -> None:
    if args.out.exists() and not is_recompute(args.cache_policy):
        print(f"  [keep] {args.out} exists -- skipping (--cache-policy 2 to redo)")
        return
    guarded_delete(args.out, args.cache_policy, args.out.name)
    lab = labs["test"]
    keys, vids = lab["clip_keys"], lab["video_ids"]
    names, _ = occupancy_targets(lab)
    arms = roster(hcfg)
    data = {v: load_arm(args.heads_root, v, keys) for _f, _t, v in arms}
    t0 = time.time()
    pers = persistence_by_target(lab)
    n_threads = read_cgroup_cpu_limit() or len(os.sched_getaffinity(0))
    with threadpool_limits(limits=n_threads):
        lin = grid_alone_linear(labs, fcfg["probe"])
        t14 = label_probe(lab, fcfg["probe"])            # Table 14's cross-fitted grid-alone probe, reproduced
    print(f"  references: persistence, grid-alone linear (alpha {lin['alpha']}, C {lin['C']}), Table 14 cross-fit "
          f"({time.time() - t0:.0f}s); grid-alone MLP training on {args.device}")
    mlp_data = make_inputs(labs, None, True, args.device)
    pbar = make_pbar(total=len(TASKS) * len(hcfg["train"]["lrs"]) * len(hcfg["train"]["weight_decays"]),
                     desc="m12i_grid_alone_mlp", unit="head")
    mlp = {t: select_and_test(t, ["mlp"], mlp_data, hcfg["head"], hcfg["train"], args.device, pbar) for t in TASKS}
    pbar.close()
    mlp_out = test_outputs(labs, mlp["occupancy"]["raw_test"], mlp["entry"]["raw_test"])
    refs = {"persistence": {"occ_l1": pers},
            "grid_alone_linear": {"occ_l1": lin["occ_l1"], "entry_prob": lin["entry_prob"]},
            "grid_alone_mlp": {"occ_l1": mlp_out["test_occ_l1"], "entry_prob": mlp_out["test_entry_prob"]},
            "table14_grid_alone": {"entry_prob": t14["entry_prob"].T}}
    e_all = lab["entry"]
    n_h = e_all.shape[1]
    out = {"labels": {s: str(p) for s, p in zip(SPLITS, (args.labels_train, args.labels_val, args.labels_test))},
           "n_clips": {s: int(len(labs[s]["clip_keys"])) for s in SPLITS}, "n_test_videos": int(len(np.unique(vids))),
           "occupancy_targets": names, "entry_horizons_s": lab["horizons_s"].tolist(),
           "n_resamples": N_BOOTSTRAP, "ci_level": CI_LEVEL, "head_config": hcfg,
           "reference": {"grid_alone_linear_choice": {"alpha": lin["alpha"], "C": lin["C"]},
                         "grid_alone_mlp_choice": {t: mlp[t]["chosen"] for t in TASKS},
                         "occupancy": {}, "entry": []},
           "arms": {}, "families": {}}
    r = out["reference"]
    for k, n in enumerate(names):
        r["occupancy"][n] = {ref: interval(refs[ref]["occ_l1"][k], keys)
                             for ref in ("persistence", "grid_alone_linear", "grid_alone_mlp")}
        r["occupancy"][n]["grid_alone_linear_minus_persistence"] = paired_interval(lin["occ_l1"][k], pers[k], keys)
    r["occupancy"]["occ_second_half"]["table14_grid_alone_residual"] = interval(t14["occ_res_l1"], keys)
    for h in range(n_h):
        ok = np.isfinite(e_all[:, h])
        r["entry"].append({"horizon_s": float(lab["horizons_s"][h]), "n_eligible": int(ok.sum()),
                           "n_positive": int(np.nansum(e_all[:, h])),
                           **{f"{ref}_auroc": auc_interval(e_all[ok, h], [refs[ref]["entry_prob"][h][ok]], vids[ok])
                              for ref in ("grid_alone_linear", "grid_alone_mlp", "table14_grid_alone")},
                           "grid_alone_linear_brier": interval((lin["entry_prob"][h] - e_all[:, h]) ** 2, keys)})
    print(f"{'reference':52s} " + "  ".join(
        f"{n}: persistence {r['occupancy'][n]['persistence']['mean']:.5f} grid-alone linear "
        f"{r['occupancy'][n]['grid_alone_linear']['mean']:.5f} MLP {r['occupancy'][n]['grid_alone_mlp']['mean']:.5f}"
        for n in names) + "  entry AUROC grid-alone linear " + " ".join(
        f"{e['horizon_s']:.0f}s={e['grid_alone_linear_auroc']['value']:.3f}" for e in r["entry"]))
    pbar = make_pbar(total=len(arms), desc="m12i_summary", unit="arm")
    for _fam, _tok, v in arms:
        d = data[v]
        row = {"chosen": {t: d["selection"]["tasks"][t]["chosen"] for t in TASKS}, "occupancy": {}, "entry": []}
        for k, n in enumerate(names):
            cell = {"l1": interval(d["test_occ_l1"][k], keys)}
            for ref in ("persistence", "grid_alone_linear", "grid_alone_mlp"):
                cell[f"minus_{ref}"] = paired_interval(d["test_occ_l1"][k], refs[ref]["occ_l1"][k], keys)
                cell[f"minus_{ref}"]["verdict"] = verdict(cell[f"minus_{ref}"], lower_better=True)
            row["occupancy"][n] = cell
        for h in range(n_h):
            ok = np.isfinite(e_all[:, h])
            y, p = e_all[ok, h], d["test_entry_prob"][h][ok]
            ent = {"horizon_s": float(lab["horizons_s"][h]), "auroc": auc_interval(y, [p], vids[ok]),
                   "brier": interval(d["test_entry_brier"][h], keys)}
            for ref in ("grid_alone_linear", "grid_alone_mlp", "table14_grid_alone"):
                ent[f"auroc_minus_{ref}"] = auc_interval(y, [refs[ref]["entry_prob"][h][ok], p], vids[ok])
            ent["brier_minus_grid_alone_linear"] = paired_interval(
                d["test_entry_brier"][h], (lin["entry_prob"][h] - e_all[:, h]) ** 2, keys)
            row["entry"].append(ent)
        out["arms"][v] = row
        occ = "  ".join(f"{n} {row['occupancy'][n]['l1']['mean']:.5f} vs persistence "
                        f"{row['occupancy'][n]['minus_persistence']['mean']:+.5f}"
                        f"[{row['occupancy'][n]['minus_persistence']['video_clustered']['ci_lo']:+.5f},"
                        f"{row['occupancy'][n]['minus_persistence']['video_clustered']['ci_hi']:+.5f}]" for n in names)
        ent = "  ".join(f"{e['horizon_s']:.0f}s AUROC {e['auroc']['value']:.3f} vs grid-alone "
                        f"{e['auroc_minus_grid_alone_linear']['value']:+.3f}"
                        f"[{e['auroc_minus_grid_alone_linear']['ci_lo']:+.3f},"
                        f"{e['auroc_minus_grid_alone_linear']['ci_hi']:+.3f}]" for e in row["entry"])
        print(f"{v:52s} {occ}  {ent}")
        pbar.update(1)
    pbar.close()
    for fam in hcfg["families"]:
        members = [v for f, _t, v in arms if f == fam]
        fr = {"arms": members, "occupancy": {}, "entry_brier_minus_grid_alone_linear": []}
        for k, n in enumerate(names):
            fr["occupancy"][n] = {f"minus_{ref}": family_interval(
                np.stack([data[v]["test_occ_l1"][k] - refs[ref]["occ_l1"][k] for v in members]), vids)
                for ref in ("persistence", "grid_alone_linear")}
        for h in range(n_h):
            lin_b = (lin["entry_prob"][h] - e_all[:, h]) ** 2
            fr["entry_brier_minus_grid_alone_linear"].append(
                family_interval(np.stack([data[v]["test_entry_brier"][h] - lin_b for v in members]), vids))
        out["families"][fam] = fr
        print(f"  family {fam} ({len(members)} seeds): " + "  ".join(
            f"{n} minus persistence {fr['occupancy'][n]['minus_persistence']['mean']:+.5f}"
            f"[{fr['occupancy'][n]['minus_persistence']['ci'][0]:+.5f},"
            f"{fr['occupancy'][n]['minus_persistence']['ci'][1]:+.5f}]" for n in names))
    out["seconds"] = round(time.time() - t0, 1)
    save_json_checkpoint(out, args.out)
    print(f"wrote {args.out}")


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _common(p: argparse.ArgumentParser, labels: bool) -> None:
    m = p.add_mutually_exclusive_group(required=True)
    for flag in ("--SANITY", "--POC", "--FULL"):
        m.add_argument(flag, action="store_true")
    p.add_argument("--device", required=True, choices=["cpu", "cuda"], help="where the heads train")
    p.add_argument("--config", type=Path, required=True, help="configs/eval/forecast_head.yaml")
    p.add_argument("--forecast-config", type=Path, required=True, help="configs/eval/road_user_forecast.yaml")
    if labels:
        for s in SPLITS:
            p.add_argument(f"--labels-{s}", type=Path, required=True, help=f"{s} labels.npz (road_user_forecast.py)")
    add_cache_policy_arg(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arms", help="print the roster as <variant>|<hf_dir> lines")
    a.add_argument("--config", type=Path, required=True, help="configs/eval/forecast_head.yaml")
    t = sub.add_parser("train", help="select and test the heads of one arm")
    _common(t, labels=True)
    t.add_argument("--variant", required=True, help="arm_prefix + encoder token (one arm of the config)")
    for s in SPLITS:
        t.add_argument(f"--features-{s}", type=Path, required=True, help=f"m12h --output-root of the {s} features")
    t.add_argument("--output-root", type=Path, required=True)
    add_wandb_args(t)
    s = sub.add_parser("summary", help="references and intervals over every arm of the config")
    _common(s, labels=True)
    s.add_argument("--heads-root", type=Path, required=True, help="the --output-root of the train stage")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "arms":
        print("\n".join(arm_specs(load_head_config(args.config))))
        return
    args.cache_policy = resolve_cache_policy_interactive(args.cache_policy)
    if args.device == "cuda":
        check_gpu()
    else:
        torch.set_num_threads(read_cgroup_cpu_limit() or len(os.sched_getaffinity(0)))
    hcfg, fcfg = load_head_config(args.config), load_config(args.forecast_config)
    labs = load_splits({"train": args.labels_train, "val": args.labels_val, "test": args.labels_test}, fcfg)
    mode = "SANITY" if args.SANITY else ("POC" if args.POC else "FULL")
    t0 = time.time()
    if args.cmd == "train":
        if args.variant not in {v for _f, _t, v in roster(hcfg)}:
            sys.exit(f"FATAL: {args.variant} is not an arm of {args.config} (add it to families)")
        wb = init_wandb("m12i_forecast_head_train", mode, config={**vars(args), "head_config": hcfg},
                        enabled=not args.no_wandb)
        try:
            run_train(args, wb, hcfg, fcfg, labs)
        finally:
            finish_wandb(wb)
    else:
        run_summary(args, hcfg, fcfg, labs)
    print(f"m12i_forecast_head {args.cmd}: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        print(f"\nFATAL: {Path(__file__).name} crashed, traceback below", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
