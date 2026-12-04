"""iter18 B3 baseline helpers — continual-SSL regularizers: CaSSLe distillation + EWC Fisher.

Both are anti-forgetting baselines that vjepa_surgery must beat. Technique-agnostic (#49):
m09d_contssl_encoder.py calls these config-gated; ZERO `if technique` branches live here.

Gold standards (cited per src/CLAUDE.md "Training scripts MUST cite official gold-standard repo"):
  - CaSSLe : Fini, Gomes da Costa, Alameda-Pineda, Ricci, Alahari, Mairal,
             "Self-Supervised Models are Continual Learners", CVPR 2022 (arXiv:2112.04215).
             https://github.com/DonkeyShot21/cassle  (cassle/distillers/predictive.py)
             A learned predictor g (Linear→BatchNorm1d→ReLU→Linear, hidden 2048, λ=1 in the
             predictive distiller) maps the CURRENT model's representation onto the FROZEN
             previous model's representation; the SSL criterion itself is reused as the
             distillation loss, with stop-grad on the frozen target. Here the FROZEN teacher
             (SALT slot) IS the previous model, and the criterion is the V-JEPA loss
             mean(|p − z̄|^loss_exp)/loss_exp (utils.training.compute_jepa_loss), applied to the
             clip-level pooled feature (CaSSLe distills global embeddings, not tokens).
  - EWC    : Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks",
             PNAS 114(13):3521-3526, 2017, doi:10.1073/pnas.1611835114 (arXiv:1612.00796).
             reference impl https://github.com/moskomule/ewc.pytorch (EWC._diag_fisher / penalty)
             Diagonal empirical Fisher F_i = (1/N) Σ_n (∂L_n/∂θ_i)^2, ONE sample per backward,
             evaluated at θ* BEFORE any update; quadratic anchor L_ewc = λ Σ_i F_i (θ_i − θ*_i)^2
             (the reference impl's form: importance × Σ precision × (p − mean)^2, no 1/2).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

# Resume-anchor schema keys (save_training_checkpoint(..., extra=...)). Schema names like
# "student"/"predictor" in utils.training — not tunable values.
CASSLE_STATE_KEY = "contssl_cassle_head"
FISHER_STATE_KEY = "contssl_ewc_fisher"
CONTSSL_METHODS = ("cassle", "ewc")


# ───────────────────────── config validation (FAIL LOUD, before any GPU work) ─────────────────────────

def validate_contssl_cfg(cfg: dict) -> str:
    """Check the merged train config for the active continual-SSL method; return the method.

    Raises KeyError on a missing key and ValueError on an invalid value. Checks only the
    active method's block. Call AFTER the CLI recipe overrides are merged (teacher_mode
    arrives via --teacher-mode).
    """
    contssl = cfg["contssl"]
    method = contssl["method"]
    if method not in CONTSSL_METHODS:
        raise ValueError(f"contssl.method must be one of {CONTSSL_METHODS}, got {method!r}")
    # The regularizer IS this arm's anchor; the uniform L2 drift would make it a double anchor.
    if cfg["drift_control"]["enabled"]:
        raise ValueError(f"contssl.method={method!r} requires drift_control.enabled=false "
                         f"(the {method} term is the anchor; drift would double-anchor)")
    if method == "cassle":
        c = contssl["cassle"]
        if not (isinstance(c["hidden_dim"], int) and c["hidden_dim"] > 0):
            raise ValueError(f"contssl.cassle.hidden_dim must be a positive int, got {c['hidden_dim']!r}")
        for key in ("weight", "head_lr_multiplier"):
            if not float(c[key]) > 0.0:
                raise ValueError(f"contssl.cassle.{key} must be > 0, got {c[key]!r}")
        # CaSSLe distills to the PREVIOUS model. An EMA teacher would be the moving student
        # itself (BYOL-style self-distillation), not CaSSLe.
        if cfg["surgery"]["teacher_mode"] != "FROZEN":
            raise ValueError(f"contssl.method='cassle' needs the FROZEN previous model as the "
                             f"distillation target; got surgery.teacher_mode="
                             f"{cfg['surgery']['teacher_mode']!r} (check --teacher-mode / "
                             f"TEACHER_MODE_OVERRIDE)")
        # N26 shared forward: the student feature comes from the motion_aux full-clip forward, so
        # motion_aux must run. `enabled` is the per-mode dict before merge_config_with_args and a
        # bool after it; both forms are checked (the trainer validates after the merge).
        if not isinstance(c["shared_forward"], bool):
            raise ValueError(f"contssl.cassle.shared_forward must be a bool, got {c['shared_forward']!r}")
        if c["shared_forward"]:
            ma_on = cfg["motion_aux"]["enabled"]
            ma_on = all(ma_on.values()) if isinstance(ma_on, dict) else ma_on
            if ma_on is not True:
                raise ValueError("contssl.cassle.shared_forward=true reuses the motion_aux student "
                                 "forward, but motion_aux is off (motion_aux.enabled="
                                 f"{cfg['motion_aux']['enabled']!r}; check --no-motion-aux)")
    else:
        e = contssl["ewc"]
        if not float(e["lambda"]) > 0.0:
            raise ValueError(f"contssl.ewc.lambda must be > 0, got {e['lambda']!r}")
        if not (isinstance(e["n_fisher_samples"], int) and e["n_fisher_samples"] > 0):
            raise ValueError(f"contssl.ewc.n_fisher_samples must be a positive int, "
                             f"got {e['n_fisher_samples']!r}")
    return method


# ───────────────────────── CaSSLe (Fini CVPR'22) ─────────────────────────

def build_cassle_predictor(d_encoder: int, hidden_dim: int) -> nn.Module:
    """CaSSLe predictor g — the BN-MLP that maps current-feature → frozen-prev-feature.

    Matches the cassle repo's `distill_predictor` (Linear→BN→ReLU→Linear). Trainable (added to the
    optimizer via attach_cassle_to_optimizer); discarded at export (eval uses the encoder only).
    """
    return nn.Sequential(
        nn.Linear(d_encoder, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, d_encoder),
    )


def attach_cassle_to_optimizer(optimizer, cassle_head: "nn.Module | None",
                               base_lr: float, head_lr_multiplier: float) -> None:
    """Add g's params as a separate optimizer group (own LR, no weight decay). No-op when None.

    Mirrors motion_aux_loss.attach_motion_aux_to_optimizer so g's LR scales independently of
    the encoder LR.
    """
    if cassle_head is None:
        return
    optimizer.add_param_group({
        "params":       list(cassle_head.parameters()),
        "lr":           base_lr * head_lr_multiplier,
        "weight_decay": 0.0,
        "name":         "cassle_predictor",
    })


def cassle_distill_loss(pred: torch.Tensor, target: torch.Tensor, loss_exp: float) -> torch.Tensor:
    """The V-JEPA criterion reused as the CaSSLe distillation loss (stop-grad on the target).

    Same form as utils.training.compute_jepa_loss: mean(|pred − target|^loss_exp) / loss_exp.
    loss_exp = 1 gives the L1 the V-JEPA 2.1 recipe trains with.
    """
    return torch.mean(torch.abs(pred - target.detach()) ** loss_exp) / loss_exp


def _pooled_feature(encoder, clips: torch.Tensor) -> torch.Tensor:
    """(B, N, D) last-layer tokens → (B, D) clip feature (mean over tokens)."""
    z = encoder(clips)
    if isinstance(z, (list, tuple)):
        z = z[-1]
    return z.mean(dim=1)


def run_cassle_step(student, teacher, cassle_head: "nn.Module | None",
                    batch_clips: torch.Tensor, scaler, mp_cfg: dict, dtype,
                    weight_cassle: float, loss_exp: float) -> float:
    """One CaSSLe distillation forward+backward over the macro-batch. Returns the distill loss.

    g(pool(student(x))) is trained to predict pool(teacher(x)) — the FROZEN previous model's
    feature (stop-grad). Scaled backward accumulates onto the SAME param.grad buffer as the JEPA
    grads (single optimizer.step consumes both), exactly like run_motion_aux_step.

      - returns 0.0 when cassle_head is None (the ewc arm).
      - raises RuntimeError when the distill term cannot backprop (no scaler, or no grad path into
        the student/g) — a CaSSLe arm whose distillation silently skips backward is plain full-FT.
      - re-raises torch.cuda.OutOfMemoryError so the caller's per-step OOM handler wins.

    Both encoders emit hierarchical (B, N, 4*D) at train time; we toggle return_hierarchical OFF
    for these forwards so the pooled feature is (B, D) — g expects D, not 4*D. try/finally restores.
    """
    if cassle_head is None:
        return 0.0
    if scaler is None:
        raise RuntimeError("run_cassle_step: scaler is None — the distillation term would never "
                           "backprop. Pass the trainer's torch.amp.GradScaler (enabled=False under bf16).")
    # PEFT-safety parity with run_motion_aux_step (no-op here — m09d is full-FT, no PeftModel).
    if hasattr(student, "get_base_model"):
        student = student.get_base_model()
    s_had_hier = getattr(student, "return_hierarchical", None)
    t_had_hier = getattr(teacher, "return_hierarchical", None)
    if s_had_hier is True:
        student.return_hierarchical = False
    if t_had_hier is True:
        teacher.return_hierarchical = False
    try:
        with torch.amp.autocast("cuda", enabled=mp_cfg["enabled"], dtype=dtype):
            z_student = _pooled_feature(student, batch_clips)            # (B, D)
            with torch.no_grad():
                z_teacher = _pooled_feature(teacher, batch_clips)        # (B, D) frozen prev-model feature
            pred = cassle_head(z_student)                                # g: current → predict frozen
            cassle_loss = cassle_distill_loss(pred, z_teacher, loss_exp)
            cassle_scaled = cassle_loss * float(weight_cassle)
        if not cassle_scaled.requires_grad:
            raise RuntimeError("run_cassle_step: distillation loss has no grad path (student and g "
                               "both frozen?) — refusing a silent no-op CaSSLe step.")
        scaler.scale(cassle_scaled).backward()
        return float(cassle_loss.detach().item())
    finally:
        if s_had_hier is not None:
            student.return_hierarchical = s_had_hier
        if t_had_hier is not None:
            teacher.return_hierarchical = t_had_hier


class CassleSharedForwardLoss:
    """The CaSSLe term on REUSED forwards (N26, contssl.cassle.shared_forward=true).

    Same loss as run_cassle_step, without its two extra full-clip forwards:
      - target  = the FROZEN teacher's pooled final-layer feature, collected by
                  utils.training._train_step_grad_accum(..., teacher_pool_sink=teacher_pools)
                  from the JEPA target forward (one (micro_bs, D) entry per micro-batch);
      - student = the pooled feature of the motion_aux full-clip forward: pass this object as
                  utils.motion_aux_loss.run_motion_aux_step(..., pooled_loss_fn=...), which calls
                  it once and backprops weight·L_cassle together with the motion_aux loss.
    value() returns the unweighted distillation loss (logged as loss_cassle, as before).
    """

    def __init__(self, cassle_head: nn.Module, teacher_pools: list, weight_cassle: float,
                 loss_exp: float):
        if not teacher_pools:
            raise RuntimeError("CassleSharedForwardLoss: teacher_pools is empty — the JEPA step did "
                               "not fill teacher_pool_sink, so there is no distillation target")
        self.cassle_head = cassle_head
        self.z_teacher = torch.cat(teacher_pools, dim=0)                  # (B, D), no grad
        self.weight_cassle = float(weight_cassle)
        self.loss_exp = loss_exp
        self._loss = None

    def __call__(self, z_student: torch.Tensor) -> torch.Tensor:
        if z_student.shape != self.z_teacher.shape:
            raise RuntimeError(f"CassleSharedForwardLoss: student feature {tuple(z_student.shape)} "
                               f"!= teacher target {tuple(self.z_teacher.shape)} — the two reused "
                               f"forwards did not see the same batch")
        if self._loss is not None:
            raise RuntimeError("CassleSharedForwardLoss: called twice for one step")
        loss = cassle_distill_loss(self.cassle_head(z_student), self.z_teacher, self.loss_exp)
        self._loss = loss.detach()
        return loss * self.weight_cassle

    def value(self) -> float:
        if self._loss is None:
            raise RuntimeError("CassleSharedForwardLoss: value() before the motion_aux forward "
                               "called it — the CaSSLe term did not run this step")
        return float(self._loss.item())


# ───────────────────────── EWC (Kirkpatrick PNAS'17) ─────────────────────────

def init_fisher(student) -> dict:
    """Zero diagonal-Fisher accumulator over the CURRENTLY trainable params."""
    return {n: torch.zeros_like(p, device=p.device)
            for n, p in student.named_parameters() if p.requires_grad}


def accumulate_fisher(student, fisher: dict, grad_scale: float) -> None:
    """Add (∂L/∂θ)^2 of the CURRENT grads into `fisher` (a SUM; estimate_empirical_fisher divides).

    grad_scale = scaler.get_scale() (1.0 when the GradScaler is disabled, e.g. bf16). Live grads are
    loss-scaled under fp16; dividing by grad_scale puts the Fisher in the true-gradient domain.
    Raises RuntimeError on a non-finite grad (an fp16 overflow would poison the anchor for the
    whole run).
    """
    inv = 1.0 / float(grad_scale)
    for n, p in student.named_parameters():
        if p.requires_grad and p.grad is not None and n in fisher:
            g = p.grad.detach().float() * inv
            if not torch.isfinite(g).all():
                raise RuntimeError(f"accumulate_fisher: non-finite gradient in {n} "
                                   f"(grad_scale={grad_scale}) — Fisher would be poisoned")
            fisher[n] += g * g


def estimate_empirical_fisher(student, sample_backwards: Iterable[Callable[[], object]],
                              grad_scale: float, zero_grad: Callable[[], None]) -> tuple[dict, int]:
    """Kirkpatrick diagonal empirical Fisher at the CURRENT θ (call before any optimizer step, θ = θ*).

    Each element of `sample_backwards` runs forward+backward of ONE sample's loss (its grads land in
    p.grad). F_i = (1/N) Σ_n (∂L_n/∂θ_i)^2 over the N yielded samples — per-sample squares, as in
    ewc.pytorch's _diag_fisher (the square of a batch-mean gradient is a different, smaller quantity).
    `zero_grad` clears every module the backward touches (student, predictor, ...); it runs before
    each sample and once at the end so no Fisher-pass gradient leaks into the first training step.
    Returns (fisher, N). Raises RuntimeError when no sample was yielded.
    """
    fisher = init_fisher(student)
    n = 0
    for backward_one in sample_backwards:
        zero_grad()
        backward_one()
        accumulate_fisher(student, fisher, grad_scale)
        n += 1
    if n == 0:
        raise RuntimeError("estimate_empirical_fisher: zero samples — EWC would anchor nothing")
    for f in fisher.values():
        f.div_(float(n))
    zero_grad()
    return fisher, n


def add_ewc_grads(student, fisher: dict, theta_star: dict, lam: float) -> float:
    """Add the analytic EWC gradient 2λ F_i (θ_i − θ*_i) DIRECTLY onto p.grad; return the scalar penalty
    λ Σ_i F_i (θ_i − θ*_i)^2 for logging (Kirkpatrick 2017).

    Closed-form grad bypasses autograd — materializing (θ−θ*)^2 over a 2B-param model is ~15 GB of
    intermediates, and the analytic grad is exact. MUST be called AFTER scaler.unscale_(optimizer) so the
    JEPA grads are already in the true-gradient domain — the added grad is unscaled to match. theta_star =
    pretrained-init CPU clones, moved to the param's device one tensor at a time (no full-model GPU copy).
    """
    device = next(student.parameters()).device
    total = torch.zeros((), device=device)
    for n, p in student.named_parameters():
        if p.requires_grad and n in fisher and n in theta_star:
            diff = p.detach() - theta_star[n].to(p.device)
            grad = (2.0 * float(lam)) * fisher[n] * diff
            if p.grad is None:
                p.grad = grad.to(p.dtype)
            else:
                p.grad.add_(grad.to(p.grad.dtype))
            total += (float(lam) * fisher[n] * diff * diff).sum()
    return float(total.item())


# ───────────────────────── resume state (rides save_training_checkpoint extra=) ─────────────────────────

def contssl_resume_state(cassle_head: "nn.Module | None", fisher: "dict | None") -> dict:
    """The regularizer state a resume anchor must carry: g's weights (cassle) or the Fisher (ewc).

    Without it a resumed CaSSLe arm restarts g from random init (while its optimizer moments are
    restored) and a resumed EWC arm anchors with an all-zero Fisher, i.e. no anchor at all.
    """
    state = {}
    if cassle_head is not None:
        state[CASSLE_STATE_KEY] = cassle_head.state_dict()
    if fisher is not None:
        state[FISHER_STATE_KEY] = fisher
    return state


def restore_contssl_state(ckpt: dict, cassle_head: "nn.Module | None",
                          ewc_enabled: bool) -> "dict | None":
    """Load g's weights in place (cassle) and return the saved Fisher (ewc) or None.

    Raises KeyError when the anchor lacks the active method's state (an anchor written before this
    state existed cannot resume the regularizer faithfully — restart the arm with --cache-policy 2).
    """
    if cassle_head is not None:
        if CASSLE_STATE_KEY not in ckpt:
            raise KeyError(f"resume anchor has no '{CASSLE_STATE_KEY}' (CaSSLe predictor g); "
                           f"restart the arm with --cache-policy 2")
        cassle_head.load_state_dict(ckpt[CASSLE_STATE_KEY])
    if not ewc_enabled:
        return None
    if FISHER_STATE_KEY not in ckpt:
        raise KeyError(f"resume anchor has no '{FISHER_STATE_KEY}' (EWC Fisher); "
                       f"restart the arm with --cache-policy 2")
    return ckpt[FISHER_STATE_KEY]
