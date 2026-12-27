"""CPU tests for plan row L6b (living plan row G13): the adaptation ladder on a second model family, VideoMAE v2 ViT-g.

Code under test:
  src/utils/videomae_v2.py            the VideoMAE v2 encoder behind the V-JEPA 2.1 encoder interface + release conversion
  src/utils/vjepa2_imports.py         get_vit_by_arch dispatch of configs/pipeline.yaml repo_archs
  src/m09a1_pretrain_encoder.py       model.predictor_init (fresh predictor), checkpoint_url null
  src/m09c1 / m09g / m09b             unchanged trainers, built and stepped on the VideoMAE encoder
  src/utils/predictor_eval.py         set_geometry (crop / patch / tubelet per --model-config) for m12d / m12e,
                                      set_geometry_from_model for the in-training validation trio (utils/probe_trio)
  src/utils/frozen_features.py        registry kind videomae_v2 (JEPA_TRAINABLE_KINDS), row geometry
  configs/model/videomae2_vitg.yaml, configs/train/*_videomae*_encoder.yaml, configs/arm_registry.yaml,
  configs/pipeline.yaml, configs/eval/probe_encoders.yaml, scripts/run_train.sh

What runs (tiny random weights and synthetic clips on CPU; the full-size model only on the meta device; no GPU, no
weight download, no training launch):
  encoder   the release's math (a frozen copy of its attention / block / position table below) reproduced to 1e-5,
            masked tokens keep their true positions, hierarchical layout and levels, fail-loud geometry checks, the
            full-size yaml model against the release checkpoint's 582-tensor header (tests/fixtures)
  convert   release safetensors -> native .pt (prefix, final norm, fresh intermediate norms, decoder dropped), and the
            end-of-run divergence gate reads it
  trainers  m09a1 plain (fresh predictor), m09c1 RAW, m09g RAW plus the dispersion penalty, m09b LoRA: each builds its
            model through its own build_model (LoRA: the m09b wrap) and runs one forward + backward of the shared JEPA
            step (utils.training._train_step_grad_accum) on the VideoMAE encoder with the real V-JEPA 2.1 predictor
  eval      set_geometry, token grid, mask generator and masked_predict_l1 at VideoMAE geometry, the frozen loader
  configs   every new arm's merged config differs from its 1B V-JEPA 2.1 twin only in the family lock and names, the
            model yaml differs from the 1B model yaml only in backbone-forced keys, the registry and run_train.sh
            list every new arm
What only a GPU run can show: bf16 numerics, memory and speed, the real 4.1 GB weights through the real loaders.

The devbox venv lacks PyAV, timm and einops (all in requirements_gpu.txt on the GPU box): import-only stubs are
registered (timm's drop_path is exact at drop rate 0, the only rate these models use; einops.rearrange is only used by
V-JEPA's audio patch embed). deps/vjepa2 must be present (setup_env_uv.sh setup_vjepa2 clones it).

Runs without pytest (same collector as tests/test_g15_dispersion.py).
USAGE (repo root):
    set -o pipefail; /workspace/cita_ecliptica/venv_CITA/bin/python -u tests/test_l6b_videomae.py \
        2>&1 | tee logs/test_l6b_videomae_$(date +%Y%m%d_%H%M%S).log
"""
import contextlib
import importlib
import importlib.machinery
import importlib.util
import json
import re
import sys
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def _stub(name: str, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _drop_path(x, drop_prob=0.0, training=False, scale_by_keep=True):
    """timm.models.layers.drop_path at drop rate 0 (identity); any other rate is not exercised here."""
    if drop_prob == 0.0 or not training:
        return x
    raise AssertionError("stub drop_path: a nonzero drop-path rate reached the test models")


def _rearrange(*args, **kwargs):
    raise AssertionError("stub einops.rearrange called (only V-JEPA's audio patch embed uses it)")


if importlib.util.find_spec("av") is None:
    _stub("av")                                                  # utils.video_io imports PyAV at import time
if importlib.util.find_spec("timm") is None:
    _stub("timm")
    _stub("timm.models")
    _stub("timm.models.layers", drop_path=_drop_path)
if importlib.util.find_spec("einops") is None:
    _stub("einops", rearrange=_rearrange)

if not (REPO / "deps" / "vjepa2" / "app" / "vjepa_2_1").is_dir():
    sys.exit("FATAL: deps/vjepa2 missing; clone it as setup_env_uv.sh setup_vjepa2 does "
             "(git clone --depth 1 https://github.com/facebookresearch/vjepa2.git deps/vjepa2)")

import utils.arm_registry as ar  # noqa: E402
import utils.dispersion_penalty as dp  # noqa: E402
import utils.frozen_features as ff  # noqa: E402
import utils.motion_aux_loss as ma  # noqa: E402
import utils.predictor_eval as pe  # noqa: E402
import utils.training as tr  # noqa: E402
import utils.videomae_v2 as vm  # noqa: E402
from utils.config import load_merged_config, load_train_config_with_extends  # noqa: E402
from utils.vjepa2_imports import get_vit_by_arch, get_vit_giant_xformers_2_1  # noqa: E402

CPU = torch.device("cpu")
MP_OFF = {"enabled": False}
DTYPE = torch.bfloat16                      # the trainers' dtype object (unused while autocast is off)
VMAE_YAML = "configs/model/videomae2_vitg.yaml"
VJEPA_1B_YAML = "configs/model/vjepa2_1_vitg.yaml"
FIXTURE = REPO / "tests" / "fixtures" / "videomae2_vitg_release_header.json"
TINY = {"family": "videomae_v2", "arch": "videomae_v2_vitg", "embed_dim": 32, "depth": 4, "num_heads": 2,
        "mlp_hidden_dim": 64, "qkv_bias": True, "norm_eps": 1e-6, "in_chans": 3, "pos_frames": 8, "crop_size": 56,
        "patch_size": 14, "tubelet_size": 2, "n_output_distillation": 4, "use_rope": True, "predict_all": True,
        "pred_depth": 4, "pred_embed_dim": 24, "pred_num_heads": 2, "num_mask_tokens": 2,
        "use_activation_checkpointing": False}
T_TINY, B = 8, 3                            # frames per tiny clip (4 temporal slots x 4 x 4 = 64 tokens), clips
SEEDS = {"": 42, "_seed2": 43, "_seed3": 44}
# new arm -> (1B V-JEPA 2.1 twin train yaml, extra allowed diff paths and their values)
TWINS = {}
for _sfx, _seed in SEEDS.items():
    TWINS[f"pretrain_videomae{_sfx}_encoder"] = ("pretrain_encoder", {"data.seed": _seed} if _sfx else {})
    TWINS[f"surgery_raw_videomae{_sfx}_encoder"] = (f"surgery_raw{_sfx}_encoder", {})
    TWINS[f"surgery_raw_dispersion_videomae{_sfx}_encoder"] = (f"surgery_raw_dispersion{_sfx}_encoder", {})
    TWINS[f"peft_lora_videomae{_sfx}_encoder"] = (f"peft_lora{_sfx}_encoder", {})
NAME_KEYS = {"backbone_family", "data.output_dir", "data.adapted_encoder"}
# model-yaml keys the backbone forces (configs/model/videomae2_vitg.yaml header); every other model key equals the 1B's
FORCED_MODEL_KEYS = {"model.family", "model.version", "model.arch", "model.num_heads", "model.mlp_hidden_dim",
                     "model.qkv_bias", "model.norm_eps", "model.in_chans", "model.pos_frames", "model.predictor_init",
                     "model.crop_size", "model.patch_size", "model.tubelet_size", "model.checkpoint_url",
                     "model.checkpoint_path", "model.source", "data.crop_size", "data.patch_size",
                     "data.tubelet_size"}


# ── fixtures ──────────────────────────────────────────────────────────────

def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


@contextlib.contextmanager
def _tiny_arch():
    """The repo arch reads its dims from the model yaml; tests build a tiny one instead."""
    real = vm.arch_model_config
    vm.arch_model_config = lambda arch: dict(TINY) if arch == TINY["arch"] else real(arch)
    try:
        yield
    finally:
        vm.arch_model_config = real


@contextlib.contextmanager
def _cuda_to_is_cpu():
    """CPU stand-in for the eval loaders' final .to(device='cuda', dtype=bf16): stay on CPU in float32."""
    real = torch.nn.Module.to

    def to(self, *args, **kwargs):
        if kwargs.get("device") == "cuda" or (args and args[0] == "cuda"):
            return self
        return real(self, *args, **kwargs)
    torch.nn.Module.to = to
    try:
        yield
    finally:
        torch.nn.Module.to = real


class Sizer:
    """AdaptiveBatchSizer stand-in: fixed sub-batch size, no OOM on CPU."""

    def __init__(self, size: int):
        self.size, self.min_size = size, 1

    def on_oom(self):
        raise AssertionError("unexpected OOM path on CPU")

    def after_batch_success(self):
        """No VRAM to watch on CPU: the size stays fixed."""


def _pipeline() -> dict:
    return yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())


def _tiny_encoder(seed: int = 0, ckpt_act: bool = False):
    torch.manual_seed(seed)
    with _tiny_arch():
        enc = get_vit_by_arch(TINY["arch"])(
            img_size=(TINY["crop_size"],) * 2, patch_size=TINY["patch_size"], num_frames=T_TINY,
            tubelet_size=TINY["tubelet_size"], use_sdpa=True, use_silu=False, wide_silu=True, uniform_power=False,
            use_rope=True, use_activation_checkpointing=ckpt_act)
    for p in enc.parameters():                     # off the zero / identity init, so every term of the math matters
        p.data.add_(0.05 * torch.randn_like(p))
    return enc


def _clips(seed: int = 0, n: int = B) -> torch.Tensor:
    return torch.randn(n, 3, T_TINY, TINY["crop_size"], TINY["crop_size"], generator=torch.Generator().manual_seed(seed))


def _release_sd(enc) -> dict:
    """A release-layout state dict ('model.' prefix, final norm 'model.norm', MAE decoder tensors) from `enc`."""
    last = len(enc.norms_block) - 1
    sd = {}
    for k, v in enc.state_dict().items():
        if k.startswith("norms_block."):
            if k.startswith(f"norms_block.{last}."):
                sd["model.norm." + k.split(".", 2)[2]] = v.clone()
            continue
        sd["model." + k] = v.clone()
    sd["model.decoder.blocks.0.norm1.weight"] = torch.ones(8)
    sd["model.encoder_to_decoder.weight"] = torch.zeros(8, TINY["embed_dim"])
    sd["model.mask_token"] = torch.zeros(1, 1, 8)
    return sd


def _tiny_model_yaml(tmp: Path) -> Path:
    real = yaml.safe_load((REPO / VMAE_YAML).read_text())
    real["model"].update(TINY)
    path = tmp / "videomae_tiny.yaml"
    path.write_text(yaml.safe_dump(real))
    return path


def _converted_ckpt(tmp: Path, enc) -> Path:
    from safetensors.torch import save_file
    st = tmp / "release.safetensors"
    save_file({k: v.contiguous() for k, v in _release_sd(enc).items()}, str(st))
    out = tmp / "videomae_tiny_native.pt"
    with _tiny_arch():
        vm.convert(_tiny_model_yaml(tmp), st, out)
    return out


def _tiny_cfg(arm: str, ckpt: Path = None) -> dict:
    cfg = load_merged_config(VMAE_YAML, _pipeline()["arm_train_configs"][arm])
    cfg["model"].update(TINY)
    if ckpt is not None:
        cfg["model"]["checkpoint_path"] = str(ckpt)
    cfg["data"]["num_frames"] = T_TINY
    for k in ("crop_size", "patch_size", "tubelet_size"):
        cfg["data"][k] = TINY[k]
    return cfg


def _masks(cfg: dict, seed: int = 0):
    torch.manual_seed(seed)
    enc, pred = [], []
    for mg in tr.build_mask_generators(cfg):
        e, p = mg(B)
        enc.append(e)
        pred.append(p)
    return enc, pred


def _jepa_step(models: dict, cfg: dict, drift: bool) -> tuple:
    """One forward + backward of the shared JEPA step (utils.training._train_step_grad_accum, every m09 trainer's
    call) on synthetic clips; returns (losses, names of student params with a nonzero grad, predictor grad sum)."""
    student, teacher, predictor = models["student"], models["teacher"], models["predictor"]
    m_enc, m_pred = _masks(cfg)
    init_params = {n: p.detach().clone() for n, p in student.named_parameters()} if drift else None
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    out = tr._train_step_grad_accum(student, teacher, predictor, _clips(1), m_enc, m_pred, cfg, DTYPE, MP_OFF,
                                    scaler, Sizer(B), cfg["optimization"]["loss_exp"], init_params,
                                    cfg["drift_control"] if drift else None, cfg["optimization"]["loss"], None)
    got = {n for n, p in student.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    pgrad = sum(float(p.grad.abs().sum()) for p in predictor.parameters() if p.grad is not None)
    return out, got, pgrad


def _diff_paths(a, b, prefix: str = "") -> set:
    """Dotted paths where two nested dicts differ (a key on one side only is reported at its own path)."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return set() if a == b else {prefix}
    out = set()
    for k in set(a) | set(b):
        p = f"{prefix}.{k}" if prefix else str(k)
        if k not in a or k not in b:
            out.add(p)
        else:
            out |= _diff_paths(a[k], b[k], p)
    return out


def _get(d: dict, dotted: str):
    for part in dotted.split("."):
        d = d[part]
    return d


# ── frozen copy of the release's math (OpenGVLab/VideoMAEv2-giant modeling_videomaev2.py, revision d27568eb) ─

def _release_sinusoid(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]
    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.tensor(sinusoid_table, dtype=torch.float, requires_grad=False).unsqueeze(0)


def _release_forward(sd: dict, x: torch.Tensor, heads: int, eps: float, mask=None) -> torch.Tensor:
    """Release forward on all tokens (pos added, then the visible ones kept, as its pretraining encoder does), then
    every block (Attention: F.linear with cat(q_bias, 0, v_bias), q * head_dim**-0.5, softmax) and the final norm."""
    w, b = sd["model.patch_embed.proj.weight"], sd["model.patch_embed.proj.bias"]
    h = F.conv3d(x, w, b, stride=tuple(w.shape[2:])).flatten(2).transpose(1, 2)
    h = h + _release_sinusoid(h.shape[1], h.shape[2])
    if mask is not None:
        h = torch.gather(h, 1, mask.unsqueeze(-1).expand(-1, -1, h.shape[2]))
    depth = len({k.split(".")[2] for k in sd if k.startswith("model.blocks.")})
    for i in range(depth):
        p = f"model.blocks.{i}."
        n, c = h.shape[1], h.shape[2]
        y = F.layer_norm(h, (c,), sd[p + "norm1.weight"], sd[p + "norm1.bias"], eps)
        bias = torch.cat((sd[p + "attn.q_bias"], torch.zeros_like(sd[p + "attn.v_bias"]), sd[p + "attn.v_bias"]))
        qkv = F.linear(y, sd[p + "attn.qkv.weight"], bias).reshape(h.shape[0], n, 3, heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * (c // heads) ** -0.5, qkv[1], qkv[2]
        a = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        y = (a @ v).transpose(1, 2).reshape(h.shape[0], n, c)
        h = h + F.linear(y, sd[p + "attn.proj.weight"], sd[p + "attn.proj.bias"])
        y = F.layer_norm(h, (c,), sd[p + "norm2.weight"], sd[p + "norm2.bias"], eps)
        y = F.linear(F.gelu(F.linear(y, sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc1.bias"])),
                     sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.bias"])
        h = h + y
    return F.layer_norm(h, (h.shape[2],), sd["model.norm.weight"], sd["model.norm.bias"], eps)


# ── encoder ───────────────────────────────────────────────────────────────

def test_position_table_equals_the_release_loop():
    """Vectorised table == the release's loop, at a tiny size and at the full 2,048 x 1,408; a shorter clip's table
    is a prefix (so 8 frames reuse the 16-frame table's first rows)."""
    for n, d in ((64, 32), (2048, 1408)):
        assert torch.equal(vm.sinusoid_table(n, d), _release_sinusoid(n, d)), (n, d)
    assert torch.equal(vm.sinusoid_table(1024, 1408), vm.sinusoid_table(2048, 1408)[:, :1024])


def test_encoder_reproduces_the_release_math():
    """Final-level output == the frozen copy of the release forward (fp32, 1e-5), unmasked and with a mask."""
    enc = _tiny_encoder(3).eval()
    sd = _release_sd(enc)
    x = _clips(2)
    with torch.no_grad():
        ours = enc(x)
        ref = _release_forward(sd, x, TINY["num_heads"], TINY["norm_eps"])
        assert ours.shape == (B, 64, TINY["embed_dim"]) and torch.allclose(ours, ref, atol=1e-5), \
            float((ours - ref).abs().max())
        keep = torch.stack([torch.randperm(64, generator=torch.Generator().manual_seed(i))[:20] for i in range(B)])
        ours_m = enc(x, masks=[keep])
        ref_m = _release_forward(sd, x, TINY["num_heads"], TINY["norm_eps"], mask=keep)
        assert torch.allclose(ours_m, ref_m, atol=1e-5), float((ours_m - ref_m).abs().max())


def test_hierarchical_layout_matches_vjepa_2_1():
    """return_hierarchical / training=True -> (B, N, 4D) with the final level last; levels at the V-JEPA 2.1 depth-40
    blocks; activation checkpointing gives the same output and gradients."""
    enc = _tiny_encoder(4)
    x = _clips(5)
    with torch.no_grad():
        flat = enc(x)
        hier = enc(x, training=True)
        enc.return_hierarchical = True
        hier2 = enc(x)
    assert hier.shape == (B, 64, 4 * TINY["embed_dim"]) and torch.equal(hier, hier2)
    assert torch.equal(hier[:, :, -TINY["embed_dim"]:], flat), "last level != the plain output"
    assert vm.hierarchical_layers(40, 4) == [9, 19, 29, 39]
    ref = get_vit_giant_xformers_2_1()(img_size=(32, 32), patch_size=16, num_frames=2, tubelet_size=2,
                                       use_rope=True, n_output_distillation=4)
    assert ref.hierarchical_layers == vm.hierarchical_layers(40, 4), ref.hierarchical_layers
    ck = _tiny_encoder(4, ckpt_act=True)
    ck.load_state_dict(enc.state_dict())
    for model in (enc, ck):
        model.zero_grad()
        model(x, training=True).square().mean().backward()
    for (n, p), (_, q) in zip(enc.named_parameters(), ck.named_parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6), n


def test_build_encoder_fails_loud():
    """Geometry other than the yaml's, more frames than the position table, V-JEPA-only switches, and an input of
    the wrong size all stop."""
    good = dict(img_size=(56, 56), patch_size=14, num_frames=8, tubelet_size=2, use_sdpa=True, use_silu=False,
                wide_silu=True, uniform_power=False, use_rope=True)
    with _tiny_arch():
        vm.build_encoder(TINY["arch"], **good)
        for bad in ({"patch_size": 16}, {"img_size": (64, 64)}, {"tubelet_size": 1}, {"num_frames": 16},
                    {"use_silu": True}, {"use_sdpa": False}, {"uniform_power": True}, {"img_size": (56, 42)}):
            assert _raises(SystemExit, vm.build_encoder, TINY["arch"], **{**good, **bad}), bad
    assert _raises(SystemExit, vm.arch_model_config, "vit_giant_xformers"), "a V-JEPA arch is not a repo arch"
    enc = _tiny_encoder()
    assert _raises(ValueError, enc, torch.zeros(1, 3, 8, 64, 64)), "wrong spatial size"
    assert _raises(ValueError, enc, torch.zeros(1, 3, 16, 56, 56)), "more frames than the table"
    assert _raises(ValueError, enc, torch.zeros(1, 8, 56, 56)), "not 5-D"


def test_full_size_yaml_model_matches_the_release_checkpoint():
    """The yaml's ViT-g (meta device, no allocation) has exactly the release's encoder tensors and shapes: 524 mapped,
    6 fresh intermediate-norm tensors, 58 MAE-decoder tensors dropped; dims equal the release config.json."""
    fx = json.loads(FIXTURE.read_text())
    mc = yaml.safe_load((REPO / VMAE_YAML).read_text())["model"]
    rc = fx["config_json_model_config"]
    assert (mc["crop_size"], mc["patch_size"], mc["tubelet_size"], mc["pos_frames"], mc["embed_dim"], mc["depth"],
            mc["num_heads"], mc["qkv_bias"], mc["norm_eps"]) == (
        rc["img_size"], rc["patch_size"], rc["tubelet_size"], rc["num_frames"], rc["embed_dim"], rc["depth"],
        rc["num_heads"], rc["qkv_bias"], rc["layer_norm_eps"])
    assert rc["init_values"] == 0.0 and not rc["use_learnable_pos_emb"] and not rc["use_mean_pooling"]
    assert not rc["cos_attn"] and rc["drop_path_rate"] == 0.0
    assert fx["revision"] == mc["source"]["revision"] and fx["repo"] == mc["source"]["repo"]
    assert fx["tensors"]["model.blocks.0.mlp.fc1.weight"] == [mc["mlp_hidden_dim"], mc["embed_dim"]]
    ctor = get_vit_by_arch(mc["arch"])
    with torch.device("meta"):
        enc = ctor(img_size=(mc["crop_size"],) * 2, patch_size=mc["patch_size"], num_frames=mc["pos_frames"],
                   tubelet_size=mc["tubelet_size"], use_sdpa=True, use_silu=False, wide_silu=True,
                   uniform_power=False, use_rope=mc["use_rope"], use_activation_checkpointing=True)
    assert enc.hierarchical_layers == [9, 19, 29, 39] and enc.pos_embed.shape == (1, 2048, 1408)
    fake = {k: torch.empty(s, device="meta") for k, s in fx["tensors"].items()}
    sd, fresh, dropped = vm.convert_state_dict(fake, enc, mc["source"]["key_prefix"],
                                               tuple(mc["source"]["decoder_prefixes"]))
    assert len(sd) == 530 and len(dropped) == 58, (len(sd), len(dropped))
    assert fresh == sorted(f"norms_block.{i}.{w}" for i in range(3) for w in ("bias", "weight")), fresh
    n_enc = sum(int(np.prod(s)) for k, s in fx["tensors"].items() if not k.startswith(
        tuple(mc["source"]["key_prefix"] + p for p in mc["source"]["decoder_prefixes"])))
    assert sum(v.numel() for v in enc.state_dict().values()) == n_enc + 6 * 1408, "params != release encoder + fresh"


# ── conversion ─────────────────────────────────────────────────────────────

def test_convert_writes_the_native_layout_and_the_gates_read_it():
    """convert: keys 'module.backbone.<name>', final norm at the last level, fresh norms at LayerNorm init, decoder
    gone; the encoder loads 100% after the loaders' prefix strip; the end-of-run divergence gate stops on unchanged
    weights and passes on trained ones (it keeps only 'module.backbone.' keys, so unprefixed keys would stop it)."""
    enc = _tiny_encoder(7)
    with tempfile.TemporaryDirectory() as tmp:
        out = _converted_ckpt(Path(tmp), enc)
        ck = torch.load(out, map_location="cpu", weights_only=False)
        sd = ck["encoder"]
        prefix = yaml.safe_load((REPO / VMAE_YAML).read_text())["model"]["source"]["native_key_prefix"]
        assert all(k.startswith(prefix) for k in sd)
        plain = {k[len(prefix):]: v for k, v in sd.items()}
        last = len(enc.norms_block) - 1
        assert torch.equal(plain[f"norms_block.{last}.weight"], enc.norms_block[last].weight.detach())
        for i in range(last):
            assert torch.equal(plain[f"norms_block.{i}.weight"], torch.ones(TINY["embed_dim"]))
            assert torch.equal(plain[f"norms_block.{i}.bias"], torch.zeros(TINY["embed_dim"]))
        assert not any("decoder" in k or "mask_token" in k for k in plain)
        assert ck["conversion"]["dropped_decoder_keys"] == 3 and len(ck["conversion"]["fresh_keys"]) == 6
        fresh = _tiny_encoder(8)
        msg = fresh.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()})
        assert not msg.missing_keys and not msg.unexpected_keys
        for (n, p), (_, q) in zip(fresh.named_parameters(), enc.named_parameters()):
            if not n.startswith(tuple(f"norms_block.{i}." for i in range(last))):
                assert torch.equal(p, q), n
        assert _raises(RuntimeError, tr.assert_encoder_diverged_from_init, fresh, out, label="t"), "identical"
        with torch.no_grad():
            for p in fresh.blocks.parameters():
                p.add_(0.01)
        assert tr.assert_encoder_diverged_from_init(fresh, out, label="t") > 0


# ── trainer paths ──────────────────────────────────────────────────────────

def _import(name: str):
    return importlib.import_module(name)


def test_m09a1_plain_builds_with_a_fresh_predictor_and_steps():
    """m09a1.build_model on the converted VideoMAE ckpt: encoder 100% loaded, predictor_init fresh (no 'predictor' key),
    layer_freeze applied, one JEPA step reaches the trainable blocks, the norms and the predictor; a ckpt WITH a
    predictor under predictor_init fresh, and a missing ckpt with checkpoint_url null, stop."""
    m09a1 = _import("m09a1_pretrain_encoder")
    with tempfile.TemporaryDirectory() as tmp, _tiny_arch():
        ckpt = _converted_ckpt(Path(tmp), _tiny_encoder(9))
        cfg = _tiny_cfg("pretrain_videomae_encoder", ckpt)
        assert cfg["model"]["predictor_init"] == "fresh" and cfg["layer_freeze"]["freeze_below"] == 20
        cfg["layer_freeze"]["freeze_below"] = 2               # tiny depth 4: train blocks 2-3 (real: 20 of 40)
        torch.manual_seed(cfg["data"]["seed"])
        models = m09a1.build_model(cfg, CPU)
        student = models["student"]
        assert type(student).__name__ == "VideoMAEv2Encoder" and student.return_hierarchical
        # layer_freeze: blocks below freeze_below and patch_embed frozen, norms always trainable (Meta convention)
        assert not any(p.requires_grad for n, p in student.blocks[0].named_parameters() if "norm" not in n)
        assert all(p.requires_grad for n, p in student.blocks[0].named_parameters() if "norm" in n)
        assert all(p.requires_grad for p in student.blocks[3].parameters())
        assert not any(p.requires_grad for p in student.patch_embed.parameters())
        _, got, pgrad = _jepa_step(models, cfg, drift=False)
        assert pgrad > 0, "predictor got no gradient"
        assert any(n.startswith("blocks.3.") for n in got) and any(n.startswith("norms_block.") for n in got)
        assert not any(n.startswith(("blocks.0.", "patch_embed.")) and "norm" not in n for n in got), \
            "frozen params moved"
        tr.update_teacher_ema(student, models["teacher"], cfg["optimization"]["ema_momentum"])
        # contradictions stop
        bad = torch.load(ckpt, map_location="cpu", weights_only=False)
        bad["predictor"] = models["predictor"].state_dict()
        torch.save(bad, Path(tmp) / "with_pred.pt")
        assert _raises(SystemExit, m09a1.build_model, _tiny_cfg("pretrain_videomae_encoder", Path(tmp) / "with_pred.pt"),
                       CPU), "fresh + predictor key"
        assert _raises(SystemExit, m09a1.build_model, _tiny_cfg("pretrain_videomae_encoder", Path(tmp) / "absent.pt"),
                       CPU), "missing ckpt, url null"
        cfg_bad = _tiny_cfg("pretrain_videomae_encoder", ckpt)
        cfg_bad["model"]["predictor_init"] = "random"
        assert _raises(SystemExit, m09a1.build_model, cfg_bad, CPU), "unknown predictor_init"


def _plain_init(tmp: Path) -> Path:
    """An m09a_ckpt_best.pt-schema init ({'student', 'predictor'}) from a plain-arm build, as m09c1/m09g/m09b read."""
    m09a1 = _import("m09a1_pretrain_encoder")
    ckpt = _converted_ckpt(tmp, _tiny_encoder(10))
    torch.manual_seed(42)
    models = m09a1.build_model(_tiny_cfg("pretrain_videomae_encoder", ckpt), CPU)
    path = tmp / "m09a_ckpt_best.pt"
    torch.save({"student": models["student"].state_dict(), "predictor": models["predictor"].state_dict()}, path)
    return path


def _stage_n_trainable(cfg: dict) -> int:
    return int(cfg["model"]["depth"] * cfg["surgery"]["stages"][0]["unfreeze_below"])


def test_m09c1_raw_builds_from_the_plain_ckpt_and_steps():
    """m09c1.build_model loads the plain arm's student + predictor (100%), the FROZEN teacher, then RAW's first stage
    (set_trainable_prefix) and one JEPA step with the drift anchor on; at depth 40 the stage unfreezes the same
    3 blocks as the 1B twin."""
    m09c1 = _import("m09c1_surgery_encoder")
    with tempfile.TemporaryDirectory() as tmp, _tiny_arch():
        init = _plain_init(Path(tmp))
        cfg = _tiny_cfg("surgery_raw_videomae_encoder")
        cfg["init_from_ckpt"] = str(init)
        assert cfg["surgery"]["teacher_mode"] == "FROZEN"
        models = m09c1.build_model(cfg, CPU)
        ref = torch.load(init, map_location="cpu", weights_only=False)
        assert all(torch.equal(v, ref["student"][k]) for k, v in models["student"].state_dict().items())
        assert all(torch.equal(v, ref["predictor"][k]) for k, v in models["predictor"].state_dict().items())
        real = load_merged_config(VMAE_YAML, _pipeline()["arm_train_configs"]["surgery_raw_videomae_encoder"])
        twin = load_merged_config(VJEPA_1B_YAML, _pipeline()["arm_train_configs"]["surgery_raw_encoder"])
        assert _stage_n_trainable(real) == _stage_n_trainable(twin) == 3
        tr.set_trainable_prefix(models["student"], 2)
        out, got, pgrad = _jepa_step(models, cfg, drift=True)
        assert pgrad > 0 and any(n.startswith("blocks.1.") for n in got)
        # past the prefix only the norms train (set_trainable_prefix keeps every norm trainable)
        assert not any(n.startswith(("blocks.2.", "blocks.3.")) and "norm" not in n for n in got), \
            "blocks past the prefix moved"


def test_m09g_dispersion_builds_and_the_penalty_reaches_the_encoder():
    """m09g.build_model as m09c1; D_start of the starting encoder (utils.dispersion_penalty.start_dispersion) and one
    motion_aux step with the penalty (m09g's per-step call) on the VideoMAE encoder: the penalty gradient reaches the
    trainable blocks; lambda is the 1B twin's (100.0)."""
    m09g = _import("m09g_dispersion_encoder")
    with tempfile.TemporaryDirectory() as tmp, _tiny_arch():
        init = _plain_init(Path(tmp))
        cfg = _tiny_cfg("surgery_raw_dispersion_videomae_encoder")
        cfg["init_from_ckpt"] = str(init)
        assert cfg["dispersion"]["lambda"] == 100.0
        models = m09g.build_model(cfg, CPU)
        student = models["student"]
        tr.set_trainable_prefix(student, 2)
        d0 = dp.start_dispersion(student, [_clips(20), _clips(21)], MP_OFF, DTYPE, Sizer(B))
        assert 0.0 <= d0["d_start"] <= 1.0 and d0["n_batches"] == 2 and student.return_hierarchical
        head = ma.MotionAuxHead(TINY["embed_dim"], 3, 4, hidden_dim=6, dropout=0.0, vec_mean=torch.zeros(4),
                                vec_std=torch.ones(4))
        keys = [f"c{i}" for i in range(B)]
        rng = np.random.default_rng(3)
        lookup = {k: {"class_id": i % 3, "vec_motion": rng.standard_normal(4).astype(np.float32)}
                  for i, k in enumerate(keys)}
        term = dp.DispersionPenaltyTerm(d0["d_start"] + 0.05, cfg["dispersion"]["lambda"])
        ma.run_motion_aux_step(student, head, cfg["motion_aux"], lookup, _clips(22), keys,
                               torch.amp.GradScaler("cuda", enabled=False), MP_OFF, DTYPE, CPU, pooled_loss_fn=term)
        assert term.values()["loss_dispersion"] > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.blocks[1].parameters())
        _, got, pgrad = _jepa_step(models, cfg, drift=True)
        assert pgrad > 0 and got


def test_m09b_lora_wraps_the_videomae_blocks_and_merges_back():
    """m09b's wrap (get_peft_model with the merged peft block) puts adapters on attn.qkv / attn.proj / mlp.fc1 /
    mlp.fc2 of every block and on patch_embed.proj, as on the V-JEPA ViT; a qkv-only adapter changes the output (the
    encoder calls qkv as a module); one JEPA step trains adapters only; merge_and_unload gives back the plain keys and
    the adapted output."""
    from peft import LoraConfig, get_peft_model
    m09b = _import("m09b_peft_encoder")
    with tempfile.TemporaryDirectory() as tmp, _tiny_arch():
        init = _plain_init(Path(tmp))
        cfg = _tiny_cfg("peft_lora_videomae_encoder")
        cfg["init_from_ckpt"] = str(init)
        models = m09b.build_model(cfg, CPU)
        plain_keys = set(models["student"].state_dict())
        pc = cfg["peft"]
        assert pc["target_modules"] == ["qkv", "proj", "fc1", "fc2"] and pc["r"] == 16
        student = get_peft_model(models["student"], LoraConfig(
            r=pc["r"], lora_alpha=pc["alpha"], target_modules=pc["target_modules"], lora_dropout=pc["dropout"],
            bias="none", use_dora=pc["use_dora"]))
        wrapped = {n.rsplit(".lora_A", 1)[0] for n, _ in student.named_parameters() if ".lora_A" in n}
        want = {f"base_model.model.blocks.{i}.{m}" for i in range(TINY["depth"])
                for m in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")} | {"base_model.model.patch_embed.proj"}
        assert wrapped == want, sorted(wrapped ^ want)
        assert all(not p.requires_grad for n, p in student.named_parameters() if "lora_" not in n)
        x = _clips(30)
        with torch.no_grad():
            base_out = student(x)
            for n, p in student.named_parameters():
                if "lora_B" in n and ".attn.qkv." in n:
                    p.add_(0.1)
            qkv_out = student(x)
        assert not torch.allclose(base_out, qkv_out), "a qkv adapter had no effect (qkv bypassed as a module)"
        models["student"] = student
        _, got, pgrad = _jepa_step(models, cfg, drift=False)
        assert got and all("lora_" in n for n in got) and pgrad > 0
        with torch.no_grad():
            adapted = student(x)
        merged = student.merge_and_unload()
        assert set(merged.state_dict()) == plain_keys
        with torch.no_grad():
            assert torch.allclose(merged(x), adapted, atol=1e-5)


# ── eval paths ─────────────────────────────────────────────────────────────

def test_predictor_eval_geometry_follows_the_model_yaml():
    """set_geometry: VideoMAE 224 / 14 / 2 (8 x 16 x 16 tokens at 16 frames), the 1B V-JEPA yaml and the default
    unchanged (384 / 16 / 2); the mask generator and token grid follow; masked_predict_l1 runs on the VideoMAE
    encoder + 2.1 predictor at the tiny geometry."""
    try:
        assert pe.set_geometry(VMAE_YAML) == {"crop": 224, "patch": 14, "tubelet": 2}
        assert pe.token_grid(16) == (8, 16, 16, 256)
        assert int(pe.temporal_token_idx(16, [7]).max()) == 2047
        e, p = pe.build_mask_gen(16)(2)
        assert max(int(e.max()), int(p.max())) < 2048
        assert pe.set_geometry(VJEPA_1B_YAML) == {"crop": 384, "patch": 16, "tubelet": 2}
        assert pe.token_grid(16) == (8, 24, 24, 576)
        # the in-training validation trio (pt_causal / pt_maskratio every val cycle) sets it from the trainer's cfg
        merged = load_merged_config(VMAE_YAML, _pipeline()["arm_train_configs"]["surgery_raw_videomae_encoder"])
        assert pe.set_geometry_from_model(merged["model"]) == {"crop": 224, "patch": 14, "tubelet": 2}
        assert pe.token_grid(16) == (8, 16, 16, 256)
        trio = (REPO / "src" / "utils" / "probe_trio.py").read_text()
        assert 'set_geometry_from_model(cfg["model"])' in trio
        assert trio.index('set_geometry_from_model(cfg["model"])') < trio.index("safe_metric(pt_causal.compute")
        with tempfile.TemporaryDirectory() as tmp, _tiny_arch():
            pe.set_geometry(str(_tiny_model_yaml(Path(tmp))))
            assert pe.token_grid(T_TINY) == (4, 4, 4, 16)
            cfg = _tiny_cfg("pretrain_videomae_encoder")
            enc, pred = tr.build_student_predictor(cfg["model"], cfg["data"])
            enc.return_hierarchical = True
            m_enc, m_pred = pe.build_mask_gen(T_TINY)(B)
            with torch.no_grad():
                l1, out, tgt = pe.masked_predict_l1(enc.eval(), pred.eval(), _clips(40), m_enc, m_pred)
            assert l1.shape == (B,) and out.shape == tgt.shape and out.shape[-1] == 4 * TINY["embed_dim"]
    finally:
        assert pe.set_geometry(None) == {"crop": 384, "patch": 16, "tubelet": 2}


def test_frozen_loader_and_variant_lists_take_the_videomae_rows():
    """Registry rows: frozen + 12 arms, kind videomae_v2, 224 / 14 / 2, width 1408; m12d and m12e accept them as
    variants (JEPA_TRAINABLE_KINDS); load_vjepa_frozen builds a videomae_v2 row with the row's patch and loads every
    weight, and stops on a missing weight."""
    m12d = _import("m12d_future_mse")
    m12e = _import("m12e_predictor_temporal")
    rows = {n: s for n, s in ff.ENCODERS.items() if s["kind"] == "videomae_v2"}
    want = {"videomae_2_vitg_frozen"} | {f"videomae_2_vitg_{a}" for a in TWINS}
    assert set(rows) == want, sorted(set(rows) ^ want)
    assert all((s["arch"], s["crop"], s["patch"], s["tubelet"], s["embed_dim"]) == ("videomae_v2_vitg", 224, 14, 2, 1408)
               for s in rows.values())
    assert want <= set(m12d.KNOWN_VARIANTS) and want <= set(m12e.KNOWN_VARIANTS)
    assert set(ff.JEPA_TRAINABLE_KINDS) == {"vjepa", "videomae_v2"}
    name = "test_tiny_videomae_row"
    ff.ENCODERS[name] = {"kind": "videomae_v2", "arch": TINY["arch"], "crop": TINY["crop_size"],
                         "patch": TINY["patch_size"], "tubelet": TINY["tubelet_size"], "embed_dim": TINY["embed_dim"]}
    try:
        with tempfile.TemporaryDirectory() as tmp, _tiny_arch(), _cuda_to_is_cpu():
            enc = _tiny_encoder(11)
            ckpt = _converted_ckpt(Path(tmp), enc)
            model, crop, dim = ff.load_encoder_by_kind(name, ckpt, T_TINY)
            assert (crop, dim, model.patch_size) == (TINY["crop_size"], TINY["embed_dim"], TINY["patch_size"])
            with torch.no_grad():
                assert torch.allclose(model(_clips(41)), enc.eval()(_clips(41)), atol=1e-6)
            assert _raises(SystemExit, ff.load_encoder_by_kind, name, None, T_TINY), "no --encoder-ckpt"
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            ck["encoder"] = {k: v for k, v in ck["encoder"].items() if "blocks.0.mlp.fc1" not in k}
            torch.save(ck, Path(tmp) / "partial.pt")
            assert _raises(SystemExit, ff.load_encoder_by_kind, name, Path(tmp) / "partial.pt", T_TINY)
    finally:
        del ff.ENCODERS[name]


# ── configs and registry ───────────────────────────────────────────────────

def test_merged_configs_differ_from_their_1b_twins_only_in_family_and_names():
    """Every new arm's resolved train config equals its 1B V-JEPA 2.1 twin's except backbone_family (videomae_v2 vs
    vjepa), data.output_dir, data.adapted_encoder (and data.seed for the plain seeds 2 and 3, the twin being plain
    seed 1); merged with the model yamls, only the backbone-forced model keys differ."""
    pl = _pipeline()
    for arm, (twin, extra) in TWINS.items():
        a = load_train_config_with_extends(pl["arm_train_configs"][arm])
        b = load_train_config_with_extends(pl["arm_train_configs"][twin])
        diff = _diff_paths(a, b)
        assert diff <= NAME_KEYS | set(extra), (arm, sorted(diff - NAME_KEYS - set(extra)))
        assert a["backbone_family"] == "videomae_v2" and b["backbone_family"] == "vjepa", arm
        for k, v in extra.items():
            assert _get(a, k) == v, (arm, k)
        assert a["data"]["output_dir"].rsplit("/", 1)[-1] == ar.dir_for(arm), arm
        ma_ = load_merged_config(VMAE_YAML, pl["arm_train_configs"][arm])
        mb = load_merged_config(VJEPA_1B_YAML, pl["arm_train_configs"][twin])
        mdiff = {p for p in _diff_paths(ma_, mb) if p.split(".")[0] in ("model", "data") and p not in NAME_KEYS
                 and p not in extra}
        assert mdiff <= FORCED_MODEL_KEYS, (arm, sorted(mdiff - FORCED_MODEL_KEYS))
    m = yaml.safe_load((REPO / VMAE_YAML).read_text())["model"]
    t = yaml.safe_load((REPO / VJEPA_1B_YAML).read_text())["model"]
    same = ("embed_dim", "depth", "mlp_ratio", "pred_depth", "pred_embed_dim", "pred_num_heads", "num_mask_tokens",
            "zero_init_mask_tokens", "n_output_distillation", "use_rope", "use_activation_checkpointing", "loss_exp",
            "predict_all", "weight_distance_loss", "min_student_load_pct", "min_predictor_load_pct", "hf_model_id")
    assert all(m[k] == t[k] for k in same), [k for k in same if m[k] != t[k]]


def test_registry_pipeline_and_run_train_list_every_new_arm():
    """Arm registry (kind, dir, init_arm), pipeline maps (arm yamls, backbone yaml, checkpoint, size label, repo arch),
    the run_train.sh dispatch (LoRA and dispersion case lists, the surgery dir rule, the family check), and the
    family lock across every existing arm and backbone."""
    pl = _pipeline()
    kinds = {"pretrain": "pretrain", "surgery_raw_videomae": "surgery", "surgery_raw_dispersion": "baseline",
             "peft_lora": "baseline"}
    prefix = {"pretrain": "m09a_", "surgery_raw_videomae": "m09c_", "surgery_raw_dispersion": "m09g_",
              "peft_lora": "m09b_"}
    names = set(ar.train_names())
    run_train = (REPO / "scripts" / "run_train.sh").read_text()
    for arm in TWINS:
        fam = next(k for k in kinds if arm.startswith(k))
        rec = yaml.safe_load((REPO / "configs" / "arm_registry.yaml").read_text())["arms"][arm]
        assert arm in names and rec["encoder"] == arm and not rec["scheduler"], arm
        assert ar.kind_for(arm) == kinds[fam] and ar.dir_for(arm) == prefix[fam] + arm, arm
        assert ar.init_arm_for(arm) == ("" if fam == "pretrain" else "pretrain_videomae_encoder"), arm
        assert (REPO / pl["arm_train_configs"][arm]).is_file(), arm
        if kinds[fam] == "baseline":                       # bespoke runner: named in a run_train.sh case list
            assert re.search(rf"[|\s]{arm}[|)]", run_train), f"{arm} missing from run_train.sh case lists"
        if kinds[fam] == "surgery":                        # default m09c1 dispatch: m09c_surgery_<name minus surgery_>
            assert "m09c_surgery_" + arm[len("surgery_"):] == ar.dir_for(arm)
    def case_body(first: str) -> list:                    # code lines of the run_train.sh case arm starting `first|`
        m = re.search(rf"^\s*{first}\|[^)]*\)\s*\n(.*?)^\s*;;", run_train, re.S | re.M)
        assert m, f"no run_train.sh case arm starting {first}"
        return [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert case_body("peft_lora_videomae_encoder") == case_body("peft_lora_seed2_encoder")
    assert case_body("surgery_raw_dispersion_videomae_encoder") == case_body("surgery_raw_dispersion_encoder")
    assert ar.label_for("pretrain_videomae_encoder") == "vanilla_continual_SSL_videomae"
    assert pl["backbone_model_configs"]["videomae_2_vitg"] == VMAE_YAML
    assert pl["repo_archs"] == {"videomae_v2_vitg": VMAE_YAML}
    assert pl["backbone_size_labels"]["videomae_2_vitg"] == "1B"
    vm_cfg = yaml.safe_load((REPO / VMAE_YAML).read_text())["model"]
    assert pl["backbone_checkpoints"]["videomae_2_vitg"] == vm_cfg["checkpoint_path"]
    assert 'ARM_FAMILY=$(scripts/lib/yaml_extract.py "$ARM_TRAIN_CFG" backbone_family)' in run_train
    assert 'MODEL_FAMILY=$(scripts/lib/yaml_extract.py "$MODEL_CFG" model.family)' in run_train
    assert run_train.index("ARM_FAMILY=") > run_train.index('MODEL_CFG="${MODEL_CFG:-$_MCFG}"') \
        > run_train.index("ARM_TRAIN_CFG=$(")
    for bb, path in pl["backbone_model_configs"].items():
        mc = yaml.safe_load((REPO / path).read_text())["model"]
        assert mc["family"] == ("videomae_v2" if bb == "videomae_2_vitg" else "vjepa"), bb
        assert mc["predictor_init"] == ("fresh" if bb == "videomae_2_vitg" else "checkpoint"), bb
    for arm, path in pl["arm_train_configs"].items():
        fam = load_train_config_with_extends(path)["backbone_family"]
        assert fam == ("videomae_v2" if "_videomae" in arm else "vjepa"), (arm, fam)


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
        except BaseException:                       # SystemExit from a FATAL counts as an error, not an abort
            results["ERROR"] += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    total = sum(results.values())
    print(f"\n{results['PASS']}/{total} passed · {results['FAIL']} failed · {results['ERROR']} errors")
    sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)
