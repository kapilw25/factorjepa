"""VideoMAE v2 ViT encoder behind the V-JEPA 2.1 encoder interface: the second model family of plan row L6b
(living plan row G13 in overleaf/TODOs.md; owner approval Sun Dec 27 2026; built the same day).

Gold standard (architecture and weights, loaded 1:1):
  https://github.com/OpenGVLab/VideoMAEv2  (models/modeling_pretrain.py, models/modeling_finetune.py)
  https://huggingface.co/OpenGVLab/VideoMAEv2-giant  (modeling_videomaev2.py; model.safetensors = the 1200-epoch
  UnlabeledHybrid-1M pretrain: encoder AND the 4-block MAE decoder; CC-BY-NC-4.0)
  Wang et al., "VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking", CVPR 2023.

WHY THIS FILE
  Every m09 trainer (m09a1 plain, m09c1 RAW, m09g RAW plus the dispersion fix, m09b LoRA) and the held-out eval
  (utils.predictor_eval -> m12d / m12e, utils.frozen_features -> m12b) talk to one encoder interface, the V-JEPA 2.1
  ViT of deps/vjepa2:
      model(x (B, C, T, H, W), masks=[idx (B, K)], training=bool) -> tokens (B, N_kept, D or n_levels * D)
      .return_hierarchical  .blocks  .norms_block  .hierarchical_layers  .embed_dim
  This module rebuilds the VideoMAE v2 encoder behind that interface, so the same trainers, the same V-JEPA 2.1
  predictor (fresh, since VideoMAE v2 ships none: model.predictor_init=fresh) and the same eval code run on it.

ARCHITECTURE (the release's math; key names match its checkpoint after dropping the 'model.' prefix)
  patch_embed.proj   Conv3d, kernel = stride = (tubelet, patch, patch); tokens in (t, h, w) order (as V-JEPA)
  pos table          fixed 1-D sin-cos over the flattened token index (get_sinusoid_encoding_table of the release),
                     a non-persistent buffer; added to every token BEFORE masking (the release adds it to all tokens,
                     then keeps the visible ones), so a kept token carries its true position
  blocks[i]          pre-norm block: norm1, attn (qkv without bias plus q_bias and v_bias, k bias zero, proj),
                     norm2, mlp fc1 / exact GELU / fc2; no layer scale (init_values 0), no drop path, no dropout.
                     Attention calls self.qkv(x) (the module), so m09b's LoRA wrap of qkv takes effect; the release's
                     F.linear(x, qkv.weight, bias) would bypass the adapter.
  norms_block        one LayerNorm per deep-supervision level (model.n_output_distillation). The LAST one is the
                     release's final `norm` (pretrained). The others are new LayerNorms at their default init
                     (weight 1, bias 0): VideoMAE v2 has no intermediate norms, and the V-JEPA 2.1 dense loss the
                     ladder uses reads 4 levels. Levels sit at the depth/n-spaced blocks (depth 40, n 4: 9, 19, 29, 39,
                     the V-JEPA 2.1 depth-40 table).
  Dims come from the model yaml (configs/model/videomae2_vitg.yaml), reached through configs/pipeline.yaml
  repo_archs.<arch>; nothing architectural is a literal here.

CHECKPOINT
  The trainers and eval loaders read a native .pt ({"encoder": state_dict, ...}) in Meta's V-JEPA layout (keys
  'module.backbone.<name>', model yaml source.native_key_prefix: every loader strips it, and the end-of-run
  divergence gate utils.training.assert_encoder_diverged_from_init reads only prefixed keys).
  `convert` builds it from the release's model.safetensors: 'model.' prefix dropped, 'model.norm.*' ->
  'norms_block.<last>.*', the new intermediate norms written at their default init and listed in "fresh_keys",
  the MAE decoder (model.decoder.*, encoder_to_decoder, mask_token) dropped and counted. Every encoder key and
  shape is checked against the model the yaml builds (on the meta device, no allocation).

CLI (repo, pinned revision and file come from the model yaml's `source` block)
  python -u src/utils/videomae_v2.py download --model-config configs/model/videomae2_vitg.yaml \
      --dest checkpoints/videomae2_vitg_release
  python -u src/utils/videomae_v2.py convert --model-config configs/model/videomae2_vitg.yaml \
      --safetensors checkpoints/videomae2_vitg_release/model.safetensors --out checkpoints/videomae2_vitg_224.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import get_model_config, get_pipeline_config  # noqa: E402


# ── config ────────────────────────────────────────────────────────────

def repo_arch_names() -> tuple:
    """Arch names built by this module (configs/pipeline.yaml repo_archs), for utils.vjepa2_imports dispatch."""
    return tuple(get_pipeline_config()["repo_archs"])


def arch_model_config(arch: str) -> dict:
    """The `model:` block of the yaml configs/pipeline.yaml repo_archs.<arch> points at (FAIL LOUD on an unknown
    arch, a yaml whose own `arch` differs, or a yaml of another family)."""
    archs = get_pipeline_config()["repo_archs"]
    if arch not in archs:
        sys.exit(f"FATAL: arch {arch!r} is not in configs/pipeline.yaml repo_archs {sorted(archs)}")
    mc = get_model_config(archs[arch])["model"]
    if mc["arch"] != arch:
        sys.exit(f"FATAL: {archs[arch]} declares arch {mc['arch']!r}, but repo_archs maps {arch!r} to it")
    if mc["family"] != "videomae_v2":
        sys.exit(f"FATAL: {archs[arch]} is model.family {mc['family']!r}; utils.videomae_v2 builds videomae_v2 only")
    return mc


def hierarchical_layers(depth: int, n_levels: int) -> list:
    """Deep-supervision block indices, depth/n-spaced: depth 40 and 4 levels -> [9, 19, 29, 39] (the V-JEPA 2.1
    table at depth 40); 1 level -> [depth - 1]."""
    if n_levels < 1 or depth % n_levels:
        raise ValueError(f"{n_levels} deep-supervision levels do not split depth {depth} evenly")
    return [(k + 1) * depth // n_levels - 1 for k in range(n_levels)]


def sinusoid_table(n_position: int, d_hid: int) -> torch.Tensor:
    """(1, n_position, d_hid) float32: the release's get_sinusoid_encoding_table (numpy float64, sin on even
    channels, cos on odd ones), vectorised. Row i depends on i only, so a shorter clip's table is a prefix."""
    pos = np.arange(n_position, dtype=np.float64)[:, None]
    expo = 2 * (np.arange(d_hid) // 2) / d_hid
    table = pos / np.power(10000, expo)[None, :]
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.tensor(table, dtype=torch.float32).unsqueeze(0)


# ── modules ───────────────────────────────────────────────────────────

class PatchEmbed3D(nn.Module):
    def __init__(self, *, patch_size: int, tubelet_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(tubelet_size, patch_size, patch_size),
                              stride=(tubelet_size, patch_size, patch_size))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)            # (B, T'*H'*W', D), (t, h, w) order


class Attention(nn.Module):
    def __init__(self, *, dim: int, num_heads: int, qkv_bias: bool):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"embed_dim {dim} does not split into {num_heads} heads")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = self.v_bias = None
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x)                                          # module call: a LoRA wrap of qkv takes effect
        if self.q_bias is not None:
            qkv = qkv + torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias)).to(qkv.dtype)
        q, k, v = qkv.reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)                # scale head_dim ** -0.5 (the release's qk_scale None)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, *, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, *, dim: int, num_heads: int, mlp_hidden_dim: int, qkv_bias: bool, norm_eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = Mlp(dim=dim, hidden_dim=mlp_hidden_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def _gather(x: torch.Tensor, masks: list) -> torch.Tensor:
    """deps/vjepa2 src/masks/utils.apply_masks: keep the indexed tokens of each mask, masks stacked on the batch axis."""
    return torch.cat([torch.gather(x, 1, m.unsqueeze(-1).expand(-1, -1, x.size(-1))) for m in masks], dim=0)


class VideoMAEv2Encoder(nn.Module):
    """VideoMAE v2 ViT with the V-JEPA 2.1 encoder interface (module docstring). Every size is a required argument;
    build_encoder() fills them from the model yaml."""

    def __init__(self, *, img_size: int, patch_size: int, tubelet_size: int, num_frames: int, in_chans: int,
                 embed_dim: int, depth: int, num_heads: int, mlp_hidden_dim: int, qkv_bias: bool, norm_eps: float,
                 n_levels: int, use_activation_checkpointing: bool):
        super().__init__()
        if img_size % patch_size or num_frames % tubelet_size:
            raise ValueError(f"crop {img_size} / patch {patch_size} or frames {num_frames} / tubelet {tubelet_size} "
                             f"do not divide")
        self.embed_dim = self.num_features = embed_dim
        self.num_heads = num_heads
        self.img_size, self.patch_size, self.tubelet_size, self.num_frames = img_size, patch_size, tubelet_size, num_frames
        self.use_activation_checkpointing = use_activation_checkpointing
        self.patch_embed = PatchEmbed3D(patch_size=patch_size, tubelet_size=tubelet_size, in_chans=in_chans,
                                        embed_dim=embed_dim)
        n_tokens = (num_frames // tubelet_size) * (img_size // patch_size) ** 2
        self.register_buffer("pos_embed", sinusoid_table(n_tokens, embed_dim), persistent=False)
        self.blocks = nn.ModuleList([Block(dim=embed_dim, num_heads=num_heads, mlp_hidden_dim=mlp_hidden_dim,
                                           qkv_bias=qkv_bias, norm_eps=norm_eps) for _ in range(depth)])
        self.hierarchical_layers = hierarchical_layers(depth, n_levels)
        self.out_layers_distillation = list(self.hierarchical_layers)
        self.norms_block = nn.ModuleList([nn.LayerNorm(embed_dim, eps=norm_eps) for _ in range(n_levels)])
        self.return_hierarchical = False

    def forward(self, x, masks=None, training=False):
        if x.dim() != 5:
            raise ValueError(f"VideoMAEv2Encoder takes (B, C, T, H, W), got {tuple(x.shape)}")
        _, _, t, h, w = x.shape
        if h != self.img_size or w != self.img_size:
            raise ValueError(f"input {h}x{w}: this encoder's fixed position table is for {self.img_size}x{self.img_size}")
        x = self.patch_embed(x)
        if x.shape[1] > self.pos_embed.shape[1]:
            raise ValueError(f"{t} frames give {x.shape[1]} tokens; the position table was built for "
                             f"{self.num_frames} frames ({self.pos_embed.shape[1]} tokens)")
        x = x + self.pos_embed[:, :x.shape[1]].to(dtype=x.dtype)  # 1-D table: fewer frames = a prefix
        if masks is not None:
            x = _gather(x, masks if isinstance(masks, list) else [masks])
        hier = []
        for i, blk in enumerate(self.blocks):
            if self.use_activation_checkpointing:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if i in self.hierarchical_layers:
                hier.append(self.norms_block[self.hierarchical_layers.index(i)](x))
        if training or self.return_hierarchical:
            return torch.cat(hier, dim=2)
        return hier[-1]


def build_encoder(arch: str, *, img_size, patch_size: int, num_frames: int, tubelet_size: int, use_sdpa: bool,
                  use_silu: bool, wide_silu: bool, uniform_power: bool, use_rope: bool,
                  use_activation_checkpointing: bool = False) -> VideoMAEv2Encoder:
    """The constructor utils.vjepa2_imports.get_vit_by_arch returns for a repo arch: takes the keyword set every
    V-JEPA ViT constructor call in this repo passes (training.build_student_predictor, predictor_eval.load_encoder_only,
    frozen_features.load_vjepa_frozen) and builds the yaml's encoder. The caller's geometry must equal the yaml's
    (the fixed 1-D position table cannot be resized); the V-JEPA variant switches must name the path this encoder
    has (SDPA, GELU, no uniform power). use_rope is the shared V-JEPA predictor's flag (model.use_rope); the
    encoder's own position code is the pretrained sin-cos table, so it does not read it."""
    mc = arch_model_config(arch)
    crop = img_size if isinstance(img_size, int) else img_size[0]
    if isinstance(img_size, (tuple, list)) and img_size[0] != img_size[1]:
        sys.exit(f"FATAL: {arch}: non-square img_size {img_size}")
    asked = {"crop_size": crop, "patch_size": patch_size, "tubelet_size": tubelet_size}
    bad = {k: (v, mc[k]) for k, v in asked.items() if v != mc[k]}
    if bad:
        sys.exit(f"FATAL: {arch}: caller geometry differs from the model yaml (asked, yaml): {bad}")
    if num_frames > mc["pos_frames"]:
        sys.exit(f"FATAL: {arch}: {num_frames} frames exceed the pretrained position table ({mc['pos_frames']})")
    if not use_sdpa or use_silu or uniform_power:
        sys.exit(f"FATAL: {arch}: only the SDPA / GELU / no-uniform-power path exists (use_sdpa={use_sdpa}, "
                 f"use_silu={use_silu}, uniform_power={uniform_power})")
    del wide_silu, use_rope                                        # V-JEPA-only switches (docstring)
    return VideoMAEv2Encoder(img_size=crop, patch_size=patch_size, tubelet_size=tubelet_size, num_frames=num_frames,
                             in_chans=mc["in_chans"], embed_dim=mc["embed_dim"], depth=mc["depth"],
                             num_heads=mc["num_heads"], mlp_hidden_dim=mc["mlp_hidden_dim"], qkv_bias=mc["qkv_bias"],
                             norm_eps=mc["norm_eps"], n_levels=mc["n_output_distillation"],
                             use_activation_checkpointing=use_activation_checkpointing)


# ── checkpoint conversion ─────────────────────────────────────────────

def convert_state_dict(release_sd: dict, model: VideoMAEv2Encoder, prefix: str, decoder_prefixes: tuple) -> tuple:
    """release state dict -> (encoder state dict for `model` with plain names, fresh_keys, dropped_keys). FAIL LOUD
    on any release key that is neither an encoder nor a declared decoder key, and on any key or shape that does not
    match `model`. convert() adds the native key prefix when it saves."""
    last = len(model.norms_block) - 1
    out, dropped = {}, []
    for k, v in release_sd.items():
        if not k.startswith(prefix):
            sys.exit(f"FATAL: release key {k!r} lacks the {prefix!r} prefix")
        name = k[len(prefix):]
        if name.startswith(decoder_prefixes):
            dropped.append(k)
            continue
        if name.startswith("norm."):
            name = f"norms_block.{last}." + name[len("norm."):]
        out[name] = v
    want = model.state_dict()
    fresh = sorted(k for k in want if k not in out)
    if any(not k.startswith("norms_block.") or k.startswith(f"norms_block.{last}.") for k in fresh):
        sys.exit(f"FATAL: the release lacks encoder weights {fresh[:5]} (only the new intermediate norms may be fresh)")
    extra = sorted(k for k in out if k not in want)
    if extra:
        sys.exit(f"FATAL: release keys with no place in the encoder: {extra[:5]}")
    wrong = [(k, tuple(out[k].shape), tuple(want[k].shape)) for k in out if tuple(out[k].shape) != tuple(want[k].shape)]
    if wrong:
        sys.exit(f"FATAL: shape mismatches (key, release, model): {wrong[:5]}")
    for k in fresh:                                                # LayerNorm default init: weight 1, bias 0
        out[k] = torch.ones(want[k].shape) if k.endswith(".weight") else torch.zeros(want[k].shape)
    return out, fresh, sorted(dropped)


def convert(model_config: Path, safetensors_path: Path, out_path: Path) -> dict:
    from safetensors.torch import load_file      # in transformers' dependency set (requirements_gpu.txt)
    mc = get_model_config(str(model_config))["model"]
    src = mc["source"]
    with torch.device("meta"):
        model = build_encoder(mc["arch"], img_size=(mc["crop_size"], mc["crop_size"]), patch_size=mc["patch_size"],
                              num_frames=mc["pos_frames"], tubelet_size=mc["tubelet_size"], use_sdpa=True,
                              use_silu=False, wide_silu=True, uniform_power=False, use_rope=mc["use_rope"])
    release = load_file(str(safetensors_path))
    sd, fresh, dropped = convert_state_dict(release, model, src["key_prefix"], tuple(src["decoder_prefixes"]))
    n_params = sum(v.numel() for v in sd.values())
    meta = {"source_repo": src["repo"], "source_revision": src["revision"], "source_file": src["file"],
            "licence": src["licence"], "arch": mc["arch"], "encoder_params": int(n_params),
            "native_key_prefix": src["native_key_prefix"], "fresh_keys": fresh, "dropped_decoder_keys": len(dropped)}
    native = {src["native_key_prefix"] + k: v for k, v in sd.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save({"encoder": native, "conversion": meta}, tmp)
    tmp.replace(out_path)
    print(f"Saved {out_path}: {len(sd)} encoder tensors ({n_params / 1e9:.3f}B params), "
          f"{len(fresh)} fresh (new intermediate norms, default init), {len(dropped)} MAE-decoder tensors dropped")
    print(json.dumps({k: v for k, v in meta.items() if k != "fresh_keys"}, indent=1))
    return meta


def download(model_config: Path, dest: Path) -> Path:
    """Fetch the release file the model yaml's `source` block names (repo, pinned revision, file) into dest/
    (huggingface_hub, resumable; public repo, no token). Returns its path."""
    from huggingface_hub import hf_hub_download
    src = get_model_config(str(model_config))["model"]["source"]
    dest.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo_id=src["repo"], filename=src["file"], revision=src["revision"],
                                local_dir=str(dest)))
    print(f"Downloaded {src['repo']}@{src['revision'][:8]}/{src['file']} -> {path} "
          f"({path.stat().st_size / 1e9:.2f} GB, licence {src['licence']})")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="VideoMAE v2 release checkpoint -> native encoder .pt (L6b)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--model-config", type=Path, required=True)
    d.add_argument("--dest", type=Path, required=True)
    c = sub.add_parser("convert")
    c.add_argument("--model-config", type=Path, required=True)
    c.add_argument("--safetensors", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.model_config, a.dest)
        return
    if not a.safetensors.is_file():
        sys.exit(f"FATAL: {a.safetensors} not found (download step of overleaf/runbook_gpu.md L6b)")
    convert(a.model_config, a.safetensors, a.out)


if __name__ == "__main__":
    main()
