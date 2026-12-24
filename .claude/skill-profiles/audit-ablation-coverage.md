# FactorJEPA profile for /audit-ablation-coverage

Copy to `factorjepa/.claude/skill-profiles/audit-ablation-coverage.md`. Read by `check_coverage.py` (the ```json block); all
paths are relative to the repo root (the folder that holds `.claude/`). Every FactorJEPA fact lives here, none in the skill.

| Key | FactorJEPA value |
|---|---|
| Inventory: status | `overleaf/TODOs.md` table "GPU (run in this order" (G rows, status column) and `overleaf/v4_AAAI_workshop/TODOs.md` table "Done and closed" (done and result columns) |
| Inventory: per-draft plan | `overleaf/v4_AAAI_workshop/TODOs.md`, table "GPU results per submission" (✅ in the draft, ❌ left out; the Note column is the reason) |
| Inventory: results | `overleaf/v4_AAAI_workshop/common/results/*.json` (a file present = finished) |
| Inventory: registry | `configs/arm_registry.yaml`, block `arms:` (every trained or merged arm) |
| Drafts | v1_Human_Centric, v3_Cog2Soc_fixes, v4_Data2AgentEx, v5_Continual_Causality (`0_main.pdf` each) |
| Keywords | read from the built PDFs (pdftotext): `1B∗` marks the video held-out rows, `1B†` the Western rows, `·` joins scale and data (`2B·10k`) |
| Not decided here | the CaSSLe/EWC arms and the iter18 development arms carry no status in the TODOs: they print as UNVERIFIED until the owner says |

```json
{
  "drafts": [
    {"name": "v1_Human_Centric",       "pdf": "overleaf/v4_AAAI_workshop/v1_Human_Centric/0_main.pdf"},
    {"name": "v3_Cog2Soc_fixes",       "pdf": "overleaf/v4_AAAI_workshop/v3_Cog2Soc_fixes/0_main.pdf"},
    {"name": "v4_Data2AgentEx",        "pdf": "overleaf/v4_AAAI_workshop/v4_Data2AgentEx/0_main.pdf"},
    {"name": "v5_Continual_Causality", "pdf": "overleaf/v4_AAAI_workshop/v5_Continual_Causality/0_main.pdf"}
  ],
  "inventory": {
    "todo_tables": [
      {"file": "overleaf/TODOs.md", "heading": "GPU (run in this order", "name_col": 1, "status_cols": [2],
       "check_unmapped": true, "ignore": ["Cut the 300 H1 clips"]},
      {"file": "overleaf/v4_AAAI_workshop/TODOs.md", "heading": "Done and closed", "name_col": 0, "status_cols": [2, 3],
       "check_unmapped": false}
    ],
    "plan_table": {"file": "overleaf/v4_AAAI_workshop/TODOs.md", "heading": "GPU results per submission", "note_col": 5,
                   "columns": {"v3_Cog2Soc_fixes": "Cog2Soc", "v4_Data2AgentEx": "Data2AgentEx"}},
    "results_globs": ["knowledge-base/results/*.json"],
    "registries": [{"file": "configs/arm_registry.yaml", "block": "arms", "key_regex": "^\\s{2}([A-Za-z0-9_]+):\\s*\\{"}],
    "queue_files": []
  },
  "experiments": [
    {"id": "main_ladder", "name": "Main comparison, 13 diagnostics", "results": ["vjepa_2_1_vit[gG]_", "coherence_ladder", "diag13_", "hook_gain_cost_"],
     "arms": ["pretrain_encoder", "full_ft_encoder", "lpft_encoder", "peft_lora_encoder", "peft_dora_encoder",
              "surgical_autorgn_encoder", "surgery_3stage_DI_diheavy_encoder"],
     "keywords": ["strongest rival", "2B\\s*·\\s*10k", "1B\\s*·\\s*115k"]},
    {"id": "attribution", "name": "Attribution ladder (RAW)", "todo": "Attribution ladder", "arms": ["surgery_raw_encoder"],
     "keywords": ["Where the gain comes from", "\\bRAW\\b"]},
    {"id": "video_heldout", "name": "Video held-out test (1B*)", "todo": "Video held-out", "plan": "Video held-out",
     "results": ["heldout_video_"], "keywords": ["1B\\s*[∗*]", "unseen videos", "unused in training", "video-disjoint"]},
    {"id": "random_view", "name": "Random-view control", "todo": "Random-view control", "plan": "Random-view",
     "results": ["randview_"], "arms": ["surgery_3stage_DI_randview_encoder"], "keywords": ["random views?"]},
    {"id": "density", "name": "Density split", "todo": "Density split", "plan": "Density split", "results": ["density_split_", "density_count_", "density_scene_"],
     "keywords": ["crowd-density tag", "density split", "Mask gap grows", "gain over RAW grows with (tagged )?crowd", "crowd low", "Dense crowd"]},
    {"id": "western", "name": "Western clips, 4 models", "todo": "Western clips", "plan": "Western clips",
     "results": ["western_"], "keywords": ["1B\\s*†", "Western clips", "Western test set", "Western cities"]},
    {"id": "fj_seeds", "name": "FactorJEPA seeds 2, 3", "todo": "FactorJEPA seeds", "plan": "FactorJEPA seeds",
     "arms": ["surgery_3stage_DI_diheavy_seed2_encoder", "surgery_3stage_DI_diheavy_seed3_encoder"],
     "keywords": ["Ours,? (mean|SD)", "Ours 3 seeds", "means and SDs", "seeds 2 and 3"]},
    {"id": "raw_seeds", "name": "RAW seeds 2, 3", "todo": "RAW seeds?", "plan": "RAW seeds",
     "arms": ["surgery_raw_seed2_encoder", "surgery_raw_seed3_encoder"], "keywords": ["RAW,? mean", "RAW seeds?", "RAW \\d seeds"]},
    {"id": "lora_seeds", "name": "LoRA seeds 2, 3", "todo": "LoRA seeds", "plan": "LoRA seeds",
     "arms": ["peft_lora_seed2_encoder", "peft_lora_seed3_encoder"], "keywords": ["LoRA,? (mean|SD)", "LoRA seeds?"]},
    {"id": "stage_ckpts", "name": "Stage checkpoints", "todo": "Stage checkpoints", "plan": "Stage checkpoints",
     "arms": ["surgery_3stage_DI_diheavy_stages_encoder"], "keywords": ["after stage \\d", "after every stage", "per-stage", "stage-wise", "after-stage", "after (the )?(layout|agent|interaction) stage",
                  "One FactorJEPA run"]},
    {"id": "bg_swap", "name": "Background swap test", "todo": "Background swap", "plan": "Background swap",
     "results": ["background_swap_"],
     "keywords": ["background swap", "swap test", "swapped background", "swapping backgrounds?", "pasted on"]},
    {"id": "human_check", "name": "Human check of interaction pairs", "results": ["human_label_check"],
     "keywords": ["Human check of automatic pairs", "\\d+% confirmed", "human rat(ings?|ers)", "kappa", "three raters"]},
    {"id": "retention", "name": "Retention on the pretraining distribution (G17, Kinetics-700)", "todo": "Retention on V-JEPA 2.1's own pretraining data", "plan": "General video retention",
     "results": ["retention_kinetics_"],
     "keywords": ["retention on (the )?(original|general|pretraining)", "general[- ]video retention", "Kinetics-700", "own pretraining data"]},
    {"id": "western_retention", "name": "Transfer on the remaining Western reference clips (G1)", "todo": "(Retention(:| on)|Transfer \\(not retention\\):) the (4 )?remaining",
     "results": ["western_1B10k_paired_8arms", "western_motion_cos_8arms"],
     "keywords": ["Transfer to the Western reference clips", "retention on (the )?(remaining )?Western", "Western Clips, All Methods", "LP-FT and Auto-RGN predict worse"]},
    {"id": "seeds_4_5", "name": "Seeds 4 and 5 (FactorJEPA, RAW, LoRA)", "todo": "Seeds 4 and 5",
     "arms": ["surgery_3stage_DI_diheavy_seed4_encoder", "surgery_3stage_DI_diheavy_seed5_encoder", "surgery_raw_seed4_encoder", "surgery_raw_seed5_encoder"],
     "keywords": ["seeds 4 and 5", "five seeds"]},
    {"id": "m1_variance", "name": "M1 variance split by seed, video and clip (N2)", "results": ["m1_variance_split_"],
     "skip": {"v3_Cog2Soc_fixes": "submitted Nov 30, before M1", "v4_Data2AgentEx": "submitted Dec 1, before M1"},
     "keywords": ["variance split", "seed-to-seed", "seeds would be needed", "share of the variance"]},
    {"id": "scene_breakdown", "name": "N3 breakdown by scene type", "results": ["scene_breakdown_"],
     "skip": {"v3_Cog2Soc_fixes": "submitted Nov 30", "v4_Data2AgentEx": "submitted Dec 1"},
     "keywords": ["by scene type", "scene-type breakdown", "markets and dense crowds", "on unseen videos by scene"]},
    {"id": "density_axes", "name": "N14 density axes 3 to 5", "results": ["density_axes_"],
     "skip": {"v3_Cog2Soc_fixes": "submitted Nov 30", "v4_Data2AgentEx": "submitted Dec 1"},
     "keywords": ["heterogeneity", "truncated by the frame", "interaction pressure", "mix has an entropy", "touch the frame edge"]},
    {"id": "one_seed_effects", "name": "N15 115k and 2B effects clustered by video (T2)", "results": ["m1_one_seed_"],
     "skip": {"v3_Cog2Soc_fixes": "submitted Nov 30", "v4_Data2AgentEx": "submitted Dec 1"},
     "keywords": ["clustered by source video", "resample whole source videos"]},
    {"id": "m2", "name": "M2 tests (shrinkage failed; restated as feature contraction)",
     "results": ["m2_shrinkage_", "m2v2_"],
     "skip": {"v3_Cog2Soc_fixes": "ICML math gate", "v4_Data2AgentEx": "ICML math gate"},
     "keywords": ["feature contraction", "contract their features", "median shrinkage"]},
    {"id": "motion_cos_encoder_only", "name": "N32 Motion cosine on encoder features only",
     "results": ["motion_cos_encoder_only"],
     "skip": {"v3_Cog2Soc_fixes": "submitted Nov 30; camera-ready", "v4_Data2AgentEx": "submitted Dec 1; camera-ready"},
     "keywords": ["encoder features only", "without the motion head"]},
    {"id": "horizon_g6", "name": "G6 horizon curve and M2 outputs (eval only)", "todo": "Horizon curve (\\(was N9\\) )?and M2 outputs",
     "results": ["g6_horizon_"],
     "keywords": ["Latent L1 per prediction step", "horizon curve", "per-step error", "grow with the prediction horizon"]},
    {"id": "forecast_probe", "name": "Road-user forecasting probe", "todo": "Road-user forecasting", "plan": "Road-user forecasting",
     "results": ["road_user_forecast_"], "keywords": ["forecasting probe", "road-user forecasting", "enter(s|ing) the camera.s path", "entry AUROC"]},
    {"id": "city_heldout", "name": "City held-out retrain", "todo": "City held-out", "plan": "City held-out",
     "results": ["g4_city", "g4_cityout_"],
     "arms": ["pretrain_cityout_encoder", "surgery_raw_cityout_encoder", "surgery_3stage_DI_diheavy_cityout_encoder", "peft_lora_cityout_encoder"],
     "keywords": ["held-out cities (keep|hold|rank|match)", "on (the )?(unseen|held-out) cities", "cities (left|held) out of training", "unseen cities"]},
    {"id": "full_ft_115k", "name": "Full fine-tuning, 115k", "todo": "Full fine-tuning", "plan": "Full fine-tuning",
     "reason": "not for the workshops; open as ICML G3", "keywords": ["full fine-tuning at 115k", "Full FT,? 1B\\s*·\\s*115k"]},
    {"id": "cassle_ewc", "name": "CaSSLe and EWC baselines", "todo": "CaSSLe(,| or| and) EWC rivals?",
     "arms": ["cassle_encoder", "ewc_encoder"],
     "keywords": ["CaSSLe", "\\bEWC\\b", "elastic weight"]},
    {"id": "bench_baselines", "name": "Evaluation pass on every arm, common target (G9)", "todo": "(Benchmark baselines|Evaluation pass on every arm)",
     "results": ["frozen_leaderboard_"],
     "keywords": ["frozen encoders scored", "benchmark baselines?", "frozen[- ]encoder leaderboard", "off-the-shelf video models"]},
    {"id": "unstaged_raw", "name": "Unstaged RAW control (G10)", "todo": "Unstaged RAW control",
     "results": ["g10_onestage_"],
     "arms": ["surgery_raw_onestage_encoder", "surgery_raw_onestage_seed2_encoder", "surgery_raw_onestage_seed3_encoder"],
     "keywords": ["unstaged RAW", "one-stage RAW", "unstaged control", "one training stage", "1 stage instead of 3", "one-stage update"]},
    {"id": "randview_seeds", "name": "Random views seeds 2 and 3 (G11)", "todo": "Random views, seeds 2 and 3",
     "results": ["randview_3seeds_"],
     "arms": ["surgery_3stage_DI_randview_seed2_encoder", "surgery_3stage_DI_randview_seed3_encoder"],
     "keywords": ["random views,? seeds? 2", "random views in (all )?three seeds", "random views,? 3 seeds", "flatter than random views in every seed"]},
    {"id": "trajectory_forecast", "name": "Trajectory forecasting on human tracks (G12)", "todo": "Trajectory-level forecasting",
     "keywords": ["trajectory-level forecasting", "human-verified tracks"]},
    {"id": "other_family", "name": "Independent world-model family (G13)", "todo": "(Independent world-model family|Generality \\(L5\\))",
     "keywords": ["second pretrained family", "independent world-model family"]},
    {"id": "after_icml_runs", "name": "After-ICML runs: 2B seeds, sequential updates, powered view study (G14)", "todo": "After-ICML runs",
     "keywords": ["sequential updates", "powered view study"]},
    {"id": "dispersion_fix", "name": "A fix for the cost: dispersion-preserving update (G15)", "todo": "A fix for the cost",
     "results": ["g15_dispersion_fix_"],
     "arms": ["surgery_raw_dispersion_encoder", "surgery_raw_dispersion_seed2_encoder", "surgery_raw_dispersion_seed3_encoder"],
     "keywords": ["dispersion penalty", "RAW plus the fix", "keeping dispersion"]},
    {"id": "forecast_head", "name": "Forecasting head against persistence (G16)", "todo": "A forecasting head that can beat persistence",
     "results": ["g16_forecast_head_"],
     "keywords": ["nonlinear head", "forecasting head", "beats? persistence"]},
    {"id": "dev_sweep", "name": "iter18 development arms", "todo": "iter18 dev arms", "table_fit": false,
     "arms": ["pretrain_2X_encoder", "pretrain_head", "surgery_3stage_DI_encoder", "surgery_noDI_encoder", "surgery_3stage_DI_head",
              "surgery_noDI_head", "surgery_3stage_DI_replay25_encoder", "surgery_3stage_DI_tccaux_encoder",
              "surgery_3stage_DI_intervene_encoder", "surgical_3stage_DI_wiseft_encoder", "surgical_intervene_wiseft_f30_encoder",
              "surgical_intervene_wiseft_f50_encoder", "surgical_intervene_wiseft_f70_encoder",
              "surgical_diheavy_wiseft_f50_encoder", "surgical_diheavy_wiseft_f70_encoder"],
     "keywords": ["WiSE-FT", "\\breplay\\b", "noDI"]}
  ]
}
```
