# Accepted and rejected papers closest to FactorJEPA, all open submissions (ranked against the ICML 2027 draft)

Made 2026-12-24 by /research-skills:accept-reject-papers.

| Group | Accepted | Rejected |
|---|---|---|
| Diagnostic evaluation | 4 | 3 |
| Mathematical characterization | 4 | 4 |
| DENSEWORLD-115k benchmark | 4 | 4 |
| Controlled training interventions | 4 | 4 |

## Diagnostic evaluation

### Accepted

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 1 | [Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence](https://openreview.net/forum?id=4wUOPsV59s) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 5, 5 | asks what V-JEPA 2.1 and other frozen video encoders really encode, test by test (corruption, occlusion, arrow of time), instead of one final task score | 🟢 relevant | ✅ saved |
| 2 | [Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models](https://openreview.net/forum?id=qHPOtzwRVy) | NeurIPS 2026 Evaluations & Datasets, Poster | 3, 4, 5, 5, 5 | asks what one fidelity score hides in a world model, and scores the same models on three separate axes, with V-JEPA 2.1 among the encoders | 🟢 relevant | ✅ saved |
| 3 | [What Downstream Scores Miss in Point-Cloud Self-Supervised Learning](https://openreview.net/forum?id=l885Aav1TV) | NeurIPS 2026 Evaluations & Datasets, Spotlight | 5, 5, 5 | asks where a self-supervised gain really comes from, and shows that a better downstream score can survive when the claimed mechanism is weakened | 🟢 relevant | ✅ saved |
| 4 | [PixFoundation 2.0: Do Video Multi-Modal LLMs Use Motion in Visual Grounding?](https://openreview.net/forum?id=k9wJGm2f4P) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 4, 5 | asks whether video models use motion and its order at all, with tests a single frame cannot pass | 🟡 partly | ✅ saved |

### Rejected

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 1 | [T2I-ConBench: Text-to-Image Benchmark for Continual Post-training](https://openreview.net/forum?id=aR6QpqqIo9) | ICLR 2026, area datasets and benchmarks, Reject | 4, 6, 6, 6 | asks what a pretrained model gains and what it forgets when its training continues, scoring retention, target gain, forgetting and transfer apart | 🟢 relevant | ✅ saved |
| 2 | [A Unified Evaluation Framework for Frozen Visual Models on Forecasting Tasks](https://openreview.net/forum?id=vBTzW3UHen) | ICLR 2026, all other areas, Reject | 2, 2, 6, 8 | asks how well frozen video backbones forecast the future in their own feature space, read out by small task heads | 🟢 relevant | ✅ saved |
| 3 | [Large Pretraining Datasets Don't Guarantee Robustness after Fine-Tuning](https://openreview.net/forum?id=7QjQ1mpNMX) | ICLR 2026, all other areas, Reject | 2, 4, 4 | asks what a strong pretrained vision model loses after fine-tuning on new data, by testing it on the data it was not tuned for | 🟢 relevant | ✅ saved |

## Mathematical characterization

### Accepted

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 5 | [Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift](https://openreview.net/forum?id=IrodEQg4Nj) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 5, 5 | asks how much of a benchmark gap is signal and how much is noise, by splitting the variance into sources and computing how many tasks or runs a comparison needs | 🟢 relevant | ✅ saved |
| 6 | [Crossing the Validation Crisis: Cross-Validation Reduces Benchmarking Variance Surprisingly Well](https://openreview.net/forum?id=fOqEGBqN5y) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 4, 5 | asks when a gap between two learning methods is real, given noise from limited test samples and from random training, and measures how repeated runs shrink it | 🟢 relevant | ✅ saved |
| 7 | [On the Predictive Power of Representation Dispersion in Language Models](https://openreview.net/forum?id=qvVrAMdK2F) | ICLR 2026, all other areas, Poster | 2, 6, 6, 8 | asks how the spread of a model's features relates to how well it predicts, and tests a training term that keeps features spread out | 🟢 relevant | ✅ saved |
| 8 | [Heads collapse, features stay: Why Replay needs big buffers](https://openreview.net/forum?id=IdW0d0mRnG) | ICLR 2026, all other areas, Poster | 6, 8, 8 | asks what continued training does to feature geometry, with a formal account of which part collapses and which part of the old ability stays | 🟢 relevant | ✅ saved |

### Rejected

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 4 | [Large-Scale Pretraining Offers Modest Benefits for Tabular Transfer Learning](https://openreview.net/forum?id=G5zJaSxMGN) | ICLR 2026, area datasets and benchmarks, Reject | 2, 2, 6, 6 | asks whether a reported pretraining gain is still there once differences are tested for statistical significance, and finds mostly ties | 🟡 partly | ✅ saved |
| 5 | [Random Scaling of Emergent Capabilities](https://openreview.net/forum?id=evfQpBoI8s) | ICLR 2026, all other areas, Reject | 2, 4, 4 | asks how much of a result is the random seed, by modelling the distribution of outcomes across seeds instead of one run | 🟢 relevant | ✅ saved |
| 6 | [Cer-Eval: Certifiable and Cost-Efficient Evaluation Framework for LLMs](https://openreview.net/forum?id=eCx0fOWiSA) | ICLR 2026, all other areas, Reject | 4, 4, 6 | asks how much test data an evaluation needs before its confidence interval supports the conclusion, with bounds on that number | 🟡 partly | ✅ saved |
| 7 | [Measuring Intent Comprehension in LLMs: A Variance Decomposition Framework](https://openreview.net/forum?id=z5A8jZ5vWE) | ICLR 2026, all other areas, Reject | 2, 2, 4, 6, 6 | asks which source the variation in a model's results comes from, by splitting the variance into three named parts | 🟡 partly | ✅ saved |

## DENSEWORLD-115k benchmark

### Accepted

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 9 | [DrivingGen: A Comprehensive Benchmark for Generative Video World Models in Autonomous Driving](https://openreview.net/forum?id=OrgL5DsU0f) | ICLR 2026, area datasets and benchmarks, Poster | 6, 6, 6, 8 | asks how to test driving world models on varied real street video, scoring prediction, temporal coherence and agents separately | 🟢 relevant | ✅ saved |
| 10 | [VUDG: A Dataset for Video Understanding Domain Generalization](https://openreview.net/forum?id=0mUiXz1TNq) | ICLR 2026, area datasets and benchmarks, Poster | 2, 4, 6, 6 | asks how far video models drop on video domains unlike their training data, with a test set built and checked for that shift | 🟢 relevant | ✅ saved |
| 11 | [ShadowTransfer: A Geographic Transfer Benchmark for Overhead Shadow Detection](https://openreview.net/forum?id=nsoesUF2ic) | NeurIPS 2026 Evaluations & Datasets, Poster | 3, 4, 5 | asks what a model loses in a city it never trained on, with human-verified labels and a leave-one-city-out split | 🟢 relevant | ✅ saved |
| 12 | [⁨⁨The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset⁩⁩](https://openreview.net/forum?id=ZAwMzlwtpb) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 5, 5 | asks what existing driving datasets miss, and adds streets with irregular layouts and mixed traffic to widen the geography | 🟡 partly | ✅ saved |

### Rejected

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 8 | [MMHU: A Massive-Scale Multimodal Benchmark for Human Behavior Understanding in Autonomous Driving](https://openreview.net/forum?id=KtUEMPCuTD) | ICLR 2026, area datasets and benchmarks, Reject | 2, 4, 6, 6 | asks how to build a test set of road users from public and driving video, with an annotation pipeline that keeps people in the loop | 🟡 partly | ✅ saved |
| 9 | [CITYREP: A Unified Benchmark for Urban Representations Across Modalities, Tasks, and Cities](https://openreview.net/forum?id=gDqP0u3XZ4) | NeurIPS 2026 Evaluations & Datasets, Reject | 3, 4, 5 | asks how city models should be tested, and shows that random splits inflate scores and change the ranking compared with spatially separate splits | 🟢 relevant | ✅ saved |
| 10 | [AccidentBench: Benchmarking Multimodal Understanding and Reasoning in Vehicle Accidents and Beyond](https://openreview.net/forum?id=f5lIozG83H) | ICLR 2026, area datasets and benchmarks, Reject | 4, 4, 6, 6, 8 | asks how models cope with real traffic video that is hard and safety-critical, with about 2000 videos and human-written labels | 🟡 partly | ✅ saved |
| 11 | [Benchmarking Physical Reasoning of Video Generative Models with Real Physical Experiments](https://openreview.net/forum?id=1E6pburMKc) | ICLR 2026, area datasets and benchmarks, Reject | 2, 4, 6, 6 | asks whether video world models get real dynamics right, with a test set of real recorded videos and physics-based scores | 🟡 partly | ✅ saved |

## Controlled training interventions

### Accepted

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 13 | [What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from an Update Perspective](https://openreview.net/forum?id=jUrzOPgzZq) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 4, 5 | asks what really drives the gain when a pretrained model is adapted, by comparing update types under one fixed protocol, and finds heavy optimization is not the source | 🟢 relevant | ✅ saved |
| 14 | [PINNBench: A Benchmark and Evaluation Study of Training Policy Selection in Hybrid PINN-Operator Solvers](https://openreview.net/forum?id=tV0S5T2Cz8) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 4, 5 | asks which training stage causes the gain, and finds that an equally long stage without the special weighting does the same, over ten seeds with paired bootstrap intervals | 🟡 partly | ✅ saved |
| 15 | [Where Do We (Not) Need Temporal Context in Low-Resource Video Task Adaptation?](https://openreview.net/forum?id=8PgM1tQgBY) | NeurIPS 2026 Evaluations & Datasets, Poster | 4, 4, 5, 5, 6 | asks which part of a pretrained video model to adapt when data are few, comparing adapters and probes on appearance and motion tasks | 🟢 relevant | ✅ saved |
| 16 | [Data-Centric Lessons To Improve Speech-Language Pretraining](https://openreview.net/forum?id=4amNkYCDqX) | ICLR 2026, all other areas, Poster | 4, 4, 4, 8 | asks which training-data choice accounts for a gain, by changing one step of data processing, synthesis or mixing at a time | 🟡 partly | ✅ saved |

### Rejected

<!-- joined-words: off --> <!-- why: paper titles are quoted word for word -->
| # | Paper | Venue | Scores | Why it is close | Audit | Page |
|---|---|---|---|---|---|---|
| 12 | [Midtraining Bridges Pretraining and Posttraining Distributions](https://openreview.net/forum?id=u7L9FOgG7t) | ICLR 2026, all other areas, Reject | 2, 2, 4 | asks what an extra training stage adds over plain continued pretraining, by varying its timing and its data mix separately and measuring forgetting | 🟢 relevant | ✅ saved |
| 13 | [How do Large Language Models Learn New Domain Knowledge?](https://openreview.net/forum?id=oTh8kgWCUO) | ICLR 2026, all other areas, Reject | 0, 4, 4, 6 | asks what helps continued pretraining take in a new domain, with controlled runs that add other views of the same content | 🟢 relevant | ✅ saved |
| 14 | [Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?](https://openreview.net/forum?id=EFTtSR0qnk) | NeurIPS 2026 Evaluations & Datasets, Reject | 3, 3, 4 | asks whether training methods really differ, with about 350 controlled runs over seeds and sizes, and finds the starting checkpoint matters more than the method | 🟢 relevant | ✅ saved |
| 15 | [Are Object-Centric Representations Better At Compositional Generalization?](https://openreview.net/forum?id=DealNNlz94) | ICLR 2026, all other areas, Reject | 2, 2, 4, 4 | asks whether object structure really helps a vision encoder once data, compute and capacity are held equal | 🟡 partly | ✅ saved |

Accepted papers are confirmed on the venue's own site. A rejection is known from Paper Copilot's copy of OpenReview plus the paper's
absence from the venue's accepted list; open its link to read the decision, the reviews and the meta-review. Audit: a fresh agent that
saw neither our reasons nor the decisions compared every abstract with our paper, with random papers mixed in as a control.
