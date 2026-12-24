# CITYREP: A Unified Benchmark for Urban Representations Across Modalities, Tasks, and Cities

- Page: https://openreview.net/forum?id=gDqP0u3XZ4
- Venue: Submitted to NeurIPS 2026 Evaluations and Datasets Track
- Paper licence: CC BY 4.0
- Reviews: CC BY 4.0, OpenReview

**authors:** Junyuan Liu, Xinglei Wang, Zichao Zeng, Jiazhuang Feng, Quan Qin, Ilya Ilyankou, Guangsheng Dong, Tao Cheng

**abstract:** Urban representation learning encodes complex urban environments into general-purpose embeddings for diverse downstream tasks and emerging urban foundation models. However, current evaluations are limited, typically focusing on one or two cities and tasks and relying on random splits that introduce spatial leakage, leading to inflated performance and weak support for cross-location generalization and fair comparison. To address this, we propose CityRep, a unified benchmark that evaluates urban representations across data modalities, cities, and tasks using spatially structured splits. CityRep consists of three key components: (1) a spatial unit-agnostic evaluation framework that supports heterogeneous urban representations through a standardized alignment module; (2) a unified evaluation protocol using block-based spatial splits to mitigate spatial leakage and enable rigorous model comparison; and (3) an extensible multi-city, multi-task benchmark suite spanning 8 cities and 8 tasks across regression, classification, and distribution prediction. We evaluate 11 representative urban representation models. Results show that performance is highly sensitive to the split protocol, with random splits inflating scores and altering model rankings. We also observe substantial variability across cities and tasks, underscoring the need for generalization-aware evaluation. We release CityRep as a reproducible benchmark with datasets, evaluation pipelines, and diagnostic tools to facilitate fair comparison and support future research in urban representation learning towards urban foundation models. Data: https://www.kaggle.com/datasets/cityrep/cityrep; Code: https://anonymous.4open.science/r/CityRep-A2F0.

**review mode:** Double-blind (default; anonymized submission)

**dataset submission:** This submission includes a dataset.

**croissant file:** /attachment/5bad7fd0ffd9e366ac0445f8e07f216bf3de42c3.json

**dataset URL:** https://www.kaggle.com/datasets/cityrep/cityrep/

**code URL:** https://anonymous.4open.science/r/CityRep-A2F0/

**primary area:** ai_4_physical_sciences

**contribution type:** benchmark_design_and_benchmark_analysis

## Decision, by Program Chairs, Sep 24 2026

**title:** Paper Decision

**decision:** Reject

**metareview:** This paper introduces CityRep, a unified benchmark for evaluating urban representation learning models across multiple data modalities, eight downstream tasks, and eight cities, using spatial block splits to prevent leakage and demonstrating that large pretrained remote-sensing embeddings generally perform best while revealing high variability across tasks and cities. Its strengths lie in the careful spatial cross-validation design, the ambitious effort to compare diverse representation types under a single interface, and the diagnostic ablations that clarify alignment choices. However, the paper suffers from critical weaknesses: the formal notation is largely unused and could be replaced with clear prose, the alignment protocol involves unvalidated and inconsistent design decisions such as unspecified aggregation versus point-sampling without ablation, the MLP probing methodology is under-specified and not shown to be fair across models with vastly different embedding dimensionalities, and, most importantly, no statistical significance testing is provided, so the reported model rankings cannot be distinguished from noise given that cross-city variance is huge relative to the performance differences. Due to these methodological issues, which undermine the reliability of the benchmark’s primary conclusions, I recommend rejection.

**final justification:** CityRep benchmarks urban representations across modalities, eight tasks, and eight cities with spatial block splits, finding large pretrained remote-sensing embeddings often perform best amid high variability. Strengths include careful spatial cross-validation, a unified comparison interface, and diagnostic ablations. Yet critical methodological flaws undermine reliability: unused formal notation; unvalidated, inconsistent alignment choices (unspecified aggregation vs. point-sampling); under-specified MLP probing likely unfair across embedding dimensions; and no statistical significance testing. With cross-city variance dwarfing performance gaps, rankings may reflect noise. These issues compromise the benchmark's conclusions. Reject.

## Meta Review, by Area Chair VncF, Jul 22 2026

**metareview:** This paper introduces CityRep, a unified benchmark for evaluating urban representation learning models across multiple data modalities, eight downstream tasks, and eight cities, using spatial block splits to prevent leakage and demonstrating that large pretrained remote-sensing embeddings generally perform best while revealing high variability across tasks and cities. Its strengths lie in the careful spatial cross-validation design, the ambitious effort to compare diverse representation types under a single interface, and the diagnostic ablations that clarify alignment choices. However, the paper suffers from critical weaknesses: the formal notation is largely unused and could be replaced with clear prose, the alignment protocol involves unvalidated and inconsistent design decisions such as unspecified aggregation versus point-sampling without ablation, the MLP probing methodology is under-specified and not shown to be fair across models with vastly different embedding dimensionalities, and, most importantly, no statistical significance testing is provided, so the reported model rankings cannot be distinguished from noise given that cross-city variance is huge relative to the performance differences. Due to these methodological issues, which undermine the reliability of the benchmark’s primary conclusions, I recommend rejection.

**final justification:** CityRep benchmarks urban representations across modalities, eight tasks, and eight cities with spatial block splits, finding large pretrained remote-sensing embeddings often perform best amid high variability. Strengths include careful spatial cross-validation, a unified comparison interface, and diagnostic ablations. Yet critical methodological flaws undermine reliability: unused formal notation; unvalidated, inconsistent alignment choices (unspecified aggregation vs. point-sampling); under-specified MLP probing likely unfair across embedding dimensions; and no statistical significance testing. With cross-city variance dwarfing performance gaps, rankings may reflect noise. These issues compromise the benchmark's conclusions. Reject.

### Official Comment, by Authors, Aug 04 2026

**comment:** We sincerely thank the Area Chair and all reviewers for their careful assessment and constructive discussion. We are encouraged that the reviews consistently recognize the value of CityRep. Reviewer `fa3m`, after considering the additional evidence during rebuttal, found the *main concerns addressed, including those regarding **statistical reliability and evaluation-design robustness***, and raised the score from 3 to 5; Reviewer `QdxA` described it as a *“robust and novel unified benchmark”* with a strong concept and implementation, and Reviewer `3EuT` described it as a *“technically solid, broad, and practically useful benchmarking effort”*.

During the rebuttal, we mainly strengthened the following aspects:

1. **Statistical reliability and uncertainty.** We report cross-seed standard deviations and seed-wise ranking stability. Rankings across five seeds show high concordance (**Kendall’s W = 0.948**) and the same top-five ordering across all seeds.

2. **Robustness to evaluation design choices.** We test alternative raster pooling and downstream heads. Rankings remain highly correlated for mean versus max pooling (**Spearman ρ = 0.973**) and across MLP widths (**ρ = 0.955–0.966**), while the leading models remain stable.

3. **Cross-city transfer.** We add leave-one-city-out evaluation without target-city tuning and further extend it to **all 11 CityRep models across seven tasks**, providing complementary evidence of transfer to unseen cities.

4. **Scope and interpretation.** We clarify that CityRep’s novelty lies in benchmark integration and standardized evaluation rather than new raw-data collection or the invention of spatial validation, and distinguish intra-city spatial generalization from unseen-city transfer.

5. **Experimental and implementation details.** We add land-use label audits, confusion analyses, city-wise and task-wise results, and clarify alignment, baseline reproduction, downstream heads, and optimization settings.

6. **Reproducibility and presentation.** We update the anonymous repository with the complete revised reproducibility package and address artifact accessibility, figures, notation, limitations, metadata, and appendix organization.

Overall, the rebuttal provides substantial new evidence on the reliability, robustness, transferability, and intended scope of CityRep. In particular, the methodological concerns that motivated the initial assessment have now been directly examined, and the reviewer discussion reflects this updated evidence. We respectfully ask that the full rebuttal and discussion be considered in the final assessment.

## Official Review, by Reviewer 3EuT, Jun 23 2026

**title:** A comprehensive urban representation benchmark, but with limited dataset novelty and under-supported generalization claims

**summary:** The paper presents CityRep, a unified benchmark for evaluating urban representations across heterogeneous modalities, spatial supports, cities, and downstream tasks. The benchmark aligns different types of urban representations, including raster embeddings, region-level representations, entity-based features, and coordinate encoders, to common task units through a standardized spatial alignment module. It then evaluates these representations on eight downstream tasks across eight cities, using spatial block splits to reduce spatial leakage.

The paper evaluates eleven representative urban and geospatial representation models under this unified protocol. The main empirical findings are that model performance varies substantially across cities and tasks, and that random splits can inflate apparent performance and alter benchmark conclusions relative to spatial block splits. The authors release datasets, processed benchmark files, evaluation pipelines, model manifests, and diagnostic tools, with the goal of supporting more reproducible evaluation of urban representation learning and future urban foundation models.

The submission is well organized and experimentally rich. However, I remain concerned that the benchmark’s core dataset contribution is largely an integration and harmonization of existing public geospatial products, and that the paper’s claims about general-purpose urban representations and urban foundation models are not fully supported by the mainly intra-city evaluation protocol.

**contribution type check:** Yes

**strengths:** The paper addresses an important evaluation problem in urban representation learning. Existing evaluations often focus on a small number of cities or tasks and may rely on random splits that are inappropriate under spatial autocorrelation. CityRep provides a unified evaluation protocol that makes heterogeneous urban representations more comparable across spatial units, modalities, cities, and task domains.

The experimental coverage is substantial. The benchmark includes eight tasks spanning morphology, demographics, economy, and environment, and evaluates eleven representation models across eight cities with multiple spatial split seeds. This breadth is a clear strength and makes the paper more informative than a narrow single-city or single-task evaluation.

The spatial alignment module is practically useful. Urban representations naturally exist on different supports, such as raster grids, H3 cells, regions, entities, or coordinates. The paper provides a systematic way to align these representations to downstream task units, which is valuable for fairer comparison among heterogeneous methods.

The most valuable empirical contribution is the demonstration that random splits do not merely inflate performance, but can also change benchmark conclusions and model rankings. This is more specific than the general observation that spatial leakage exists. In the context of urban representation learning, the paper provides useful evidence that evaluation protocol can materially affect leaderboard interpretation.

The paper is generally clear and transparent. It includes detailed task descriptions, evaluation metrics, aggregation rules, baseline reproduction notes, alignment ablations, linear-probe results, and split-granularity sensitivity analyses. The authors also acknowledge important limitations, including data quality, the dependence on public geospatial products, uneven modality availability, and the lack of systematic zero-shot cross-city evaluation.

**weaknesses:** My main concern is that the benchmark’s dataset contribution appears incremental within urban representation learning. Most downstream labels are constructed from existing public or administrative geospatial products, such as land-use or zoning data, OpenStreetMap, WorldPop, gridded GDP, VIIRS nighttime lights, PM2.5 products, and MODIS land-surface temperature. The paper’s contribution is mainly to harmonize, align, and evaluate these sources under a unified protocol. This is useful engineering and benchmarking work, but the paper should be more modest about the novelty of the dataset itself.

Second, the connection to urban foundation models is not fully substantiated. The paper motivates general-purpose urban representations and urban foundation models, but the main evaluation is still largely intra-city: models are trained and evaluated on spatially held-out areas within each city. This is a stronger protocol than random splitting, but it does not directly test several capabilities that would be central to urban foundation models, such as leave-one-city-out transfer, zero-shot evaluation on unseen cities, cross-city adaptation, robustness to missing modalities, or multi-task transfer. The authors mention that zero-shot cross-city generalization remains future work, but this limitation is important enough that it weakens the paper’s central motivation.

Third, although the spatial split contribution is useful, the paper should separate more clearly what is methodologically new from what is a domain-specific empirical confirmation. Spatially structured validation is already well established in spatial statistics, ecological modeling, remote sensing, and geospatial ML. The paper’s contribution is therefore not the idea that random splits are problematic, but the systematic demonstration that split choice changes performance and rankings for urban representation models. I would encourage the authors to frame this more precisely.

Fourth, the land-use classification task raises concerns about label consistency and benchmark interpretability. The land-use labels are harmonized across city-specific taxonomies into a shared set of benchmark classes, with an LLM-assisted initial mapping followed by manual auditing. This is a reasonable practical choice, but the resulting LUC performance is quite low across models, with macro-F1 values mostly around 0.15--0.35. It is therefore unclear whether poor LUC performance reflects weak urban representations, noisy labels, cross-city taxonomy mismatch, or insufficient harmonization. Since LUC is one of the central urban morphology tasks, the paper should provide a stronger label-quality analysis for this task.

Fifth, the model comparison may still be affected by representation-specific reproduction and alignment choices. I appreciate that the authors provide an H3-first aggregation ablation, linear-probe results, and block-size sensitivity analysis. However, these analyses do not fully isolate whether some methods benefit from more favorable preprocessing or reproduction choices. For example, AETHER is reported as a CityRep-trained checkpoint and achieves the best or near-best performance on several tasks, including GDP, PM2.5, and AGE. This raises a question about whether its training, tuning, or data preparation is fully symmetric with off-the-shelf feature products and reproduced baselines. The paper would benefit from a clearer discussion of possible asymmetries in baseline reproduction.

Sixth, the benchmark is broad but not equally reliable across tasks and cities. The authors acknowledge that public geospatial products vary in uncertainty, update cycle, spatial resolution, and semantic definition. This limitation is especially important for socioeconomic and demographic targets. Without a more explicit label-quality or uncertainty analysis, it is difficult to know whether model rankings reflect representation quality or artifacts of source data quality.

Finally, the release and reproducibility aspects should be checked carefully under the ED dataset requirements. The paper provides data and code links and claims to release processed datasets, evaluation pipelines, model manifests, and diagnostic tools. However, for a dataset-track submission, it is important to verify that the dataset is in final form, that metadata and Croissant/Responsible AI fields are complete, and that the OpenReview automated dataset reviewer report does not identify major issues.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** I do not see major ethical concerns requiring an ethics review. The benchmark uses public or aggregated spatial data and is intended for research evaluation rather than direct policy deployment. However, urban prediction tasks can encode socioeconomic inequality, uneven data coverage, and city-specific data quality biases. The authors should continue to emphasize that benchmark scores should not be interpreted as evidence that a model is ready for deployment in planning, resource allocation, or environmental decision-making.

The land-use, demographic, economic, and environmental tasks may also reflect heterogeneous source quality across cities. The released documentation should clearly describe source limitations, missingness, licensing, spatial resolution, update cycles, and potential biases for each city and task.

**reproducibility:** Partly

**reproducibility comments:** The paper provides a detailed benchmark protocol, including spatial alignment, spatial block splitting, metrics, downstream heads, training seeds, aggregation rules, and baseline descriptions. The authors also state that they release datasets, evaluation pipelines, processed benchmarks, model manifests, and diagnostic tools. These are positive for reproducibility.

However, I would still mark reproducibility as partly rather than fully established unless the released Kaggle dataset, code repository, metadata, Croissant/Responsible AI fields, and automated dataset reviewer report can all be verified as complete and usable. The benchmark involves many heterogeneous baselines and external data sources, including POIs, street-view imagery, OSM entities, and remote-sensing embedding products. The authors should clearly state which results can be reproduced directly from released assets, which use precomputed embeddings, and which require external raw data access or substantial preprocessing.

It would also be helpful to provide a compact reproducibility checklist for rerunning the full benchmark: exact data versions, train/validation/test split files, random seeds, baseline checkpoints or feature files, preprocessing scripts, environment files, and expected runtime/storage requirements.

**dataset assessment:** Partly

**dataset comments:** CityRep is a useful benchmark package for urban representation learning. Its value comes from harmonizing heterogeneous public geospatial data sources, aligning representations to common task units, and standardizing evaluation across multiple cities and tasks. The release of processed benchmark data, model manifests, and diagnostic tools is important and should reduce duplicated preprocessing effort in this subfield.

At the same time, the dataset contribution is largely based on existing public geospatial products rather than new data collection or new annotation at scale. This is a valid benchmark contribution, but the novelty lies more in integration and evaluation protocol than in the data itself. The paper should be more explicit about this positioning.

For a dataset-track submission, I would like to see clearer documentation of the full dataset schema, source licenses, redistribution constraints, Croissant metadata, Responsible AI fields, city-specific label quality, missing-data patterns, versioning, and long-term maintenance plan. I would also like the authors to clarify whether all baseline embeddings and preprocessed assets are included in the released package.

**limitations:** The authors provide a useful limitations section and acknowledge several important issues, including data quality, public data dependence, uneven modality availability, spatial split design choices, and the absence of systematic zero-shot cross-city evaluation.

However, I think the limitations section should more directly discuss three issues. First, CityRep is primarily an intra-city spatial generalization benchmark, which is not the same as evaluating general-purpose urban foundation models across unseen cities. Second, the land-use harmonization process may introduce label noise or taxonomy mismatch that materially affects the LUC task. Third, model rankings may depend on baseline reproduction choices and alignment/preprocessing choices, especially when some models use off-the-shelf products while others are CityRep-compatible reproductions or CityRep-trained checkpoints.

**questions:** 1. Can the authors provide stronger evidence for the urban foundation model motivation? A leave-one-city-out or zero-shot cross-city experiment, even on a subset of models and tasks, would directly test whether the benchmark supports claims about general-purpose urban representations. If such an experiment is not feasible, I would recommend substantially weakening the urban foundation model framing.
2. How should readers interpret the low land-use classification performance? Can the authors provide an analysis separating representation limitations from label noise or cross-city taxonomy mismatch? For example, a per-class confusion analysis, inter-source consistency check, manual audit sample, or city-wise label-noise estimate would help determine whether LUC is a reliable benchmark task.
3. Can the authors clarify whether AETHER receives any advantage from being a CityRep-trained checkpoint compared with off-the-shelf feature products and other reproduced baselines? Please provide more details on training data, hyperparameter tuning, validation protocol, and whether any downstream task labels or task distributions could indirectly influence the representation.
4. How sensitive are the main rankings to the alignment procedure beyond the reported H3-first ablation? In particular, do raster aggregation, coordinate querying, and H3 pooling affect different model families differently? A concise analysis of whether model rankings remain stable under alternative alignment choices would strengthen the benchmark.
5. Can the authors clearly state which assets are fully released and directly reusable? In particular, are all split files, task labels, model embeddings, baseline manifests, code, metadata, Croissant/Responsible AI fields, and documentation available in final form?

My score could increase if the authors provide either a convincing cross-city generalization experiment or a clearer narrowing of the claims, together with stronger analysis of LUC label quality and baseline reproduction asymmetry. My score could decrease if the dataset release is incomplete, if the Croissant/Responsible AI metadata is missing, or if the main leaderboard depends strongly on unaddressed preprocessing or reproduction asymmetries.

**rating:** 3

**confidence:** 4

**paper formatting concerns:** I did not notice major formatting or anonymity concerns. The authors should ensure that the data and code links comply with the ED track’s anonymity, dataset-access, and artifact-release policies.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** I appreciate the authors‘ comments during rebutal phase.  However, their comments do not address all my concerns. Thus I intend to keep my original score.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Response to Reviewer 3EuT

We thank the reviewer for recognizing CityRep's breadth, practical alignment framework, and spatial-evaluation contribution.

## 1. Contribution scope and spatial validation

Urban representation learning is still at an early stage. Existing methods differ substantially in modality, spatial support, resolution, access mechanism, task design, and evaluation protocol, making direct comparison difficult. CityRep addresses this gap by harmonizing heterogeneous task data, aligning different representation types to common task units, and evaluating them under shared splits, probes, metrics, and seeds. Its main contribution is therefore not new sensing at scale, but a unified and reproducible evaluation infrastructure that can accelerate progress in urban representation learning.

CityRep does not claim new raw observations. We will clarify that its dataset contribution lies in the benchmark-ready integration of heterogeneous public products through common schemas, provenance records, harmonized task definitions, representation-aware alignment, shared spatial evaluation, and reusable processed files.

Spatial cross-validation is also established. We will revise the contribution statement to avoid implying a new splitting algorithm:

> **We adopt a spatially structured evaluation methodology, including spatial-unit alignment and block-based spatial splits, and systematically show that random splits inflate performance and can alter model rankings.**

The contribution is the systematic analysis of spatial validation across heterogeneous urban representations. For example, random splitting changes CaLLiPer's mean task rank from 4.750 to 2.000, Space2Vec's from 7.500 to 4.375, and AETHER's from 1.750 to 3.625. Thus, split choice changes not only absolute scores but also comparative conclusions.

## 2. Leave-one-city-out transfer

CityRep's harmonized task definitions make a controlled cross-city test possible: the same probe is trained on seven cities and evaluated on the eighth. However, **Geography's Second Law emphasizes spatial heterogeneity**: geographic variables, their distributions, and their relationships vary across locations. Consequently, a model trained across cities should not be expected to reproduce the unseen city's absolute target scale without local calibration. We therefore evaluate whether the learned representations preserve the unseen city's **relative within-city spatial structure**, rather than claiming globally comparable absolute-value prediction.

We completed eight-fold leave-one-city-out evaluation on seven tasks. We evaluate AETHER, AlphaEarth, TESSERA, and the non-pretrained PE baseline using both a linear probe and the shared MLP-1024. Embeddings remain frozen, all models use identical settings, and no target-city tuning is performed. Regression targets retain each task's within-city z-score, and Pearson correlation is used because it is invariant to this affine transformation. LUC retains macro F1.

### Linear probe

| Model | LUC F1 | RDE r | POP r | GDP r | NTL r | PM2.5 r | LST r | Mean rank ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AETHER | .099 | .318 | .443 | .495 | .372 | .200 | .333 | 2.696 |
| AlphaEarth | .136 | .630 | .581 | .670 | .736 | .198 | .575 | 1.643 |
| TESSERA | .156 | .639 | .587 | .638 | .704 | .272 | .463 | 1.804 |
| PE | .047 | -.029 | .006 | -.006 | .129 | .243 | -.066 | 3.857 |

### MLP-1024

| Model | LUC F1 | RDE r | POP r | GDP r | NTL r | PM2.5 r | LST r | Mean rank ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AETHER | .088 | .190 | .341 | .446 | .379 | .182 | .152 | 2.518 |
| AlphaEarth | .140 | .542 | .317 | .499 | .693 | .251 | .278 | 2.000 |
| TESSERA | .144 | .661 | .494 | .633 | .686 | .298 | .335 | 1.625 |
| PE | .043 | .038 | -.075 | -.069 | .007 | -.065 | .005 | 3.857 |

Each score averages the eight held-out-city folds. Mean rank first ranks models within each held-out city and task, then averages the resulting 56 city-task ranks.

The learned representations preserve substantially more unseen-city structure than PE under both probes. AlphaEarth leads under the linear probe, while TESSERA leads under the MLP, so we do not claim a universal winner. We therefore position the primary CityRep protocol explicitly as **intra-city spatial generalization**, while using LOCO as a complementary test of unseen-city transfer.

## 3. Land-use label quality and interpretation

LUC is a demanding task: a lightweight probe must infer 12 semantic classes from frozen embeddings without task-specific end-to-end learning. Under the main intra-city protocol, AETHER, AlphaEarth, and TESSERA obtain macro F1 scores of .343, .346, and .322. These values reflect a combination of representation limitations, class imbalance, source uncertainty, and taxonomy mismatch.

After the initial LLM-assisted mapping, we manually audited all 490 source-label/detail mappings across eight cities. Every mapping has an explicit benchmark class, and each city contains 100,000 benchmark samples.

| Class (%) | LDN | NYC | SGP | SYD | MUM | NBO | JKT | CPT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residential | 56.2 | 85.4 | 16.5 | 26.5 | 25.7 | 19.2 | 42.0 | 11.4 |
| Mixed Use | 0.3 | 6.3 | 1.4 | 0.7 | 0.0 | 1.4 | 0.0 | 0.5 |
| Commercial | 3.1 | 2.5 | 0.9 | 2.2 | 2.7 | 1.0 | 17.7 | 0.9 |
| Industrial | 2.7 | 1.1 | 15.4 | 3.4 | 5.4 | 3.8 | 7.2 | 2.1 |
| Transportation | 5.5 | 1.3 | 16.7 | 3.4 | 3.5 | 2.7 | 13.6 | 8.8 |
| Green/Recreation | 18.1 | 0.1 | 19.3 | 30.5 | 26.4 | 55.9 | 8.3 | 9.8 |
| Institutional/Civic | 0.0 | 1.0 | 3.7 | 3.1 | 3.8 | 6.7 | 7.6 | 2.1 |
| Utilities | 0.0 | 0.0 | 1.8 | 1.0 | 2.1 | 0.0 | 0.2 | 1.2 |
| Water | 2.7 | 0.0 | 5.5 | 2.5 | 5.6 | 1.9 | 3.2 | 0.0 |
| Agriculture/Rural | 11.3 | 0.0 | 0.8 | 22.4 | 3.8 | 0.0 | 0.2 | 40.3 |
| Vacant/Reserve | 0.0 | 2.2 | 11.9 | 2.1 | 16.7 | 0.1 | 0.0 | 0.0 |
| Other | 0.2 | 0.0 | 6.0 | 2.2 | 4.4 | 7.3 | 0.1 | 22.9 |

The table shows substantial imbalance and unequal class support, rather than a direct label-noise estimate. We will release the complete mappings and support statistics and report city-level and class-level F1 scores and confusion matrices.

As one example, London--AETHER achieves macro F1 = .487 under the main intra-city protocol. The row-normalized confusion matrix pools held-out predictions across five seeds.

| True/Pred | Res | Mix | Com | Ind | Trn | Grn | Civ | Utl | Wat | Agr | Vac | Oth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Res | 92 | 0 | 1 | 1 | 1 | 4 | 0 | 0 | 0 | 1 | 0 | 0 |
| Mix | 77 | 2 | 4 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Com | 38 | 0 | 33 | 12 | 4 | 10 | 0 | 0 | 0 | 3 | 0 | 0 |
| Ind | 31 | 0 | 5 | 54 | 3 | 2 | 0 | 0 | 1 | 4 | 0 | 0 |
| Trn | 70 | 0 | 1 | 2 | 18 | 6 | 0 | 0 | 1 | 2 | 0 | 0 |
| Grn | 17 | 0 | 1 | 0 | 1 | 74 | 0 | 0 | 1 | 7 | 0 | 0 |
| Civ | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Utl | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Wat | 5 | 0 | 0 | 0 | 2 | 6 | 0 | 0 | 86 | 1 | 0 | 0 |
| Agr | 12 | 0 | 1 | 1 | 1 | 23 | 0 | 0 | 1 | 61 | 0 | 0 |
| Vac | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Oth | 2 | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 2 | 84 | 0 | 0 |

`--` denotes no source support in London. The matrix shows strong diagonals for several classes and structured confusion, especially between Mixed Use or Transportation and Residential.

## 4. AETHER and reproduction asymmetry

The phrase “CityRep-trained checkpoint” was imprecise. We intended to refer to an AETHER reproduction generated for the benchmark cities following the original training setting.

AETHER is pretrained using AlphaEarth pixels and Foursquare POI descriptions with AE--AE and AE--POI contrastive objectives. **No CityRep downstream labels, target rasters, splits, validation results, test results, or benchmark metrics are used in training or checkpoint selection.** Training follows a fixed 100-epoch schedule. The frozen embeddings are then evaluated using the same task units, probes, splits, seeds, and stopping rules as the other representations.

We will replace the ambiguous phrase with “the pretrained AETHER checkpoint evaluated in CityRep” and add its complete configuration and provenance.

## 5. Sensitivity to alignment and probe choices

CityRep fixes each alignment operation according to the representation's native spatial support before evaluation and does not select preprocessing using downstream performance.

The additional analyses show stable conclusions:

- mean versus max raster pooling preserves the AETHER--AlphaEarth--TESSERA ordering and gives a complete 11-model ranking correlation of **Spearman \(\rho=.973\)**;
- changing the MLP width from 1024 to 512 or 256 gives ranking correlations of **.966** and **.955**;
- replacing the MLP with a linear probe gives **.834**, while retaining the same three leading models.

Thus, the leading representation-family conclusion is not determined by one pooling rule or probe capacity. Complete results are provided in our response to **Reviewer fa3m, Sections 2 and 3**, and will be added to the appendix.

## 6. Release and reproducibility

We will publicly release all core CityRep assets:

- processed task labels and spatial units for all city-task combinations;
- fixed train, validation, and test split files for all five seeds;
- all model embeddings used in the benchmark;
- model manifests, provenance, licenses, and checksums;
- alignment, training, evaluation, audit, and table-generation code;
- configuration, environment, and schema files;
- Croissant and Responsible AI metadata; and
- complete quickstart and reproduction instructions.

For every task pair, the documentation will report the source version, acquisition date, native resolution, temporal coverage, licensing conditions, and known uncertainty.

#### Official Comment, by Reviewer 3EuT, Aug 03 2026

**comment:** Thank you for the detailed and responsive rebuttal. The additional leave-one-city-out results, clarification of AETHER’s pretraining procedure, alignment-sensitivity analyses, and expanded land-use diagnostics strengthen the paper and address several of my questions. In particular, the LOCO experiment provides useful evidence that pretrained representations preserve some relative spatial structure in unseen cities, while the additional robustness analyses reduce my concern that the main rankings are driven by a single alignment or probe choice.
Nevertheless, I will maintain my score of 3. My main concern remains that the dataset contribution is primarily the integration and harmonization of existing public geospatial products, rather than a substantially novel dataset. The new LOCO evaluation is valuable but limited to four models and evaluates within-city relative structure through standardized targets and correlation; it therefore does not fully establish the broader cross-city generalization capabilities suggested by the urban foundation model motivation. In addition, the land-use analysis documents severe class imbalance and structured errors but does not yet directly quantify label noise or cross-city taxonomy consistency. Finally, several reproducibility assets are described as forthcoming and cannot yet be fully verified.
Overall, I view CityRep as a technically solid, broad, and practically useful benchmarking effort. However, the remaining concerns about dataset novelty, interpretation of cross-city generalization, and label reliability continue to slightly outweigh the reasons for acceptance, so I retain the borderline-reject rating.

##### Official Comment, by Authors, Aug 04 2026

**comment:** Thank you for the thoughtful follow-up. We appreciate the reviewer’s recognition that the added LOCO evaluation, AETHER clarification, robustness analyses, and land-use diagnostics strengthen the paper. We briefly clarify the remaining concerns below. A key motivation of CityRep is that *urban representation learning is transitioning from city-specific models toward broadly pretrained and foundation-style representations, while evaluation remains fragmented* across cities, tasks, spatial units, and model interfaces.

1. **Benchmark novelty.** As urban representation learning moves toward broadly reusable and foundation-style representations, a unified benchmark becomes increasingly important for systematic and fair comparison. CityRep therefore focuses on **benchmark-level novelty rather than collecting entirely new raw geospatial products**, by bringing fragmented cities, tasks, spatial units, model interfaces, and evaluation protocols into a common and reproducible framework.

2. **Scope of LOCO.** The original LOCO evaluation focused on representative pretrained/foundation representations to examine transfer to unseen cities. Most of the remaining baselines were originally designed for city-specific urban representation learning rather than broad cross-city deployment. To directly address the reviewer’s concern about scope, we further **extend the LOCO to all 11 CityRep models**:

| Model | LUC F1 | RDE r | POP r | GDP r | NTL r | PM2.5 r | LST r | Mean rank ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AlphaEarth | .157 | .620 | .515 | .658 | .724 | .197 | .568 | 2.071 |
| TESSERA | .150 | .645 | .560 | .672 | .711 | .200 | .391 | 2.107 |
| AETHER | .073 | .207 | .431 | .469 | .364 | .231 | .245 | 3.821 |
| CaLLiPer | .064 | .170 | .240 | .202 | .182 | .030 | .109 | 5.714 |
| MuseCL | .050 | .074 | .138 | .281 | .242 | .126 | -.067 | 6.339 |
| Urban2Vec | .052 | .008 | .031 | .221 | .306 | .074 | -.027 | 6.714 |
| PE | .038 | .053 | -.048 | -.043 | .045 | .236 | .062 | 7.036 |
| CityFM | .032 | -.152 | -.052 | .136 | .070 | .227 | .046 | 7.473 |
| Space2Vec | .046 | .034 | .040 | .057 | -.036 | .146 | -.091 | 7.679 |
| SatCLIP | .028 | .009 | -.067 | .010 | -.152 | .089 | -.052 | 7.973 |
| Place2Vec | .026 | -.295 | -.136 | -.176 | -.085 | .016 | -.149 | 9.071 |

The expanded evaluation shows that broadly pretrained geospatial representations retain substantially stronger transferable structure in unseen cities, while earlier urban representation models generally transfer less effectively or do not support it. 

3. **Land-use reliability.** The observed class imbalance largely reflects genuine differences in urban functional composition rather than an artifact of CityRep. For cross-city consistency, we harmonize city-specific labels into a shared taxonomy informed by established land-use classification standards, including the **Land-Based Classification Standards (LBCS) and the USGS Anderson classification system [46,47]**. Two researchers independently reviewed the mappings. For labels with disagreement or locally specific terminology, we checked the original planning definitions and resolved them by consensus before task reconstruction. Representative corrections include `BUSINESS 1: Commercial → Industrial` in Singapore, where “Business 1” is an official industrial zoning category; `Primary Activity: Other → Agriculture / Rural` in Mumbai, referring to primary-sector land uses such as fishing, plantation, and dairy; and `Municipal Chowkies: Other → Institutional / Civic`, a local municipal-facility category. Although some uncertainty inevitably remains in harmonizing heterogeneous municipal taxonomies, this does not undermine the benchmark’s primary goal of providing a consistent comparative evaluation framework.

4. **Reproducibility.** We have **already updated the anonymous repository** with the complete revised reproducibility package. All reported experiments can now be reproduced from the released materials.

These additions directly address the conditions identified in the initial review for strengthening the assessment: we extend the LOCO evaluation to all 11 models; strengthen the LUC label-quality analysis through human auditing, confusion matrices, and city-wise label distributions; clarify baseline reproduction asymmetries and demonstrate robustness to alternative alignment and downstream-head choices; and make the revised reproducibility package fully available.

We hope these additions resolve the remaining concerns and clarify CityRep’s intended scope as a unified evaluation benchmark. We would appreciate the reviewer reconsidering the assessment in light of this additional evidence.

## Official Review, by Reviewer QdxA, Jun 25 2026

**title:** Mixed feelings + technical issue

**summary:** This paper introduces a urban-specific benchmark for geospatial models. The subject and implementation are strong. Simple baselines are missing and there are no particular insights. However, I couldn't access the code - this seems to be an issue with the NeurIPS suggested anon github platform. The Appendix needs to be condensed.

**contribution type check:** Yes

**strengths:** The concept and approach are strong, offering a robust and novel unified benchmark for urban representations across modalities, tasks, and cities. The main paper itself is well written.

The dataset fills a hole in the available EO datasets and offers a quality of life improvement to researchers working in this area.

**weaknesses:** There is a lack of discussion about how the resolution of the different data sources, model features, and models are combined. For example, how are features interpolated.

Another question is why isn't a simple baseline (eg UNet on the same channels as SatClip) presented? Very often these are competitive on EO tasks.

Can we have tables of 
- model performance per city, model performance per task, task performance per city (table of figure 3).

Splits. For a headline contribution, the work on splits is superficial and without strong conclusion. I suggest removing the contribution and shortening the appendix accordingly. Section 4.3: Another source of leaks are geographic boundaries between the splits - because adjacent blocks are likely to have similar features, we should avoid boundary transitions between splits as much as possible. Does geographically striping (M3LEO) the blocks produce any decrease in quality, or does the temporal cohesion 

Appendix. I appreciate the size and detail of the appendix, but feel that it is very long and could be better written. I don't know if this length is regularly published by NeurIPS. It is very low signal to noise.

I don't understand what Figure 14 is attempting to show. If the distribution of blocks to data partitions is random, why aren't these distributions constant / what is interesting enough to justify a figure of this size?

The limitations section (A.1) would traditionally be in the main paper - perhaps this would be a good use of the camera-ready-additional-page? Due to the length of the appendix, it was not reviewed at full-depth. 





Git repo:

I have issues with anonymous.4open.science, but recognise it is suggested by NeurIPS. This is not a platform that can host the final dataset. It is also impossible to clone or download the repo, which makes reviewing hard. Today (24.6.26), I found many URL's giving 'The requested file is not found'. Trying to download gives a 404.  For example, these files:
https://anonymous.4open.science/api/repo/CityRep-A2F0/zip
https://anonymous.4open.science/r/CityRep-A2F0/configs/release/task_template.raster.json
https://anonymous.4open.science/r/CityRep-A2F0/scripts/create_croissant_metadata.py
https://anonymous.4open.science/r/CityRep-A2F0/urban_benchmark/align.py
eg, the final tries to read from: https://anonymous.4open.science/api/repo/CityRep-A2F0/file/urban_benchmark/city_sources.py?v=b84b6ceb


Without the code, I can't validate the dataset, and this makes review difficult. Perhaps this can be remedied in the review process without breaking anonymity? I am not sure about the rules for linking to new content.



Typos/presentation:

Many Figures: text too small to read. Should be redesigned so 8-10pt is legible. This means that some text will need to be removed from eg Figure 1.
eqn 1: make it clearer that E is the embedding. Similarly eqn 2/3 and A/g.
174: perhaps 'embedding' rather than 'representation unit'?
(219) "The reproduction 220 pipeline" → what is that?
Figure 2/3/4: text too small to read.
Figure 3: This seems to be a negative result that is hard to interpret. 
Table 2: what are the suite glyphs for?
301/302: paragraph fragment on next page
Appendix: figure text size remains small.
Figure 13 - word 'empty' seems lost. Perhaps label rows and columns, rather than per-grid (fig 14 too). 
Kaggle data: Why was CO2 task excluded? I'm not sure the 'Upload recommendation:' section in README.md was intended to be included?
The Openreview summary suggests that the Croissant metadata has a missing rai:hasSyntheticData field. But I have seen this on another submission, and suspect there is a bug in OpenReview.

**ethical concerns:** No or very minor ethics concerns only

**ethical comments:** na

**reproducibility:** No

**reproducibility comments:** As above, I was unable to access the code, so unable to understand the undocumented data format. Perhaps this can be remedied during review.

**dataset assessment:** No

**dataset comments:** As above, I was unable to access the code, so unable to understand the undocumented data format. Perhaps this can be remedied during review.

**limitations:** The discussion needs moving out of the Appendix. There is no significant introspection about limitations in the Appendix.

**questions:** -- Why do you have a different split partition for each task? How is this possible if the seed is fixed?
-- Is there a stronger conclusion that we can make about the architectures of the

**rating:** 4

**confidence:** 2

**paper formatting concerns:** Text size in figures. Length of Appendix.

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** Given the rebuttal, I have upgraded my score to borderline accept. No super-strong contributions here.

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Response to Reviewer QdxA

We thank the reviewer for recognizing the value of CityRep. We address the questions about alignment, baselines, result presentation, spatial splits, and artifact accessibility below.

## 1. Spatial alignment

We appreciate the request for greater implementation clarity. The submitted manuscript already provides the relevant information in:

- Section 3.1, which formally defines the alignment operator;
- Section 3.2, which describes the alignment rules for raster, region, entity, and coordinate representations; and
- Appendix C.3, which further examines the H3-first aggregation strategy for sparse entity representations.

Also, we will add a concise summary table to Section 3.2:

| Representation | Models | Alignment to task units |
|---|---|---|
| Raster | AETHER, AlphaEarth, TESSERA | Direct lookup for matched grids; mean pooling over cells for coarser areal units; raster sampling at observed coordinates for point tasks |
| Region | Urban2Vec, MuseCL | Containing-region or H3 lookup |
| Entity | CityFM, Place2Vec | Spatial entity aggregation to H3, followed by lookup |
| Coordinate | PE/SphereC, CaLLiPer, Space2Vec, SatCLIP | Query at the observed point, raster-cell centre, or representative coordinate of an areal unit |

Thus, models within a city-task use identical labels, units, and splits; only the operation required by the representation's native support differs. We will add this table and each task's resolution, support, and alignment rule to Section 3.2 and the appendix.

## 2. Simple baselines

CityRep is not an Earth-observation task benchmark, although EO-derived data and representations are included as one component. It evaluates reusable urban representations across raster, coordinate, region, and entity modalities under a shared frozen-embedding protocol.

A U-Net trained end-to-end on raw imagery would instead learn a new imagery-specific and task-specific encoder using downstream supervision. It would therefore answer a different question from CityRep's comparison of reusable representations. SatCLIP is also evaluated through its released coordinate-to-embedding interface rather than as an image-based U-Net.

For matched simple baselines, CityRep includes the non-learned coordinate representation PE/SphereC and evaluates all 11 models using both a linear probe and the shared MLP. We will clarify that end-to-end EO models could form a separate evaluation track but are not directly comparable baselines under the current protocol.

## 3. Requested numerical tables

We add the three requested views below and will attach them to the appendix. All scores first average the five spatial-split seeds.

**Model performance per city.** Each cell is a model's mean rank across the available tasks in that city; lower is better.

| Model | LDN | NYC | SGP | SYD | MUM | NBO | JKT | CPT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AETHER | 1.875 | 2.375 | 2.250 | 1.750 | 2.143 | 2.143 | 2.857 | 2.000 |
| AlphaEarth | 2.750 | 2.750 | 3.500 | 1.625 | 2.143 | 2.286 | 2.714 | 1.714 |
| TESSERA | 3.000 | 3.875 | 4.125 | 2.750 | 2.286 | 2.571 | 2.571 | 2.286 |
| CaLLiPer | 4.500 | 4.125 | 4.000 | 6.750 | 7.000 | 7.000 | 3.429 | 8.000 |
| CityFM | 6.375 | 6.625 | 6.750 | 6.125 | 5.143 | 5.857 | 5.857 | 7.429 |
| MuseCL | 8.625 | 7.625 | 7.125 | 7.125 | 6.714 | 5.857 | 8.000 | 6.286 |
| PE | 7.750 | 8.000 | 7.125 | 5.625 | 7.857 | 5.000 | 7.286 | 6.857 |
| Place2Vec | 6.875 | 7.500 | 7.500 | 7.500 | 7.000 | 8.143 | 7.857 | 6.571 |
| Space2Vec | 6.125 | 5.750 | 5.750 | 9.875 | 8.429 | 8.429 | 7.143 | 9.429 |
| Urban2Vec | 7.375 | 6.875 | 8.000 | 7.625 | 6.571 | 8.143 | 7.857 | 6.571 |
| SatCLIP | 10.750 | 10.500 | 9.875 | 9.250 | 10.714 | 10.571 | 10.429 | 8.857 |

**Model performance per task.** Each cell is the model's mean rank across cities for that task after averaging the five seeds; lower is better. These values preserve cross-city ranking differences and complement rather than duplicate the raw primary metrics in the main table.

| Model | LUC | RDE | POP | AGE | GDP | NTL | PM25 | LST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AETHER | 1.625 | 2.875 | 1.750 | 2.250 | 1.125 | 3.125 | 1.750 | 2.875 |
| AlphaEarth | 1.750 | 2.125 | 1.500 | 5.250 | 2.250 | 1.125 | 4.375 | 2.625 |
| TESSERA | 2.750 | 1.000 | 2.750 | 5.750 | 3.000 | 2.250 | 3.625 | 4.000 |
| CaLLiPer | 5.500 | 7.500 | 6.000 | 2.500 | 6.750 | 5.500 | 5.125 | 4.000 |
| CityFM | 7.000 | 7.250 | 8.250 | 5.750 | 7.250 | 5.875 | 5.125 | 3.500 |
| MuseCL | 7.500 | 4.750 | 5.500 | 10.750 | 5.625 | 6.750 | 9.250 | 9.250 |
| PE | 7.500 | 8.625 | 8.625 | 5.000 | 8.375 | 8.250 | 3.000 | 5.250 |
| Place2Vec | 6.375 | 6.000 | 6.500 | 6.500 | 7.875 | 7.625 | 8.250 | 9.375 |
| Space2Vec | 6.875 | 9.875 | 7.750 | 5.500 | 8.000 | 7.625 | 7.000 | 6.875 |
| Urban2Vec | 8.375 | 5.375 | 6.750 | 8.750 | 5.000 | 7.125 | 8.875 | 9.500 |
| SatCLIP | 10.750 | 10.625 | 10.625 | 8.000 | 10.750 | 10.750 | 9.625 | 8.750 |

**Task performance per city.** Each cell is the primary metric averaged across the 11 models after seed averaging. LUC uses macro F1, AGE uses KL (lower is better), and all other rows use R2 (higher is better). Because each row has one fixed metric, raw values are comparable across cities within that task; values should not be compared across different task rows.

| Task | LDN | NYC | SGP | SYD | MUM | NBO | JKT | CPT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LUC | .252 | .165 | .239 | .202 | .211 | .172 | .197 | .199 |
| RDE | .236 | .399 | .251 | .304 | .297 | .306 | .144 | .366 |
| POP | .338 | .394 | .370 | .258 | .379 | .416 | .322 | .377 |
| AGE | .039 | .037 | .015 | .074 | — | — | — | — |
| GDP | .301 | .496 | .279 | .387 | .339 | .204 | .247 | .352 |
| NTL | .439 | .522 | .017 | .399 | .420 | .426 | .249 | .504 |
| PM25 | .426 | .074 | .376 | .194 | .082 | .257 | .476 | .267 |
| LST | .215 | .227 | .428 | .320 | .370 | .562 | .371 | .217 |

The rank-based values underlying Figure 3 will also be provided as a CSV. AGE uses the four cities with reliable source coverage. City abbreviations are London, New York, Singapore, Sydney, Mumbai, Nairobi, Jakarta, and Cape Town. The tables show task-specific model strengths and task-dependent city difficulty. Figure 3 is not intended to produce a single consistent ordering of cities. Its crossing profiles instead show that no city is uniformly easy or difficult across tasks, supporting evaluation across multiple cities and domains rather than reliance on one city, task, or aggregate score.

## 4. Spatial split contribution

We agree that spatial cross-validation itself is established and will revise the contribution to avoid implying a new splitting method:

> **We adopt a spatially structured evaluation methodology, including spatial-unit alignment and block-based spatial splits, and systematically show that random splits inflate performance and can alter model rankings.**

CityRep’s contribution is therefore the systematic application and analysis of spatial validation across heterogeneous urban representations. For example, random splitting changes CaLLiPer’s mean task rank from 4.750 to 2.000, Space2Vec’s from 7.500 to 4.375, and AETHER’s from 1.750 to 3.625.

A fixed seed does not imply identical partitions across tasks because each task has its own native spatial units, valid extent, resolution, and missing-data mask. The candidate blocks therefore differ across tasks. Within each city-task pair, however, all models use exactly the same pre-generated split files for every seed.

We acknowledge that adjacent blocks may still share boundaries. The current protocol reduces sample-level spatial interleaving but is not claimed to eliminate all spatial dependence. Striped, buffered, and distance-constrained splits represent useful complementary stress tests, which we will note as a limitation and future extension.

## 5. Appendix, Figure 14, and limitations

The appendix intentionally provides detailed source, processing, and reproduction information to support transparent interpretation and full replication of the benchmark. Such detailed supplementary documentation is common for NeurIPS benchmark and dataset papers, and the current appendix already includes a table of contents to help readers navigate the material selectively. We will nevertheless enlarge figure text and move the most important limitations into the main paper.

We will retain Figure 14 because it audits the spatial distribution and repeated selection frequency of held-out blocks across the five seeds. We will revise the caption, label rows and columns more clearly, enlarge the text, and reduce the figure size so that its purpose is immediately apparent.

## 6. Code access and reproducibility

We apologize that the NeurIPS-recommended anonymous host returned 404 errors. We will provide a venue-compliant self-contained archive, verify all links from a clean environment, and include a concise quickstart with the data schema and exact reproduction commands. The final release will be hosted on stable public repositories.

## 7. Presentation and metadata

We will enlarge and simplify Figures 1--4 and the appendix figures; define `E` as the embedding and define `A` and `g` beside first use; repair the reproduction-pipeline fragment; explain the Table 2 suite glyphs; and correct the Figure 13/14 labels and page-break fragment. CO2 is not part of the submitted eight-task benchmark and was not selectively omitted from Kaggle; any remaining mention is stale and will be removed.

#### Official Comment, by Reviewer QdxA, Jul 31 2026

**comment:** Many thanks for the detailed reply - I appreciate the time taken to write this.

Given the consensus between the reviewers, I won't be changing my score.

##### Official Comment, by Authors, Aug 04 2026

**comment:** Thank you very much for the quick response and for considering our rebuttal.

We appreciate your recognition of CityRep as a strong and novel unified benchmark. At its core, CityRep addresses an increasingly important gap as urban representation learning moves toward foundation models: the lack of a systematic and reliable framework for comparing heterogeneous representations across cities, tasks, modalities, and spatial settings. 

We acknowledge that some aspects of this contribution were not sufficiently clear in the original submission, but believe the additional experiments and clarifications in the rebuttal have substantially resolved these concerns. We are also encouraged that Reviewer `fa3m`, after considering the rebuttal, found the main concerns addressed and revised the assessment accordingly. We have also provided additional evidence addressing the remaining concerns raised by the other reviewer and are awaiting further discussion.

We would greatly appreciate your reconsideration of the assessment given the evidence and discussion during the rebuttal. Thank you again for your time and consideration.

## Official Review, by Reviewer fa3m, Jul 05 2026

**title:** review

**summary:** This paper proposes CityRep, a unified benchmark for evaluating urban representation learning models across data modalities, downstream tasks, and cities. It consists of a an alignment step that maps different types of representations -- raster embeddings, region/H3-cell embeddings, POI based embeddings, and coordinate encoders -- onto each task's "task units". Next, it includes a spatial 10x10 block splits, where whole blocks (rather than individual samples) are assigned to train, validation, and test sets. The benchmark includes eight tasks (land-use classification, road density, population, age distribution, GDP, nighttime lights, PM2.5, and land surface temperature) across eight cities (London, New York, Singapore, Sydney, Mumbai, Nairobi, Jakarta, Cape Town).

The paper includes experiments with eleven models: coordinate encoders (PE/SphereC, Space2Vec, SatCLIP, CaLLiPer), POI/map/region-based models (Place2Vec, CityFM, Urban2Vec, MuseCL), and large pretrained remote-sensing embeddings (TESSERA, AlphaEarth, AETHER). In every experiments each model's aligned features are fed to an MLP head with fixed hyperparameters. The results are aggregated as cross-city means, cross-city standard deviations, and mean city ranks.  The results show that large-scale pretrained remote-sensing representations achieve the strongest overall transfer (AETHER best at mean city rank 2.17, followed by AlphaEarth at 2.63 and TESSERA at 3.14), though specialized or simple models remain competitive on particular tasks (CityFM on land surface temperature, CaLLiPer on age distribution, and the location-only PE baseline on the spatially smooth PM2.5 task). The results further show that random splits consistently inflate apparent performance. Finally, the results show that performance varies substantially across both cities and tasks, with no city consistently easy or difficult, supporting the paper's argument that single-city, single-task evaluations give an incomplete and potentially misleading picture of urban representation quality.

**contribution type check:** Yes

**strengths:** - Dealing with spatial leakage is a difficulty in evaluating geospatial machine learning and this paper correctly builds on the spatial cross-validation literature. No prior benchmark datasets combines different urban representation types across multiple cities with spatial splits. This will allow for more fair benchmarking of methods.
- The benchmark tries to compare raster models, coordinate encoders, H3/region models, and POI/entity models under one interface. That is hard to do cleanly, and the paper gives a clear conceptual framework for doing it.
- The paper includes useful diagnostic ablations, e.g., the H3-first aggregation coverage analysis (Tables 6-7) explaining why the alignment choice matters, not just that it helps.

**weaknesses:** - The formal notation introduced in the paper is "mathyness". E.g. nearly all of the notation defined in Sections 3.1 and 3.3 is unused elsewhere: the alignment operator A(.) never appears after Section 3.1 (Section 3.2 describes alignment entirely in prose), Equations 4 through 6 formalize what could be written in a sentence, and n_{c,t} is defined only implicitly through set-builder notation. Section 3.1's actual content -- that computing a city representation is decoupled from aligning it to downstream task units -- could be stated directly.
- The alignment module includes unvalidated design decisions. The paper states that finer representation units are "aggregated" within the task unit, but the pooling method is never specified at the protocol level (mean aggregation seems to be used according to the per-model entries of Table 5) and is never ablated, even though recent work (e.g., geopool, https://github.com/isaaccorley/geopool) shows that model orderings can change with pooling strategy. In addition, some models are aggregated while others are point-sampled at task-unit centers for the same task, an inconsistency that is itself unvalidated.
- The MLP methodology is under-specified in ways that could plausibly affect the results too. Appendix C.5 gives the hidden dimension (1024), batch size, learning rate, and early stopping, but not the number of layers, activation, optimizer, or weight decay. While regression targets are standardized, nothing is said about normalization of the input embeddings. Since representation dimensionality ranges from 64 (AlphaEarth) to 2560 (CityFM), a single fixed architecture and learning rate is not obviously fair across models, and no evidence beyond the linear-probe appendix is given that conclusions are robust to these choices.
- No statistical significance testing supports the model rankings. Because all models are evaluated on the same city-task-seed cells, the comparisons are fully paired, and the appropriate analysis would be a paired test. Currently, the ordering of closely ranked models (e.g. AETHER at mean city rank 2.17 vs. AlphaEarth at 2.63) cannot be distinguished from noise. Reporting only the cross-city standard deviation mixes up the differences in city difficulty with uncertainty of the comparison. That said, currently the cross city standard deviations are huge relative to differences between approaches.

**ethical concerns:** No or very minor ethics concerns only

**reproducibility:** Partly

**reproducibility comments:** I was not able to download the code to run as attempting to download the zip from https://anonymous.4open.science/api/repo/CityRep-A2F0/zip gives "ERR_INVALID_RESPONSE". I am able to see that the code exists and download the dataset.

**dataset assessment:** Yes

**limitations:** Limitations are given in the appendix only.

**questions:** Please double check how each model is coded. Urban2Vec is coded PRS in Table 2 but its described inputs are street-view and POI only. MuseCL seems to also take street-view inputs.

**rating:** 5

**confidence:** 3

**paper formatting concerns:** None

**LLM Policy:** Yes

**code of conduct acknowledgement:** Yes

**responsible reviewing acknowledgement:** Yes

**final justification:** The authors provided substantial rebuttal to my comments, and I think their proposed changes will improve the paper to the level of acceptance (conditioned on them implementing these changes in the manuscript).

### Rebuttal, by Authors, Jul 27 2026

**rebuttal:** # Response to Reviewer fa3m

We thank the reviewer for the careful assessment and for recognizing the value of CityRep's spatial cross-validation design, broad coverage, and unified evaluation interface. We address the methodological questions below.

## 1. Formalization and implementation details

We agree that the connection between the notation and implementation should be clearer. The formalization is needed to distinguish the model-native embedding support `E_m`, downstream task units `U(c,t)`, and the alignment operator `A(E_m, U(c,t))`. These objects are essential because raster, region, entity, and coordinate representations cannot be evaluated on common task units without explicit spatial alignment.

We will revise Sections 3.1--3.3 to:

- define `E_m`, `A`, `U(c,t)`, and the downstream head `g_theta` explicitly;
- instantiate `A` for raster aggregation, region/H3 lookup, entity aggregation, and coordinate querying in Section 3.2;
- connect the split notation directly to the implemented 10 × 10 spatial blocks, train/validation/test assignment, five seeds, and shared splits; and
- replace equations that only express standard averaging with concise prose.

We will also add the complete downstream-head and optimization settings. This retains the notation necessary to specify a representation-agnostic benchmark while removing notation that does not improve clarity.

## 2. Spatial aggregation, pooling, and sampling

Thank you for sharing the paper [Corley et al. (2026)](https://arxiv.org/abs/2603.02080), which shows that pooling may affect downstream comparisons while also treating mean pooling as an efficient, low-cost baseline. This supports CityRep’s default choice, and we will cite this paper: mean pooling preserves embedding dimensionality and enables a fair dimension-matched comparison. We nevertheless compare it with the equally dimension-preserving max alternative as a robustness check. We exposed pooling as a pipeline parameter, reran every affected row for AETHER, AlphaEarth, and TESSERA with identical task units, splits, heads, and five seeds, and then recomputed the complete 11-model leaderboard.

| Affected model | Mean-pooling mean task rank | Max-pooling mean task rank | Overall position |
|---|---:|---:|---:|
| AETHER | 1.750 | 1.875 | 1 → 1 |
| AlphaEarth | 2.125 | 2.125 | 2 → 2 |
| TESSERA | 3.125 | 4.000 | 3 → 3 |

Mean task rank is computed against all 11 models after city- and seed-level aggregation within each task; lower is better. Across the complete 11-model aggregate rankings, **Spearman rho = 0.973**. The top model and the top-3 ordering and top-5 set are unchanged. Thus, pooling affects absolute performance and some local or middle-table comparisons but does not determine the principal leaderboard conclusion. We will add the complete city-, task-, and model-level ablation to the appendix and state the default pooling rule explicitly in the main protocol.

As for the sampling strategy, aggregation and point querying are not freely interchangeable. CityRep aligns each model according to its native spatial support, rather than choosing operations based on benchmark performance. Coordinate encoders are coordinate-to-vector functions in their original methods and require a query coordinate; they do not expose stored within-unit elements over which pooling is naturally defined. For areal task units, centroid querying of coordinate encoders is an explicit approximation. Raster representations provide a dense spatial field and support areal aggregation.

## 3. Downstream-head fairness

We agree that the original description was under-specified. The main probe is

$$
\operatorname{Linear}(d_m,1024)\rightarrow\operatorname{ReLU}\rightarrow
\operatorname{Linear}(1024,d_{\mathrm{out}}).
$$

It uses Adam with learning rate 1e-3, weight decay 0, batch size 512, at most 100 epochs, and validation-loss early stopping with patience 10. Inputs are row-wise L2-normalized, with no feature-wise z-standardization. All models use identical task units, splits, seeds, optimization settings, and stopping rules.

We additionally evaluated matched MLP widths of 512 and 256, together with the existing linear probe. Each setting covers all 11 models, eight cities, eight submitted tasks, and five seeds.

| Model | MLP-1024 | MLP-512 | MLP-256 | Linear |
|---|---:|---:|---:|---:|
| AETHER | 1.750 | 1.875 | 1.750 | 1.625 |
| AlphaEarth | 2.125 | 1.875 | 2.125 | 2.500 |
| TESSERA | 3.125 | 3.250 | 2.875 | 2.625 |
| CaLLiPer | 4.750 | 4.875 | 4.750 | 4.625 |
| CityFM | 6.125 | 5.750 | 6.250 | 7.875 |
| MuseCL | 7.125 | 7.625 | 7.500 | 6.000 |
| PE | 7.250 | 6.875 | 7.000 | 6.750 |
| Place2Vec | 7.375 | 6.875 | 6.750 | 7.500 |
| Space2Vec | 7.500 | 8.250 | 8.000 | 7.500 |
| Urban2Vec | 7.875 | 8.250 | 7.875 | 7.375 |
| SatCLIP | 10.375 | 10.250 | 10.375 | 11.000 |

These values are mean task ranks; lower is better. Spearman correlation is computed between the complete 11-model mean-task-rank vectors under MLP-1024 and each alternative probe: **rho = 0.966 for MLP-512**, **rho = 0.955 for MLP-256**, and **rho = 0.834 for the linear probe**. The leading three models are unchanged under every head, and the top-five set is unchanged across the MLP widths. We will therefore clarify that the principal model-family conclusion is robust to probe capacity, while small differences between adjacent middle-ranked models should not be over-interpreted.

## 4. Variability and interpretation of rankings

We clarify that every model is evaluated on the same five spatial-split seeds. The cross-city standard deviation reported in the main table characterizes geographic heterogeneity rather than variation across random partitions. To assess the latter directly, we independently reconstructed the complete 11-model leaderboard for each seed using the same hierarchical aggregation as the main benchmark. **Kendall’s W = 0.948** measures overall concordance among all five seed-wise rankings, while **mean pairwise Spearman rho = 0.935** is the average correlation across the ten seed-pair comparisons. The top-five ordering---AETHER, AlphaEarth, TESSERA, CaLLiPer, and CityFM---is identical under all five seeds.

| Model | Seed 0 | Seed 7 | Seed 24 | Seed 42 | Seed 100 | Position |
|---|---:|---:|---:|---:|---:|---:|
| AETHER | 2.516 | 2.344 | 2.594 | 2.172 | 2.344 | 1/1/1/1/1 |
| AlphaEarth | 2.625 | 2.891 | 2.781 | 2.813 | 2.781 | 2/2/2/2/2 |
| TESSERA | 3.438 | 3.141 | 3.172 | 3.219 | 3.141 | 3/3/3/3/3 |
| CaLLiPer | 5.531 | 5.469 | 5.453 | 5.484 | 5.422 | 4/4/4/4/4 |
| CityFM | 5.875 | 6.570 | 6.188 | 6.531 | 5.898 | 5/5/5/5/5 |
| PE | 7.188 | 7.055 | 6.734 | 6.828 | 6.523 | 7.5/6/6/6/6 |
| MuseCL | 7.125 | 7.125 | 7.719 | 7.125 | 7.523 | 6/8/10/7/8 |
| Place2Vec | 7.188 | 7.234 | 7.250 | 7.609 | 7.617 | 7.5/9/8/10/9 |
| Space2Vec | 7.594 | 7.469 | 7.188 | 7.156 | 7.313 | 10/10/7/8/7 |
| Urban2Vec | 7.359 | 7.109 | 7.563 | 7.453 | 8.008 | 9/7/9/9/10 |
| SatCLIP | 9.563 | 9.594 | 9.359 | 9.609 | 9.430 | 11/11/11/11/11 |

The seed columns report overall mean city rank (lower is better); the final column reports the corresponding leaderboard position under each seed; 7.5 denotes a tie.

To separate partition uncertainty from geographic heterogeneity, we also reproduce the main performance table with cross-seed SD:

| Model | LUC F1 | RDE R2 | POP R2 | AGE KL | GDP R2 | NTL R2 | PM2.5 R2 | LST R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AETHER | .343 ± .008 | .566 ± .007 | .694 ± .018 | .037 ± .001 | .750 ± .066 | .537 ± .057 | .568 ± .064 | .500 ± .052 |
| AlphaEarth | .346 ± .004 | .601 ± .008 | .695 ± .023 | .039 ± .001 | .612 ± .047 | .650 ± .036 | .390 ± .122 | .509 ± .061 |
| TESSERA | .322 ± .006 | .631 ± .007 | .675 ± .022 | .040 ± .001 | .581 ± .053 | .595 ± .035 | .396 ± .155 | .465 ± .050 |
| CaLLiPer | .189 ± .011 | .161 ± .015 | .298 ± .039 | .038 ± .003 | .263 ± .042 | .364 ± .057 | .328 ± .084 | .440 ± .050 |
| CityFM | .165 ± .015 | .187 ± .015 | .228 ± .045 | .041 ± .003 | .199 ± .038 | .369 ± .091 | .348 ± .086 | .496 ± .085 |
| PE | .149 ± .019 | .144 ± .022 | .176 ± .043 | .040 ± .002 | .132 ± .044 | .237 ± .112 | .492 ± .074 | .378 ± .049 |
| MuseCL | .153 ± .007 | .244 ± .014 | .306 ± .031 | .046 ± .002 | .338 ± .057 | .336 ± .048 | .039 ± .038 | .159 ± .077 |
| Place2Vec | .168 ± .005 | .217 ± .010 | .288 ± .018 | .043 ± .002 | .191 ± .051 | .303 ± .064 | .063 ± .054 | .138 ± .038 |
| Space2Vec | .166 ± .014 | .118 ± .016 | .218 ± .031 | .041 ± .001 | .205 ± .042 | .305 ± .033 | .236 ± .093 | .320 ± .026 |
| Urban2Vec | .143 ± .007 | .227 ± .012 | .278 ± .034 | .044 ± .002 | .316 ± .048 | .319 ± .060 | .068 ± .047 | .137 ± .075 |
| SatCLIP | .107 ± .005 | .072 ± .021 | .067 ± .049 | .043 ± .003 | -.003 ± .022 | .076 ± .042 | .032 ± .086 | .184 ± .061 |

Each cell reports mean ± sample SD across five seed-specific task scores. For each seed, the task score is first averaged across cities; the SD therefore reflects sensitivity to the spatial partition rather than cross-city variation. Higher is better except for AGE KL; AGE follows the four-city coverage of the submitted main table; the other tasks use all eight cities.

CityRep is not intended to prove that one model is universally superior: task-specific strengths are expected, and a central finding is that performance varies across tasks and cities. The overall ranking is a compact summary, not an absolute conclusion. Its seed stability shows that the summary is not driven by a particular spatial partition, while middle-ranked models may exchange positions. We will distinguish seed stability from cross-city heterogeneity and avoid over-interpreting adjacent ranks.

#### Official Comment, by Reviewer fa3m, Aug 03 2026

**title:** thanks

**comment:** Thanks for the detailed rebuttal. This addresses most of my concerns and I'm happy to raise my score to accept. My remaining concern is that this, along with the concerns raised by the other reviewers and the correspondingly detailed rebuttals, is a rather substantial change to the original submission. A conditional (on the changes being implemented) accept optional would be great here -- will update my score and leave it to the ACs.

##### Official Comment, by Authors, Aug 04 2026

**comment:** Thank you very much for carefully considering our rebuttal and the additional evidence. We greatly appreciate your constructive feedback throughout the review process and are glad that the additional analyses addressed your concerns. We will incorporate these clarifications and analyses into the final revision.

## Official Comment, by Authors, Jul 30 2026

**comment:** ## Overall Response

We thank the reviewers and Area Chair for their constructive feedback. We appreciate Reviewer QdxA for describing CityRep as a robust and novel benchmark with a strong concept and implementation, and Reviewers 3EuT and fa3m for recognizing its broad coverage, evaluation of heterogeneous representations, and spatial-validation design.

As urban foundation models begin to emerge, existing studies remain limited in scope and fragmented across cities, tasks, spatial units, and access mechanisms. This heterogeneity makes a broad but unified evaluation design necessary rather than incidental. CityRep therefore provides a first systematic and comparatively fair framework for evaluating established baselines and emerging foundation embeddings using common task units, shared splits, and consistent protocols.

During the rebuttal, we mainly strengthened the following aspects:

1. **Statistical reliability and uncertainty.** We report a table of **cross-seed standard deviations** and seed-wise ranking stability. The rankings across the five seeds show high concordance **(Kendall’s W = 0.948)** and the same top-five ordering across all seeds, confirming that the conclusions are not driven by a particular spatial partition.

2. **Robustness to evaluation design choices.** We clarify how each model is aligned according to its native spatial support and released interface. We also test alternative raster pooling and downstream heads. Rankings remain highly correlated for mean versus max pooling (**Spearman ρ = 0.973**) and across MLP widths (**ρ = 0.955–0.966**), while the leading three models remain unchanged under every tested head.

3. **Cross-city generalization.** We add leave-one-city-out experiments on seven tasks using linear and MLP probes without target-city tuning. Pretrained representations preserve substantially more unseen-city spatial structure than the PE baseline, providing a complementary assessment of cross-city transfer.

4. **Scope and interpretation.** We more clearly distinguish CityRep’s contribution of benchmark integration and broad standardized evaluation from new dataset collection or the invention of spatial validation itself. We also distinguish the main intra-city spatial generalization setting from the newly added cross-city transfer analysis and remove ambiguous claims throughout the manuscript.

5. **Experimental and implementation details.** We add land-use label audits and confusion analyses, city-wise and task-wise result tables, complete downstream-head and optimization settings, and further reproducibility documentation.

6. **Other concerns.** We address artifact accessibility, released assets, figure readability, notation, limitations, metadata, and appendix organization.

Overall, the rebuttal provides further evidence and clarification regarding the reliability, robustness, and intended scope of CityRep. The new analyses directly address the principal methodological concerns, and we will incorporate these analyses, clarifications, and presentation improvements into the final version. As urban foundation models continue to emerge, we believe CityRep provides a shared reference for making future progress more comparable, reproducible, and cumulative.
