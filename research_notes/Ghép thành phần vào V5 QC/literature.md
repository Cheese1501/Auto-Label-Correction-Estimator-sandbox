# Literature bearing on four additions to ALCE V5-QC (safety constraint, cost-table re-check, crowding bias, TTA/multi-scale missing-object features)

Method note: arxiv.org, ar5iv and typeset.io could not be fetched from this session (DNS blocked). Every claim below comes from web-search result snippets of the primary page (CVF open access, PMLR, ICLR proceedings, NeurIPS proceedings, author pages, arXiv abstract pages as indexed by search). Nothing was read in full text. Numbers are quoted only where a snippet stated them; treat them as "confirmed via snippet", not checked against the PDF.

## 1. Risk control with guarantees: how to combine a pedestrian-miss safety constraint with the 5% residual-error constraint, and sample sizes for rare events

### Takeaway
Learn-then-Test (LTT) directly supports controlling several risks at once with one finite-sample guarantee: the null for each candidate parameter is "at least one risk exceeds its level", and a family-wise-error procedure picks parameters. Conformal risk control (CRC) covers only one monotone expected loss and gives only an expectation guarantee, which the literature says is weak for rare defect types. So the pedestrian constraint should be either (a) a fixed, pre-registered hard filter (no calibration needed, no guarantee claimed), or (b) a second risk inside the same LTT/Bonferroni test, with honest reporting of how wide the bound is given few pedestrian-miss events.

### Cited Findings
- LTT (Angelopoulos, Bates, Candès, Jordan, Lei; arXiv 2110.01052, preprint; presented at ICML 2022 per an ICML virtual page, venue status should be double-checked) reframes calibration as multiple hypothesis testing: each candidate λ gets the null "risk(λ) > α", p-values come from concentration inequalities, and an FWER-controlling procedure returns the set of λ that control risk; guarantees are finite-sample and distribution-free and need no refitting. — [arXiv 2110.01052](https://arxiv.org/abs/2110.01052v4); [ICML 2022 page](https://icml.cc/virtual/2022/19229)
- LTT explicitly extends to m risks R1…Rm at levels α1…αm simultaneously with a multi-dimensional Λ; the null is that at least one risk exceeds its level. Worked examples include IoU control in instance segmentation and joint control of outlier-detection type-1 error and set coverage. It also handles non-monotone risks, which earlier UCB calibration could not. — [arXiv 2110.01052 (snippet)](https://arxiv.org/pdf/2110.01052)
- Conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster; ICLR 2024, spotlight) controls the expected value of a monotone, bounded, right-continuous loss; the bound is tight up to 2B/(n+1); without monotonicity the method does not control risk (fixes: loss monotonization, or risk monotonization with only asymptotic guarantees). — [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html); [arXiv 2208.02814](https://arxiv.org/abs/2208.02814)
- A recent preprint on Mondrian CRC notes that CRC "only guarantees that the expected value of the risk at the test point will be lower than α"; rare defects "might never be covered ... while still satisfying the risk constraints", and per-defect class-specific thresholds become uninformative when classes are rare. (Preprint, snippet only.) — [arXiv 2610.35035](https://arxiv.org/pdf/2610.35035)
- MultiRisk (Joshi, Sun, Hassani, Dobriban; preprint 2025/26) targets several distinct risk constraints with user-defined priorities via iterative score thresholding; it describes LTT/Pareto Testing as handling multiple constraints through a multiple-testing correction. (Preprint, snippet only.) — [arXiv 2512.24587](https://arxiv.org/pdf/2512.24587)
- Bonferroni is the baseline correction for FWER in conformal settings (Vovk 2013, as summarised in a theory monograph); Max-Rank claims tighter FWER control than Bonferroni via copula arguments. (Snippets.) — [Theoretical Foundations of Conformal Prediction](https://arxiv.org/pdf/2411.11824); [Max-Rank](https://arxiv.org/html/2311.10900v4)
- Selective classification with guaranteed risk (SGR; Geifman & El-Yaniv, NIPS 2017): given risk r* and confidence δ, binary-searches a threshold so the selective test error is ≤ r* with probability ≥ 1−δ; reported 2% top-5 ImageNet error guaranteed with probability 99.9% at almost 60% coverage. This is a single-risk, high-probability (not expectation) guarantee. — [NeurIPS 2017 paper](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf); [arXiv 1705.08500](https://arxiv.org/abs/1705.08500)

### Inferences
- ALCE's current μ-calibration of "expected residual error ≤ 5%" is a CRC-type (expectation) guarantee only if residual error is monotone in μ; if it is not, LTT with a fixed-sequence or Bonferroni scan over the μ grid is the principled replacement. This should be checked before adding a second constraint.
- Two defensible designs for the pedestrian constraint:
  1. Hard filter with a pre-fixed threshold (like the existing `p_critical_miss > 0.10 → block ACCEPT` rule, not tuned). No statistical guarantee is claimed for pedestrian misses; it is a design rule. Simple and immune to calibration-set overfitting. Should be reported as such, with the empirical pedestrian-miss rate among light-review plans on the calibration split.
  2. Joint LTT over (μ, τ_ped) with risks R1 = residual error (α1 = 5%) and R2 = rate of light-review images that contain a missed pedestrian/rider (α2 chosen in advance), using Bonferroni (α split δ/2 each) or the LTT joint null. This gives a real guarantee but the R2 bound will be wide.
- Rare-event arithmetic (standard binomial, not from a fetched source): with zero observed events in n trials the one-sided 95% Clopper-Pearson upper bound is about 3/n ("rule of three"). To certify a pedestrian-miss rate ≤ 1% among light-review images needs on the order of 300 light-review calibration images containing a pedestrian with no misses, and more if some misses occur; at ≤ 0.1% about 3,000. Report n_eff (calibration images that actually contain a pedestrian and were routed to light review), not the full calibration size.
- A hard filter on predicted p_miss is not itself a guarantee: if p_miss is miscalibrated, the filter can pass images with real misses. Pair it with a reported calibration curve of p_miss (reliability diagram on calibration split).

### Gaps
- Could not read LTT's p-value details (Hoeffding-Bentkus vs exact binomial for binary losses) or its power discussion; full text blocked.
- Found no paper that gives explicit sample-size guidance for multi-risk LTT with one rare-event risk; MultiRisk may, but only snippets were available.

## 2. Human-AI annotation routing and learning-to-defer: cost-model misspecification and sensitivity

### Takeaway
The annotation-workflow literature builds routing on explicit time models (seconds per verification vs per drawn box), and those per-operation times differ several-fold across papers and setups. Settles et al. showed real costs vary across instances and annotators and are not known in advance. This supports addition (2), re-running the decision under a second, literature-based time table. But the literature found does not offer a standard sensitivity protocol; the team must define it.

### Cited Findings
- Russakovsky, Li, Fei-Fei, "Best of Both Worlds" (CVPR 2015): integrates multiple vision models and multiple types of human input in a Markov Decision Process for object annotation; validated on ILSVRC2014 detection. — [CVF open access](https://openaccess.thecvf.com/content_cvpr_2015/html/Russakovsky_Best_of_Both_2015_CVPR_paper.html)
- Konyushkova, Uijlings, Lampert, Ferrari, "Learning Intelligent Dialogs for Bounding Box Annotation" (CVPR 2018): agent chooses between verifying a detector box and drawing manually to minimise time; one agent predicts the probability a box is accepted, another uses RL; learned dialogs beat drawing-only, verification-only, and "any fixed combination of verification and drawing in most scenarios". — [CVF open access](https://openaccess.thecvf.com/content_cvpr_2018/html/Konyushkova_Learning_Intelligent_Dialogs_CVPR_2018_paper.html)
- Per-operation times vary by source: extreme clicking is 7 s per box, "5x faster than the traditional way" (Papadopoulos et al., ICCV 2017); a later paper quotes 7.2 s vs 34.5 s; Google's page cites 35 s per ILSVRC box; Open Images V4 reports 7.4 s per box vs a 42 s median for ILSVRC. — [ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Papadopoulos_Extreme_Clicking_for_ICCV_2017_paper.html); [Google Research](https://research.google/pubs/extreme-clicking-for-efficient-object-annotation/); [Open Images V4](https://arxiv.org/pdf/1811.00982); [DEXTR (secondary quote)](https://arxiv.org/pdf/1711.09081)
- Papadopoulos et al. (CVPR 2016): verification is much quicker than drawing; their verification-only scheme cut total annotation time 6x–9x; cites 42 s per box for ILSVRC crowdsourcing. — [CVF open access](https://openaccess.thecvf.com/content_cvpr_2016/html/Papadopoulos_We_Dont_Need_CVPR_2016_paper.html)
- Settles, Craven, Friedland, "Active Learning with Real Annotation Costs" (NIPS 2008 Workshop on Cost-Sensitive Learning): measured real annotation times in four domains because benchmarks lacked per-instance costs; costs are "not known in advance". A follow-up (Tomanek et al., 2009) summarises that the study examined effects of domain, annotator, jitter and example order on cost, and that the cost estimator was trained on one annotator, so transfer to new annotators needs further work. (Snippets only; full text blocked.) — [Academia.edu copy](https://www.academia.edu/111147939/Active_Learning_with_Real_Annotation_Costs); [W09-1903](https://preview.aclanthology.org/fix_video/W09-1903.pdf)
- Learning to defer (Mozannar & Sontag, ICML 2020, PMLR 119:7076–7087): convex consistent surrogate for jointly learning classifier and rejector, "motivated by a reduction to cost sensitive learning". — [PMLR](https://proceedings.mlr.press/v119/mozannar20b.html)

### Inferences
- Since published per-box times span roughly 7 s to 42 s depending on interface and crowd vs expert, any single seconds table is an assumption. Re-evaluating the locked V5-QC decision under the second table (without re-tuning) is the honest test: report (a) the change in total simulated workload, (b) the fraction of images whose chosen plan changes, (c) whether the quality constraint still holds (it should, since residual error does not depend on seconds, but μ trades W against R so the plan mix can shift).
- Two variants should be kept distinct: "same locked μ, new seconds" (robustness of the deployed decision) and "re-calibrated μ on calibration split, new seconds" (what you would deploy if the other table were true). Only the first says anything about misspecification of the deployed system.
- Konyushkova's finding that the best strategy depends on detector strength and that fixed mixes lose "in most scenarios" implies plan rankings can flip when the cost ratio verification:drawing moves; expect plan-mix changes mostly near decision boundaries.
- Since no human is used, the literature tables are the only external anchor; Settles et al.'s annotator-variance point means even a "correct" table has spread, so a grid (like the existing `relabel_seconds_grid`) is better than two point tables.

### Gaps
- Could not extract the exact time model or any time-parameter sensitivity experiments from Konyushkova et al. (full text blocked).
- Found no paper that prescribes a formal robustness procedure for routing under cost-table misspecification in annotation; distributionally robust or minimax-regret formulations would be the place to look next.

## 3. Safety-weighted evaluation in driving perception: justification for a hard pedestrian constraint

### Takeaway
Planner-centric evaluation (PKL) shows that uniform-weight detection metrics mis-rank errors that matter for driving, and that humans agree with the context-weighted metric; this supports weighting pedestrian/rider misses separately. It does not by itself justify a hard (infinite-cost) constraint; that is a design choice that should be stated as such.

### Cited Findings
- Philion, Kar, Fidler, "Learning to Evaluate Perception Models Using Planner-Centric Metrics" (CVPR 2020): proposes PKL, which measures the effect of detections on a learned planner's trajectory distribution; NDS penalises false negatives equally regardless of context, while PKL penalises misses more when the object is near the ego vehicle or fast; in a human study on scenes where the metrics disagree, participants sided with PKL in 79% of cases. — [CVF open access](https://openaccess.thecvf.com/content_CVPR_2020/html/Philion_Learning_to_Evaluate_Perception_Models_Using_Planner-Centric_Metrics_CVPR_2020_paper.html); [NVIDIA project page](https://research.nvidia.com/labs/toronto-ai/publication/2020_cvpr_detection)

### Inferences
- PKL argues for context-dependent miss costs (distance, speed), not class-only costs. ALCE's `critical_miss` definition (pedestrian/rider ≥ 16×16 px) uses size as a proxy for proximity, which is in the same spirit; this is worth stating explicitly when citing PKL.
- A hard constraint is justified on policy grounds (a missed pedestrian in training labels can propagate to a deployed detector), not on a derived cost; present it as a pre-registered rule and report the cost of enforcing it (extra simulated seconds, images moved out of light review).
- BDD100K is 2D images without ego distance/speed, so PKL cannot be computed directly; cite it as motivation only.

### Gaps
- Did not find a paper that quantifies pedestrian-specific miss costs for label-quality (training data) rather than deployed-detector evaluation.

## 4. TTA and multi-scale inference as missing-object signals

### Takeaway
Most label-free detector uncertainty / AutoEval work targets false positives or dataset-level performance, not per-image false negatives. There is some, mostly preprint, evidence that disagreement across augmented or perturbed runs flags misses. So adding flip-TTA or 1280 px re-runs as missing-object features is plausible but not established; it needs the same paired OOF test already used for B8, with the bar that it predicts missing-object regions/counts beyond existing features.

### Cited Findings
- MetaDetect (Schubert, Kahl, Rottmann; arXiv 2010.01695, later in a Springer volume): post-processing meta-classifier/regressor on hand-crafted box-level uncertainty metrics, with linear models, shallow nets and gradient boosting; tasks are TP vs FP (IoU ≥ 0.5) and IoU regression; reports AUROC up to 99.93% and R² up to 91.78% on KITTI/VOC/COCO with YOLOv3 and Faster R-CNN. It scores predicted boxes, so it addresses false positives / localisation, not missed objects. — [arXiv 2010.01695](https://arxiv.org/abs/2010.01695v2); [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-031-01233-4_9)
- PCR (Yoo, Kwon, Hwang, Lee; ICCV 2025): label-free performance estimation from agreement between pre- and post-NMS boxes (consistency) and confidence of kept boxes (reliability); more accurate than prior AutoEval methods on a corruption-based meta-dataset. It estimates dataset-level detection performance, not per-image misses, and relies on pre-NMS candidates. — [CVF open access](https://openaccess.thecvf.com/content/ICCV2025/html/Yoo_Automated_Model_Evaluation_for_Object_Detection_via_Prediction_Consistency_and_ICCV_2025_paper.html)
- ObjectTransforms (preprint, arXiv 2510.16118): object-level perturbations at inference; variance of detection scores used as uncertainty to filter false positives and recover false negatives on YOLOv8/NuImages; describes image-level TTA as a limited form of uncertainty estimation. (Preprint, snippet only.) — [arXiv 2510.16118](https://arxiv.org/html/2510.16118v1)
- Cumulative Consensus Score (preprint, arXiv 2509.12871): IoU agreement across photometric/spatial augmentations as a label-free deployment evaluation proxy. (Preprint, snippet only.) — [arXiv 2509.12871](https://arxiv.org/html/2509.12871v1)
- A preprint (arXiv 2209.11559) argues that conventional detection-uncertainty approaches do not characterise failure modes such as missed detections finely enough and proposes querying for FN and FP boxes. (Preprint, snippet only.) — [arXiv 2209.11559](https://arxiv.org/html/2209.11559v2)
- A US patent (12541688) describes detections present in an augmented run but absent in the baseline as false-negative signals. (Patent, not peer-reviewed.) — [USPTO 12541688](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12541688)

### Inferences
- The project note says YOLO26 is end-to-end without NMS, so PCR's pre-/post-NMS consistency is not directly available; flip-TTA and higher-resolution re-runs are the realistic substitutes.
- Expected mechanism: a box found at 1280 px or on the flipped image but absent from the 640 px pre-label is a candidate miss (small/far objects for resolution; borderline-confidence objects for flip). Flip and the original are highly correlated for an equivariant detector, so flip is likely to add less than resolution; this is a hypothesis to test, not a finding.
- The repo now has B9 = B8 + flip features, compared against B8 (not B5). That nesting matches the hypothesis above: flip has to add something beyond resolution.
- Honest evaluation: same protocol as B8 (paired OOF on `estimator_train`, group bootstrap, keep only if at least one main metric improves significantly and none worsens). Add a targeted metric: AUROC/AP of the new features for "image has ≥ 1 missed object" and for "missed pedestrian/rider", since the general metrics can hide a gain concentrated on the safety constraint.

### Gaps
- No peer-reviewed paper found that shows image-level flip TTA predicts per-image false negatives for a modern detector; the evidence is preprints and a patent.

## 5. Why better intermediate estimates (or oracles) can worsen the downstream decision

### Takeaway
Predict-then-optimize theory says prediction accuracy and decision quality are different objectives; a decision rule tuned on noisy estimates (μ calibrated on estimates) can be worse when fed oracle values because the threshold was fitted to the estimate distribution. Hu, Kallus & Mao add the counterpoint that plug-in estimate-then-optimize is often fine, so the V5 oracle anomaly points to a mismatch between the calibrated rule and its inputs, not to a need for end-to-end learning.

### Cited Findings
- Elmachtoub & Grigas, "Smart 'Predict, then Optimize'" (Management Science 68(1):9–26, 2022): standard ML minimises prediction error "and do[es] not account for how the predictions will be used" downstream; defines the SPO loss as the decision suboptimality induced by a prediction and a convex surrogate SPO+, consistent under mild conditions; gains are largest when the prediction model is misspecified. — [arXiv 1710.08005](https://arxiv.org/abs/1710.08005v5); [RePEc](https://ideas.repec.org/a/inm/ormnsc/v68y2022i1p9-26.html)
- Mandi et al., decision-focused learning survey (JAIR 80:1623–1701, 2024): DFL trains ML models end-to-end for decision quality instead of assuming better predictions give better decisions; benchmarks 11 methods on 7 problems. (Exact wording on accuracy vs decision quality not confirmed in snippet.) — [JAIR via mlanthology](https://mlanthology.org/jair/2024/mandi2024jair-decisionfocused); [arXiv 2307.13565](https://arxiv.org/abs/2307.13565v4)
- Hu, Kallus, Mao, "Fast Rates for Contextual Linear Optimization" (Management Science 2022): naive plug-in estimate-then-optimize achieves regret rates "significantly faster" than methods that directly optimise decision performance, under conditions excluding arbitrarily bad near-degeneracy; "a very nuanced landscape". — [arXiv 2011.03030](https://arxiv.org/abs/2011.03030v3); [Management Science](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2022.4383)

### Inferences
- In V5-QC, μ and plan thresholds were calibrated on the joint distribution of estimates; substituting oracles changes the input distribution (sharper, more extreme values), so the calibrated μ no longer sits at the intended trade-off. A fair oracle check re-calibrates μ with oracle inputs on the calibration split before comparing.
- Error compensation is a second candidate: if two estimates have correlated errors (e.g., both underestimate in crowded scenes), replacing only one with its oracle can break cancellation. Test by swapping one component at a time and all together.
- Implication for the four additions: any new signal (p_miss, TTA features) must be evaluated at the decision level (W + μR and constraint satisfaction after re-calibration), not only by its AUROC.

### Gaps
- No paper found that treats the specific "oracle substitution worsens a calibrated selective rule" phenomenon; the explanation above is reasoning from predict-then-optimize theory.

## 6. Test-set reuse and honest reporting

### Takeaway
The test split has been looked at twice already. Adaptive reuse can overfit a holdout (Dwork et al.), though the Recht et al. replication found model rankings largely preserved and attributed drops to distribution shift rather than adaptivity. For ALCE: freeze all four additions' decisions on calibration/validation splits, run final_test once more, and label the result as a third, adaptively-informed look; if possible, hold out a fresh untouched slice.

### Cited Findings
- Dwork, Feldman, Hardt, Pitassi, Reingold, Roth, "The reusable holdout" (Science 2015; arXiv 1506.02629 "Generalization in Adaptive Data Analysis and Holdout Reuse"): adaptive reuse "can easily lead to overfitting to the holdout set itself"; Thresholdout, based on differential privacy, can answer a number of queries exponential in n as long as the analyst overfits at most quadratically in n. — [Google Research blog](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/); [Penn page](https://cis.upenn.edu/~aaroth/reusable.html); [arXiv 1506.02629](https://arxiv.org/abs/1506.02629)
- Recht, Roelofs, Schmidt, Shankar, "Do ImageNet Classifiers Generalize to ImageNet?" (ICML 2019, PMLR 97): new test sets gave accuracy drops of 3–15% (CIFAR-10) and 11–14% (ImageNet), but model order was "almost exactly preserved" with no diminishing returns, so the drop is attributed to slightly harder images, not adaptive overfitting; restricting to the easiest candidate images recovers original accuracy. — [PMLR](https://proceedings.mlr.press/v97/recht19a); [arXiv 1902.10811](https://arxiv.org/abs/1902.10811)

### Inferences
- Recht et al. concerns many models evaluated by a community; it reassures about rankings, not about absolute numbers or about a single team choosing among a handful of variants after seeing test results. ALCE's risk is choosing which additions to keep after seeing final_test, which is exactly the adaptive case Dwork et al. warn about.
- Practical protocol: decide keep/drop for each addition on OOF + estimator_val + calibration only; pre-register the comparison (metrics, thresholds) in writing before the run; run final_test once for the bundle; report it as the third use and list the earlier two; report the pre-registered calibration-split results alongside. If BDD has unused images (e.g., remaining official train not in any split), a fresh holdout is the only clean fix.

### Gaps
- No source found giving a quantitative correction for a small number (2–3) of adaptive test-set uses by a single team; Thresholdout requires the holdout to be accessed through its mechanism from the start, which is no longer possible here.

## Crowding bias of the effort score (addition 3)

### Takeaway
No direct literature found on crowding bias in predicted annotation effort. The relevant evidence is that per-instance annotation cost genuinely varies (Settles et al.) and that per-box times are roughly constant per object in the cited interfaces, so total effort is expected to grow with object count; the question is whether the normalised score E is flat when error rate is held fixed, which the project's ground-truth controlled-set test already addresses.

### Cited Findings
- Annotation cost varies across instances and annotators and depends on domain, annotator, jitter, and order. — [Settles et al. 2008](https://www.academia.edu/111147939/Active_Learning_with_Real_Annotation_Costs); [Tomanek et al. 2009 summary](https://preview.aclanthology.org/fix_video/W09-1903.pdf)
- Published box costs are stated per box (7 s extreme clicking; 35–42 s traditional), implying additive per-object time models. — [Papadopoulos et al. ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Papadopoulos_Extreme_Clicking_for_ICCV_2017_paper.html); [Open Images V4](https://arxiv.org/pdf/1811.00982)

### Inferences
- Evidence of "no bias" should be: on controlled sets with fixed corruption rates, predicted E (not target E) is flat across object-count bins, with bootstrap CIs; and on real YOLO pre-labels, the residual (predicted − target E) has no trend with object count. Checking the target formula alone only verifies the formula, as the project notes already say.

### Gaps
- No peer-reviewed study found on bias of learned annotation-effort predictors with respect to scene density.
