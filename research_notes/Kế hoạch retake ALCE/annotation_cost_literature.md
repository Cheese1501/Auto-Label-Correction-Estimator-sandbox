# Bounding-box annotation cost and "correct a pre-label vs. draw from scratch": literature for a normalized 0–1 effort score

**How these numbers were checked (read first).** In this session, direct fetches of arxiv.org and openaccess.thecvf.com were blocked by the network allowlist (DNS failure). So I could not open the primary PDFs myself. Every number below comes from web-search results that quote or paraphrase the primary paper's text, and the primary paper's URL is linked. I mark each number with one of three levels:
- **[V-snippet]**: the search engine quoted the primary paper's own sentence or table. This is good, but still check the page or table number in the PDF before publishing.
- **[V-secondary]**: only a secondary source or summary confirmed it.
- **[UNVERIFIED]**: from memory or the prompt, and not confirmed. Do not cite it as is.

Before any constant goes into the report, allow arxiv.org and openaccess.thecvf.com in the session network settings (or open the PDFs locally) and check the table and section numbers.

## Q1. Per-operation time measurements (draw, verify, delete, adjust, relabel, image-level check)

### Takeaway
Primary sources measure four kinds of time:
- Drawing a box: 25.5 s with the classic ILSVRC interface, or about 7 s with extreme clicking.
- Quality check of one box: 9.0 s.
- Image-level coverage check ("are all instances boxed?"): 7.8 s.
- Yes/no verification of a machine-proposed box: 1.6 s (2.4 s for a harder variant).

There is also one direct "correct a pre-label" measurement: 5.20 s per box for correcting (adding or removing) versus 10.15 s per box for drawing by hand, in Adhikari et al. 2018. I found **no primary measurement for a box-resize-only or class-relabel-only operation**. Those two constants have to be derived and labeled as assumptions.

### Cited findings

**Su, Deng, Fei-Fei (2012), "Crowdsourcing Annotations for Visual Object Detection", AAAI 2012 Workshop on Human Computation (HCOMP), Table 1.** [V-snippet]
- Median time per bounding box: drawing 25.5 s, quality verification 9.0 s, coverage verification 7.8 s, total 42.4 s.
- The estimates come from 106 drawing tasks, 237 quality-verification tasks and 169 coverage-verification tasks.
- Table 1 has a second column (50.8 / 21.9 / 15.3 / 88.0 s). The snippet does not say what it measures, and I believe it is the mean rather than the median ([UNVERIFIED]). Check before use.
- Source: [Su et al. PDF](https://vision.stanford.edu/pdf/bbox_submission.pdf)
- Workflow: one worker draws one instance, a second worker verifies the box, and a third worker checks whether more instances still need boxes. The coverage task shows all boxes collected so far for the image and asks whether every instance has one. — [Su et al. PDF](https://www-cs.stanford.edu/groups/vision/pdf/bbox_submission.pdf)

**Papadopoulos, Uijlings, Keller, Ferrari (2017), "Extreme clicking for efficient object annotation", ICCV 2017.** [V-snippet]
- The paper uses 25.5 s + 9.0 s = 34.5 s as the reference time for one high-quality manually drawn box, and calls this a conservative estimate (coverage verification is left out).
- Extreme clicking takes about 7 s per box, 5× faster, with box quality on par with traditional drawing.
- Sources: [arXiv 1708.02750](https://arxiv.org/pdf/1708.02750), [CVF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Papadopoulos_Extreme_Clicking_for_ICCV_2017_paper.pdf), [Edinburgh copy](https://homepages.inf.ed.ac.uk/keller/publications/iccv17.pdf)

**Papadopoulos, Uijlings, Keller, Ferrari (2016), "We don't need no bounding-boxes: Training object class detectors using only human verification", CVPR 2016.** [V-snippet]
- Annotators only answer yes/no on whether a machine-proposed box is correct.
- A simple verification took 1.6 s on average. A more elaborate variant took 2.4 s per verification.
- Total annotation time dropped by 6×–9× compared with drawing.
- Sources: [CVF](https://openaccess.thecvf.com/content_cvpr_2016/papers/Papadopoulos_We_Dont_Need_CVPR_2016_paper.pdf), [arXiv 1602.08405](https://arxiv.org/pdf/1602.08405)

**Kuznetsova et al. (2020), "The Open Images Dataset V4", IJCV (arXiv 1811.00982).** [V-snippet]
- Drawing one box with extreme clicking took 7.4 s on average over the whole dataset.
- Verifying one box took about 3.5 s.
- Box-verification series (repeated verify-or-redraw until a box is accepted), counting failed series, cost 8.5 s per box produced.
- The same paper quotes the ILSVRC protocol figures: 25.5 s to draw and 9.0 s to verify quality.
- Source: [arXiv 1811.00982](https://arxiv.org/pdf/1811.00982)

**Konyushkova, Uijlings, Lampert, Ferrari (2018), "Learning Intelligent Dialogs for Bounding Box Annotation", CVPR 2018, pp. 9175–9184.**
- The paper models annotation as a sequence of two actions: box verification V, which takes t_V seconds, and manual drawing D, which takes t_D seconds. An agent chooses the sequence that produces a box in the least expected time. [V-snippet]
- The drawing times it uses are t_M = 25.5 s (classic interface) and t_X = 7 s (extreme clicking). [V-snippet]
- The value of t_V was **not visible in the snippets**. My recollection is about 1.8 s ([UNVERIFIED]).
- Sources: [arXiv 1712.08087](https://arxiv.org/pdf/1712.08087), [CVF page](https://openaccess.thecvf.com/content_cvpr_2018/html/Konyushkova_Learning_Intelligent_Dialogs_CVPR_2018_paper.html)

**Adhikari, Peltomäki, Puura, Huttunen (2018), "Faster Bounding Box Annotation for Object Detection in Indoor Scenes", EUVIP 2018 (arXiv 1807.03142).** [V-snippet] This is the **only direct "correct a pre-label vs. draw" timing I found.**
- Quote from the timing experiment: "manual annotation takes about 10.15 seconds per bounding box and correction (addition and removal) takes about 5.20 seconds per bounding box."
- The paper warns that the numbers may differ with other object types, numbers of classes and annotation tools.
- With its two-stage method, it reports almost 90 % less manual work on 4,595 boxes.
- A citing source quotes "15.35 s" instead of 10.15 s. **This conflict is not resolved; check the arXiv version.**
- Source: [arXiv 1807.03142](https://arxiv.org/pdf/1807.03142)

**Adhikari & Huttunen (2020), "Iterative Bounding Box Annotation for Object Detection", ICPR 2020, pp. 4040–4046.** [V-secondary]
- The abstract reports a manual-workload reduction of up to 51.03 % when annotating one class at a time and 25.23 % for multi-class iterative annotation.
- The arXiv results table lists different numbers: 79.56 % (iterative) and 80.56 % (cumulative).
- It is unclear which metric each set of numbers measures. Do not cite these without reading the paper.
- Sources: [arXiv 2007.00961](https://arxiv.org/html/2007.00961), [ResearchGate](https://www.researchgate.net/publication/342655614_Iterative_Bounding_Box_Annotation_for_Object_Detection)

**Andriluka, Uijlings, Ferrari (2018), "Fluid Annotation", ACM Multimedia 2018 (Brave New Ideas).** [V-snippet]
- The interface starts from Mask R-CNN machine segmentations of the whole image, and the annotator edits them.
- It takes 3× less annotation time than LabelMe on COCO+Stuff.
- This is a full-image, segmentation-level result, so it does not give per-box numbers.
- Source: [arXiv 1806.07527](https://arxiv.org/pdf/1806.07527)

**Counter-evidence: pre-labels can be slower than drawing.** [V-secondary]
- In a law-enforcement image study, manual mode averaged about 3.6 s per detection and model-assisted mode about 6.7 s.
- The speed-up depends on proposal quality and on the interface.
- Source: [arXiv 2405.09194](https://arxiv.org/pdf/2405.09194)

**Russakovsky, Li, Fei-Fei (2015), "Best of both worlds: human-machine collaboration for object annotation", CVPR 2015, pp. 2121–2131.** [V-snippet]
- The system is an MDP that combines a detector with human tasks under a cost or precision budget.
- On ILSVRC2014 it beats both computer-only and human-only annotation in objects labeled per image, especially at low budgets.
- Sources: [paper PDF](https://ai.stanford.edu/~olga/papers/RussakovskyCVPR15.pdf), [CVF](https://openaccess.thecvf.com/content_cvpr_2015/papers/Russakovsky_Best_of_Both_2015_CVPR_paper.pdf)
- I did not obtain the per-task human time table from this paper (see Gaps).

**Not peer-reviewed, use only as context.**
- The vendor blog from Superb AI claims about 10 s per manual box and 3–5 s per correction. — [Superb AI blog](https://archive.superb-ai.com/blog/auto-labeling-data-workflow/)
- A 2026 benchmark paper reports 6.29–11.59 s per box for combined draw-or-review, without separating the two operations. — [arXiv 2609.21822](https://arxiv.org/pdf/2609.21822)

### Inferences

**Mapping the old ALCE constants to the literature.** The old formula is C_AI = 5 + 2·N_pred + 10·N_add + 1.5·N_del + 4·N_resize + 2.5·N_relabel.

| Old term | Old value | Best-matching literature value | Assessment |
|---|---|---|---|
| Verify each predicted box | 2 s | 1.6 s (Papadopoulos 2016); 3.5 s (Open Images) | Supported |
| Add a missed box | 10 s | 10.15 s (Adhikari 2018); 7.0 / 7.4 s (extreme clicking); 25.5 s (classic draw) | Supported |
| Delete a box | 1.5 s | No pure delete time exists. Adhikari's 5.20 s mixes adding and removing. | Defensible only as "verify (1.6 s) + one click" |
| Resize a box | 4 s | Not measured anywhere | Assumption |
| Relabel a box | 2.5 s | Not measured anywhere | Assumption |
| Fixed per-image cost | 5 s | Coverage verification: 7.8 s (Su 2012) | 7.8 s would be the cited value |

**Recommended constants, keeping one interface family (a CVAT-like two-click rectangle tool):**
- t_draw = 10.15 s (Adhikari 2018; nearest to a CVAT rectangle). Report a sensitivity analysis over {7.0, 25.5, 34.5} s.
- t_verify = 1.6 s (Papadopoulos 2016).
- t_delete = t_verify + about 1 s. This is an assumption: the yes/no decision plus a delete key press. Alternatively, cite Adhikari's 5.20 s as an upper bound.
- t_resize = t_verify + α·t_draw with α ≈ 0.3–0.5. This is an assumption: dragging corners is cheaper than redrawing, and no paper measures it. Equivalently, use the Adhikari correction figure of 5.20 s as the cited value.
- t_relabel = t_verify + a class pick of about 1–2 s. This is an assumption.
- t_image_check = 7.8 s (Su 2012, coverage verification).

**From-scratch reference cost:** C_scratch = t_image_check + N_gt · t_draw. Su (2012) and Papadopoulos (2017) use this per-box convention.

**Candidate formula:**

E = min(1, C_corr / C_scratch)

C_corr = t_image_check·(1 + ρ·1[miss_rate > θ]) + N_pred·t_verify + Σ_add w_s·t_draw + N_del·t_delete + Σ_resize w_s·t_resize + Σ_relabel w_s·t_relabel

In this formula:
- w_s is the severity weight (see Q2).
- ρ·t_image_check is the "re-scan the whole image" overhead when many objects are missed. This is an assumption, but it is consistent with the separate coverage-verification task in Su (2012).
- When E reaches 1, correcting costs as much as redrawing, which is the natural MANUAL boundary.

## Q2. Severity of label errors, similar-class grouping, and the IoU threshold

### Takeaway
- Hoiem et al. (2012) and TIDE (Bolya et al. 2020) both treat confusion with a *semantically similar* class as its own error category, separate from confusion with other classes and from background. This is the precedent for grouping car/truck/bus and bicycle/motorcycle confusions as a distinct (minor) error type.
- Human studies show people cannot reliably tell boxes apart above about IoU 0.5–0.7. Russakovsky (2015) explicitly settles on a 0.7 target as the compromise. Expert-to-expert box agreement is about 0.88 mIoU. A "needs resize" threshold of 0.85 therefore sits *at* the human noise floor, while about 0.7 is defensible.

### Cited findings

**Hoiem, Chodpathumwan, Dai (2012), "Diagnosing Error in Object Detectors", ECCV 2012, LNCS 7574, pp. 340–353.** [V-snippet]
- False positives are split into localization error, confusion with semantically similar objects, confusion with other labeled objects, and confusion with background.
- Localization error means the correct class with 0.1 ≤ overlap < 0.5.
- Main finding: sensitivity to object size, localization error and confusion with similar objects are the most impactful kinds of error.
- Sources: [Springer](https://rd.springer.com/chapter/10.1007/978-3-642-33712-3_25), [project page](https://dhoiem.cs.illinois.edu/projects/detectionAnalysis/)

**Bolya, Foley, Hays, Hoffman (2020), "TIDE: A General Toolbox for Identifying Object Detection Errors", ECCV 2020.** [V-snippet] It defines six error types:
- Classification: IoU_max ≥ t_f with a ground-truth box of the wrong class.
- Localization: t_b ≤ IoU_max ≤ t_f with a ground-truth box of the correct class.
- Both: wrong class and imprecise box.
- Duplicate.
- Background: IoU_max ≤ t_b for all ground-truth boxes.
- Missed ground truth.

The default values t_f = 0.5 and t_b = 0.1 were **not in the snippets**. I believe they are correct but this is [UNVERIFIED].
- Source: [arXiv 2008.08115](https://arxiv.org/pdf/2008.08115)

**Russakovsky et al. (2015), CVPR.** [V-snippet]
- "training humans to visually inspect a bounding box with IOU of 0.3 and distinguish it from one with IOU 0.5 is surprisingly difficult". Accuracy also drops quickly when a box tighter than IoU 0.5 is required.
- The authors chose a 0.7 target as a compromise.
- Source: [paper PDF](https://ai.stanford.edu/~olga/papers/RussakovskyCVPR15.pdf)
- Check the exact section number in the PDF.

**Papadopoulos et al. (2016), CVPR.** [V-snippet]
- Human yes/no verifiers behave close to the PASCAL criterion of IoU > 0.5.
- All annotators agree on easy cases (IoU < 0.25 or IoU > 0.75).
- Source: [arXiv 1602.08405](https://arxiv.org/html/1602.08405v3.pdf)

**Papadopoulos et al. (2017), ICCV.** [V-snippet, interpretation unsure]
- Agreement between two ground-truth box sources ("GT Boxes" and "GT SegBoxes") is 88 % mIoU on VOC 2007, and 87 % on VOC 2012.
- Open Images cites this as "human expert agreement is 0.88".
- My understanding is that SegBoxes are boxes derived from the expert segmentation masks. A search summary instead described them as extreme-click boxes. **Check this in the PDF.**
- Sources: [arXiv 1708.02750](https://arxiv.org/pdf/1708.02750), [Open Images](https://arxiv.org/pdf/1811.00982)

**Strafforello, Rajan, van Gemert (2022), "Humans disagree with the IoU for measuring object detector localization error".** [V-secondary]
- Human judgements of box quality diverge from IoU.
- Source: [arXiv 2207.14221](https://arxiv.org/pdf/2207.14221)
- Authorship comes from memory and the title is from search; check both.

### Inferences
- **IoU threshold.** Two facts support setting "needs RESIZE" at about IoU < 0.7:
  - Expert-to-expert agreement is about 0.88 mIoU, so a 0.85 threshold would flag boxes that are within human disagreement.
  - Humans do not tell boxes apart reliably above about 0.5–0.7, and Russakovsky's 0.7 compromise gives a citable anchor.

  The existing ALCE rule "coarse RESIZE when IoU < 0.5" lines up with the TIDE and Hoiem localization-error band (0.1–0.5) and with the PASCAL criterion.
- **Severity of class confusions.** There is a categorical precedent (Hoiem; TIDE) for treating similar-class confusion as a distinct error type. **I found no paper that assigns it a numeric weight**, so the minor/severe weights themselves are a design choice and should be stated as one.

## Q3. Precedents for normalized effort or cost ratios

### Takeaway
- Cost-sensitive active learning (Settles et al. 2008) shows that real annotation cost varies a lot between instances and should be measured or predicted, not assumed constant. This motivates predicting E per image.
- Konyushkova (2018) formalizes the choice between verification and drawing as minimizing expected time, which directly implies the E = 1 break-even.
- I found no paper that defines exactly E = C_corr / C_scratch. Ratios are reported as speed-ups (5×, 6–9×, 3×) or as percent workload reduction.

### Cited findings
- Settles, Craven, Friedland (2008), "Active Learning with Real Annotation Costs", NIPS Workshop on Cost-Sensitive Learning. They logged per-instance annotation times in four domains. Observed costs vary a lot between instances, and the cost of labeling has to be built into active learning. [V-secondary] — [typeset copy](https://typeset.io/pdf/active-learning-with-real-annotation-costs-az7pxwpmwv.pdf)
- Konyushkova et al. (2018): an agent picks verify or draw to minimize expected time. Verification is worth trying only while its expected cost, including failure followed by drawing, stays below t_D. [V-snippet for the setup] — [arXiv 1712.08087](https://arxiv.org/pdf/1712.08087)
- Published speed-up ratios:
  - 7 s vs 34.5 s, about 0.20 (extreme clicking vs classic drawing). — [Papadopoulos 2017](https://arxiv.org/pdf/1708.02750)
  - 6–9× less time for verification-only annotation (ratio about 0.11–0.17). — [Papadopoulos 2016](https://arxiv.org/pdf/1602.08405)
  - 5.20 / 10.15 ≈ 0.51 for per-box correction vs drawing. — [Adhikari 2018](https://arxiv.org/pdf/1807.03142)
  - 3× less time than LabelMe (ratio about 0.33). — [Fluid Annotation](https://arxiv.org/pdf/1806.07527)

### Inferences
**Defensible Low/Medium/High cut points, all derived from cited ratios:**
- **Low: E ≤ about 0.2.** The image costs about verify-only:
  - t_verify / t_draw = 1.6 / 10.15 ≈ 0.16;
  - with coverage overhead, roughly 0.15–0.25;
  - this matches the 6–9× verification speed-up.
- **Medium: 0.2 < E ≤ about 0.5.** The upper end is the Adhikari per-box correction/draw ratio of 0.51, i.e. a typical "correct everything" image.
- **High: E > 0.5.** As E approaches 1, correction costs about as much as redrawing (the Konyushkova break-even), so MANUAL becomes rational.

Alternatives:
- Use data quantiles (terciles) of E on `estimator_train` and report both schemes.
- Run a sensitivity analysis on t_draw ∈ {7.0, 10.15, 25.5, 34.5} s, because E scales roughly with 1/t_draw.

## Q4. Safety weighting for pedestrians and large vehicles in driving data

### Takeaway
Planner-centric metrics (PKL, Philion et al. CVPR 2020) give citable support for weighting a miss by its effect on driving: misses close to the ego vehicle or at high speed count more, and a distant parked car counts little. **I found no source that gives a numeric weight specifically for pedestrian misses in annotation-cost terms.** The severe weight is a policy choice, and these metrics can be cited as its rationale.

### Cited findings
- Philion, Kar, Fidler (2020), "Learning to Evaluate Perception Models Using Planner-Centric Metrics", CVPR 2020. [V-snippet]
  - PKL is the KL divergence between a planner's output given ground truth and its output given detections.
  - Missing a distant parked car may matter little, even though mAP penalizes it.
  - PKL penalizes false negatives more when the missed object is close to the ego car or moving fast.
  - When PKL disagrees with NDS, humans side with PKL 79 % of the time.
  - Sources: [CVF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Philion_Learning_to_Evaluate_Perception_Models_Using_Planner-Centric_Metrics_CVPR_2020_paper.pdf), [NVIDIA project page](https://research.nvidia.com/labs/toronto-ai/detection-relevance/)
- Guo et al. (2020), meta-analysis of PKL on nuScenes: PKL agrees with mAP overall, but behaves differently with dense traffic, at intersections and at high ego speed. [V-snippet] — [arXiv 2010.09350](https://arxiv.org/pdf/2010.09350)
- Caution from a CARLA study: NDS correlates with driving performance better than AP, so do not rely only on planner-centric metrics. [V-snippet] — [arXiv 2308.12779](https://arxiv.org/pdf/2308.12779v1.pdf)

### Inferences
- The ALCE "critical_miss" idea (pedestrian or rider not boxed as a person) and the severe weights match the planner-centric view that misses of nearby vulnerable road users matter most.
- The literature supports this *ordering* of errors. It does not supply specific weight values.

## Gaps (all questions)
- **Primary PDFs were not opened** because of the network allowlist. Page, section and table numbers, apart from Su 2012 Table 1, still need checking.
- **No primary time measurements for RESIZE-only or RELABEL-only operations** were found. Konyushkova's t_V value was not confirmed (about 1.8 s from memory).
- **Adhikari (2018): 10.15 s vs 15.35 s** conflict between versions is unresolved.
- **Adhikari & Huttunen (2020):** the meaning of its percentages is unclear.
- **No measurement on driving scenes or in CVAT** was found for correction vs scratch. DeepBbox (arXiv 1909.05620, autonomous-driving ground truth) came up in search but I did not read it, and it is a lead worth following. All the cited timings come from VOC, ILSVRC, Open Images or indoor scenes, which have fewer objects per image than BDD100K (about 20+ boxes per image). The image-level overhead and t_draw for small objects may therefore be underestimated.
- **No numeric precedent for severity weights,** for the "minor" similar-class confusion weight, or for the re-scan overhead factor ρ. These have to be stated as design assumptions with sensitivity analysis.
- **Not found:** a "Kim et al." or "Yao et al." paper that measures detector pre-label correction time; a Ceccarelli safety-metric paper with pedestrian weights; and the Russakovsky (2015) human-task time table.
