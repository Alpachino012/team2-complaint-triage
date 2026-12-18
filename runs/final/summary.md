# Results summary

Generated 2026-12-02 22:53 by `python -m src.reproduce` from the tracked prediction bundles. Main run: `e4_deberta_hier_s42`; headline system: ensemble with temperature scaling. Every threshold and temperature was fitted on validation (Dec 2017).

**Not computed yet:** ood: missing runs/e4_deberta_hier_s42/preds_train.npz; deploy: missing validation predictions of the main model; per_class: missing headline system ensemble on test; selective: missing headline system ensemble on test; active_learning: missing runs/e9_active_learning/<strategy>_s<seed>.json; retraining: missing runs/retraining_e4_deberta_hier_s42/results.json; explain: missing runs/explain_e4_deberta_hier_s42/faithfulness.json

**Classification on test (Jan–Apr 2018). Accuracy and macro-F1 in %; Route = product and issue both correct; Valid = predicted triples seen in train.**

| Model | Prod. acc | Prod. F1 | Issue acc | Issue F1 | Sub F1 | Route acc | All-3 acc | Valid | Issue ECE |
|---|---|---|---|---|---|---|---|---|---|

**Classification on validation (Dec 2017). Accuracy and macro-F1 in %; Route = product and issue both correct; Valid = predicted triples seen in train.**

| Model | Prod. acc | Prod. F1 | Issue acc | Issue F1 | Sub F1 | Route acc | All-3 acc | Valid | Issue ECE |
|---|---|---|---|---|---|---|---|---|---|
| E1 TF-IDF + LR | 83.2 | 80.5 | 55.4 | 44.7 | 30.9 | 52.9 | 36.2 | 74.2 | 0.064 |
| E1 + hier. decoding | 83.6 | 80.7 | 56.8 | 45.3 | 31.1 | 55.5 | 42.4 | 100.0 | 0.188 |

**Calibration on test; TS = temperature scaling fitted on validation (T shown for the routing distribution).**

| System | T | Prod. ECE | Issue ECE | Route ECE | Route Brier | Issue NLL |
|---|---|---|---|---|---|---|

**Automation with thresholds chosen on validation and applied to test (headline system). Coverage = share routed automatically; risk = error rate among them; last column adds the OOD review gate. All values in %.**

| Level | Policy | Target | Val cov. | Test cov. | Test risk | Cov.+gate |
|---|---|---|---|---|---|---|

**Simulated workload per 10,000 test-period complaints at the headline policy (target risk 3%). Historical labels stand in for correct routing.**

| Automation level | Automatic | Human review | Wrong automatic | Sel. acc. (%) |
|---|---|---|---|---|

**Detecting the held-out product. Val AUROC (Dec 2017) chooses the gate score; test-period columns report. FPR@95 = in-distribution complaints flagged when 95% of OOD ones are (%).**

| Score | Val AUROC | AUROC | AUPR | FPR@95 |
|---|---|---|---|---|

**Month by month (headline system, validation-fixed temperature and threshold). Conf. = mean routing confidence, a label-free estimate of accuracy.**

| Month | n | Route acc | Conf. | ECE | Issue F1 | Cov. | Risk | OOD flag |
|---|---|---|---|---|---|---|---|---|

**Active learning: validation mean macro-F1 (%, mean ± sd over seeds) after each round.**

| Labelled |
|---|

**Periodic retraining: the deployed model (static) vs the same model updated on all labelled months before the scored month (%).**

| Month | New labels | Route static | Route updated | Issue F1 static | Issue F1 updated |
|---|---|---|---|---|---|

**Ablations on test (active learning: validation). Left = without the component, right = with it.**

| Ablation | Metric | Without | With |
|---|---|---|---|
| Single- vs multi-task | Issue macro-F1 | – | – |
| Independent vs hierarchical | Valid triples | – | – |
| Independent vs hierarchical | Routing acc. | – | – |
| Single model vs ensemble | Routing AURC | – | – |
| Uncalibrated vs calibrated | Routing ECE | – | – |
| Random vs uncertainty sampling | Macro-F1 | – | – |

**Per-product precision, recall and F1 on test (headline system, %).**

| Product | n | Precision | Recall | F1 |
|---|---|---|---|---|

**Test results by consumer group tag (CFPB \emph{Tags} field; headline system).**

| Group | n | Prod. acc | Issue acc | Route acc | Issue ECE |
|---|---|---|---|---|---|

**Changes to the E4 training recipe on validation (Dec 2017), mean over the seeds; first row: the unchanged recipe on the same seeds. Macro-F1, accuracy and coverage in %; Cov@5 = largest share routed with at most 5% routing error; ECE before temperature scaling. Not scored on test.**

| Recipe | Prod. F1 | Issue F1 | Sub F1 | Route acc | AURC | Cov@5 | Issue ECE |
|---|---|---|---|---|---|---|---|
