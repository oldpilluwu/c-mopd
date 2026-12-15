# Comparing simultaneous and sampled teachers at 2, 4 and 8

**Recommendation.** Use one nested instruction-following experiment for the count comparison. Use ToolRL for a replication in the original domain. The two-teacher full-vocabulary schedules are runnable now. The larger study below is a proposal with executable coverage checks and weight tables. Its reward functions and training jobs are not yet part of the launcher.

## Why these teachers

[SMOPD, sections 3–4 and Appendix A](https://arxiv.org/html/2608.03092v2) studies two different reward relationships. On tool use, a binary format check can be constant across the eight rollouts for a prompt while correctness still distinguishes them. A high priority on format amplifies its signal in the groups that do vary. The format specialist can retain substantial correctness. On alignment, helpfulness and harmlessness can compete directly. The authors train policies of the same backbone with reversed GDPO weights of 90/10 on RLLA and 70/30 on alignment. Both specialists can provide token predictions on the very same student prefix. The paper's mixture allows more teachers. The experiments do not establish an optimal count.

This suggests two selection criteria. Each specialist needs a measurable advantage on its own reward, and every prompt should make as many rewards meaningful as possible. A collection of disjoint subject experts, as in [multi-domain MOPD](https://arxiv.org/html/2606.30406v1), would also measure the ability to choose the right domain. Keep the mixture uniform for the estimator study.

## Three designs

| Question | Teacher pool | Training prompts | Held-out tests |
|---|---|---|---|
| Does this work in two domains? | Four tool specialists, then eight instruction specialists | RLLA-4K, then separate prompts with synthetic constraints | RLLA and BFCL, then ManyIFEval. Compare methods within each domain. |
| How does the gap change with specialist count? | Nested groups of 2, 4 and 8 on the same eight scores | One frozen set of constrained writing prompts | Identical ManyIFEval tasks for all counts |
| Does adding a second model per skill help? | Four tool specialists, then two seeds of each of the same four profiles | RLLA-4K | Same RLLA and BFCL splits for both counts |

Reproduce the data audit and teacher weights from the repository root with the pod environment active.

```bash
python -m cmopd.benchmark_audit > benchmark-audit.json
```

The audit checks both ToolRL split hashes and the [pinned ManyIFEval file](https://github.com/kenoharada/Multiple-Instructions-Following/blob/5c1ba29e631e2bbee981ebd620898c2750c5ddbf/data/manyifeval.jsonl). Coverage measures the presence of a rule or gold target. Only sampled responses can establish that its reward varies.

## Nested instruction-following experiment

[ManyIFEval](https://aclanthology.org/2025.findings-emnlp.896/) varies the number of constraints on the same underlying tasks. Reserve the entire dataset for evaluation. All **216 distinct tasks in the ten-rule stratum** contain exactly one instance of every check below. The eight-rule stratum omits different skills on different prompts. Keep rule count fixed as teacher count changes.

| Two teachers | Four teachers | Eight teachers, one for each numbered score |
|---|---|---|
| Lexical constraints | Word selection | 1. Required words or keyword frequency. 2. Forbidden words. |
| Lexical constraints | Character constraints | 3. Letter frequency. 4. No commas. |
| Structure and style | Length and case | 5. Word, sentence or paragraph count. 6. Lowercase, uppercase or capital-word frequency. |
| Structure and style | Markup | 7. Mean of title and wrapping quotation checks. 8. Mean of bullet count and placeholder count checks. |

**Training.** Build 3,920 training examples from independent open-ended tasks such as [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) brainstorming, creative writing and open QA. Set aside a disjoint development set. Filter conflicting base instructions and exact and near duplicates of all evaluation tasks before adding constraints. Generate ten checks per prompt in shuffled order. Require a feasible witness response that passes the same checkers, especially for letter limits, case and required words. Keep witnesses out of the student inputs. Freeze this split and all sampled rule arguments across teachers and methods.

**Scoring.** Use the benchmark's individual Boolean checks. Combine the two pairs as shown before [GDPO normalization](https://arxiv.org/html/2601.05242v1). Use the mean of eight skill scores as the study's primary endpoint. Report the benchmark's instruction-level and all-rules prompt-level accuracy separately, along with the worst skill. Also evaluate the 1–9 rule strata for transfer. Publish blinded content-quality ratings on a fixed subset to catch vacuous answers. A model can follow formatting constraints while ignoring the question.

**Weights.** For D scores and M teachers, partition the scores into equal disjoint blocks. Each teacher assigns 0.2/D to every score and adds 0.8/(D/M) to each score in its own block. For D=8 the per-score weights inside and outside the focus block are 0.225/0.025, 0.425/0.025 and 0.825/0.025 at M=2,4,8. The average profile is always uniform. The student uses 1/D per score throughout. These weights extend the two-score SMOPD recipe. They do not guarantee that separately trained policies have the same mixture at each M.

## Tool-use replication and duplicate-teacher control

[ToolRL](https://arxiv.org/html/2504.13958v1) motivates four separately measurable scores. Preserve the existing format check. Compare tool names as multisets. Score argument keys and argument values separately on one-to-one matched calls of the same name. Account for extra and missing calls, and use a fixed tie break for repeated tools. Score no-call decisions under tool selection. Mask inapplicable argument rewards and log their coverage. Keep the original RLLA reward untouched for evaluation.

| Gold target | Train | Test |
|---|---:|---:|
| All rows | 3,920 | 80 |
| At least one call | 3,447 | 71 |
| At least one argument | 3,361 | 71 |
| Multiple calls | 1,660 | 35 |
| Repeated use of a tool | 757 | 15 |

Train a matched two-teacher control on the same four scores, grouping format with tool selection and keys with values. For four teachers use 0.85 on one score and 0.05 on each other. For eight train a second independent seed per skill, keeping both seeds equally weighted. The original accuracy/format pair is a historical reference because splitting correctness changes the GDPO objective. Evaluate original RLLA mean and both components, then [BFCL-v4 AST](https://gorilla.cs.berkeley.edu/leaderboard.html) with a fixed output parser and invalid calls counted as failures.

## Estimator and training controls

1. Pilot the base model on 32 development prompts with eight rollouts. Check reward variation within groups, pairwise correlations and pass rates. After specialist training evaluate the teacher-by-skill matrix and compare with balanced GDPO. Collapse or redesign redundant skills before paying for the full study.
2. Within each M freeze the exact same teachers for all student methods. Use Qwen2.5-1.5B-Instruct, full forward KL on probabilities, the same balanced GDPO anchor and coefficient, 32 prompts × 8 rollouts, and paired student seeds 42, 43 and 44. Run a GDPO-only student control. Train sequentially on eight GPUs and smoke-test memory before accepting eight colocated teachers.
3. Compare uniform simultaneous SMOPD, exactly balanced random assignment per rollout, uniform random choice per update and cyclic choice per update. Balanced counts per teacher are 128, 64 and 32 for M=2,4,8. Use 152 student updates for all new scaling arms so every cyclic run ends on a complete cycle. Rotate starting teacher across seeds. Keep the original 150-update replication separate.
4. For a cleaner teacher-budget test, freeze **one eight-teacher bank**. Sample 1, 2, 4 or all 8 distinct teachers uniformly without replacement per step and average their full probabilities. This holds the target fixed even as compute changes. On fixed rollouts the expected gradient equals the eight-way gradient for every subset size K. The variance trace equals the one-teacher trace times (8−K)/(7K), giving factors 1, 3/7, 1/7 and 0. Verify this before interpreting training curves.
5. Report per-seed differences from simultaneous training, with paired uncertainty by base task and variation across seeds. Choose practical equivalence margins before looking at held-out scores. Log teacher rows, token counts, wall time, peak memory and teacher-training cost separately. One teacher per rollout saves 75% or 87.5% of teacher-row evaluations at M=4 or 8. Measure actual speedups.

For fixed student parameters and fixed sampled prefixes, the gradient of full forward KL against the average teacher probability equals the average of the individual gradients. This follows because only the cross-entropy term depends on the student. Random routing is unbiased under uniform marginals. A complete cyclic average is exact at a frozen point. Adam state, gradient clipping, changing prefixes and student updates break the fixed-point argument for training trajectories. Report the estimator result and the final task results separately.
