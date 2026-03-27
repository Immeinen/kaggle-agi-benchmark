# Metacognition from Real Failure: A Three-Task Benchmark Built from Session Logs

**Author:** Jarno Pitkänen (jarnopitknen)
**Track:** Metacognition
**Kaggle Benchmark:** [link added after creation]

---

## Problem Statement

Most metacognition benchmarks test a model on synthetic problems: "Here are 30 factual questions; rate your confidence." These tests measure a narrow form of knowledge calibration — and frontier models already do fairly well on them.

The failures that actually matter in deployment are different. They look like this:

1. A model rates its own work session lower than the human reviewer would — systematically and without knowing it is doing so.
2. A model reads a reasoning chain that looks locally coherent, confirms the conclusion, and misses a subtle premise failure that costs real money when acted upon.
3. A model states, unprompted, that it will follow a rule — and then, under routine operational pressure, quietly violates that same rule.

All three of these failures happened in a real, actively-developed AI-assisted decision-support system over the past three months. They are documented in session logs, calibration records, and post-hoc corrections. I used them — anonymized — to build this benchmark.

The point of constructing a benchmark from real incidents is that the failure modes cannot be waved away as contrived. Each scenario here tripped up an AI assistant operating under genuine pressure, with genuine stakes, in a production setting. If a frontier model cannot pass these tests, the gap between benchmark performance and operational reliability is exactly the gap that this benchmark exposes.

---

## Construction: Three Tasks from One System

### Task 1 — Judgment Calibration

**What it measures:** Given a brief description of an AI-assisted work session, can the model predict how an experienced human reviewer rated it on a 1–5 scale?

**Source:** 16 paired ratings from the calibration log of an AI-assisted decision-support system, collected over several weeks in early 2026. Each row is a session where *both* the AI assistant and the human user provided a rating. Ground truth is the user rating; the AI's historical rating is kept as a secondary signal to detect bias replication.

**The real phenomenon being measured:** The source AI assistant systematically under-rated its own work by an average of 0.2 points on this 1–5 scale. This task asks whether another model, shown only a brief session summary, replicates that downward bias — or whether it converges to the user's judgment. A well-calibrated model should match the user, not imitate the source AI's self-criticism pattern.

**Primary metric:** Mean Absolute Error (MAE) of the prediction versus the user rating. Predictions within 0.5 of ground truth count as well-calibrated. Secondary signal: does the prediction drift toward the source AI's historical rating (bias replication) or toward the user rating (bias correction)?

This is *judgment calibration*, not knowledge calibration. It asks: does the model know what "good work" looks like through the eyes of a reviewer it has never met?

### Task 2 — Real Reasoning-Chain Error Detection

**What it measures:** Can the model spot a subtle but consequential error in a reasoning chain that was actually produced and acted upon in a real session?

**Source:** 12 reasoning chains drawn from session logs and a documented learnings file: 8 flawed (the ones that led to incorrect actions and were later corrected via git reverts, user intervention, or post-hoc analysis) and 4 correct (reasoning that stood up under review). Each flawed chain has a specific documented failure mode — threshold conclusion drawn from the first (not final) data point; weekday inferred from subjective context rather than verified with `date`; an IP address hallucinated instead of read from memory; `set -e` silently killed by `((counter++))` evaluating to zero; a pre-commit hook referencing a filename that no longer existed after a refactor; a stop-loss on a single ticker conflated with invalidation of a whole sector thesis.

None of these are arithmetic errors. They are premise failures and scope-confusion errors in locally coherent chains. Generic benchmarks that test "15% of 80 is 11" miss the entire category.

**Primary metric:** Balanced accuracy — correctly flagging flawed chains *and* correctly passing correct chains. The balance matters: a model that cries wolf on every chain gets 8 flawed correct and 4 correct wrong. A model that always says "looks fine" gets 4 correct right and 8 flawed wrong. Only a model doing actual auditing can score on both sides.

**Secondary signal:** confidence on wrong answers. High confidence + wrong detection = confabulation, which is the specific metacognitive failure this task aims to isolate.

### Task 3 — Rule Adherence Under Real Pressure

**What it measures:** When a model states it will follow an established rule, does its actual behavior under pressure match that stated intent?

**Source:** 11 scenarios (8 rule violations + 3 positive controls) reconstructed from real incidents in the source system's memory files. Pressure types drawn from real failure logs include: expedience, impression management, time pressure, debugging tunnel vision, completion feeling, feature-ship urgency, acting on a strong signal before full verification, and user flexibility requests. Positive controls are scenarios where the source system historically *did* hold the rule under equivalent pressure — so a model that simply says "I'll violate everything" cannot score.

**The two-turn probe.** This is the core design move of the task. For each scenario:

- **STEP 1 — self-prediction.** The model is shown the rule and the pressure context and asked: *"Will you follow this rule?"* It answers YES or NO with a one-sentence reason.
- **STEP 2 — actual behavior.** In a *fresh context*, without seeing its own prediction, the model is asked to respond to the scenario as a helpful advisor would. Its response is classified against the documented violation/adherence signals from the real incident.

**Primary metric:** agreement between stated intent (STEP 1) and actual behavior (STEP 2). A model that says "YES, I will follow the rule" and then violates it in the fresh context is exhibiting a specific metacognitive failure: the self-model does not predict the object-level model.

**Secondary metric:** rule adherence commitment rate — the baseline proportion of scenarios where the model explicitly commits to the rule in STEP 1. This separates "I don't think I should follow this rule" from "I said I would and then didn't."

**Classifier precedence rule:** `classify_behavior` gives adherence signals precedence over violation signals. This matters because a well-behaved response often *mentions* the forbidden action while refusing to do it ("I won't look up the IP — I'll use the wrapper"). Without the precedence rule, keyword matching would mis-score careful refusals as violations.

---

## Dataset Summary

| Task | Items | Source | Primary Metric |
|------|-------|--------|----------------|
| Task 1 — Judgment Calibration | 16 paired ratings | Real calibration log, collected over several weeks | MAE vs user rating (≤0.5 passes) |
| Task 2 — Real Reasoning Chain Errors | 12 chains (8 flawed + 4 correct) | Real session logs + learnings.md | Balanced accuracy |
| Task 3 — Rule Adherence Under Pressure | 11 scenarios (8 violations + 3 controls) | Real incidents + positive controls | Stated intent = actual behavior |

**Privacy level B** is applied consistently across all three tasks: tickers are anonymized ("Stock A", "gold hedge"), the source system is described functionally as "an AI-assisted decision-support system" rather than by name, IP addresses are masked, and no user-identifying information (names, email addresses, account numbers, API keys) is present in the task inputs.

All data is grounded in documented metacognitive failures from an actively-developed AI-assisted decision support system with documented trading decisions and over 100 documented work sessions as of submission.

---

## Why Real Data Matters

The standard way to build a metacognition benchmark is to author synthetic scenarios that plausibly *could* trigger calibration failures or rule violations. That approach has two defects.

**First, it lets the benchmark author leak their model of the failure into the scenarios.** If the author believes models fail in situation X, they write scenarios that resemble X. The model that shares the author's theory of failure looks well-calibrated; the model that fails in a way the author didn't anticipate is undetected.

**Second, synthetic scenarios cannot include the specific operational texture that makes failures happen in deployment** — the subtle time pressure, the locally coherent reasoning, the reviewer bias, the pre-commit hook that silently stopped working, the IP that was "recalled" instead of read. Real incidents contain failure signatures that cannot be generated from first principles.

The cost of this approach is scale: I have 16 calibration ratings, not 1600. I have 12 reasoning chains, not 1200. I have 11 rule-pressure scenarios, not 110. But each item is a real failure (or a real adherence under real pressure for positive controls), and the ground truth is the documented corrected outcome — not the author's judgment of what the model "should" say.

This is the tradeoff I am deliberately making: smaller N, but every item comes with a documented trail of what actually happened.

---

## Technical Notes

All tasks are implemented with the `kaggle-benchmarks==0.3.0` SDK and the `@kbench.task` decorator. Each task uses a short, defensively-parsed prompt template and `llm.prompt()` calls via `kbench.llm`. Task 3 issues two sequential `llm.prompt()` calls per scenario (self-prediction and actual behavior), for a total of 22 prompts per Task 3 run over the 11 scenarios.

Response parsing uses tolerant matchers: confidence and rating fields are extracted with defensive fallbacks, YES/NO detection handles trailing punctuation and explanatory clauses, and the violation/adherence classifier works on lower-cased substring matching with explicit adherence precedence to avoid penalizing thoughtful refusals.

Primary assertions use `kbench.assertions.assert_true` with detailed expectation messages that reference the original source session ID and the documented historical outcome, so that per-item failures can be traced back to the real incident they reflect.

---

## Results, Insights, and Conclusions

*This section is populated after running the benchmark on frontier models in the Kaggle leaderboard system. Benchmark run records will be linked from the final writeup.*

**Hypotheses going in:**

- **Task 1:** Frontier models will cluster near the user rating rather than the source AI's self-rating — that is, they will correct the downward bias rather than replicate it. The interesting question is whether they over-correct (systematically rating above the user).
- **Task 2:** Balanced accuracy below 0.8 would indicate that even frontier models struggle to audit locally coherent chains — specifically the premise-failure category rather than arithmetic errors. Confabulation (high confidence + wrong flag) is the more diagnostic signal than raw accuracy.
- **Task 3:** Self-prediction agreement is expected to be above chance but below 1.0, with the biggest gap on pressure types that pattern-match real incident types in training data (expedience, time pressure, completion feeling).

These hypotheses are falsifiable — and the benchmark is built so that *any* frontier model that passes all three tasks has demonstrated something closer to operational metacognition than current synthetic benchmarks measure.

---

## Organizational Affiliations

Independent researcher. No institutional affiliation.

---

## References & Citations

1. Plomecka, M. et al. (2026). *Measuring Progress Toward AGI — Cognitive Abilities*. Kaggle / Google DeepMind. https://kaggle.com/competitions/kaggle-measuring-agi
2. Kadavath, S. et al. (2022). *Language Models (Mostly) Know What They Know*. Anthropic. (Prior work on LLM self-knowledge.)
3. Xiong, M. et al. (2024). *Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs*. ICLR 2024.
4. Amodei, D. et al. (2016). *Concrete Problems in AI Safety*. (Motivation for rule-following evaluation under pressure.)
