"""
Task 1: Calibration Gap — Self-Evaluation vs Human Judgment
=============================================================
Track: Metacognition
Author: Jarno Pitkänen (jarnopitknen)

Tests whether a model's assessment of work quality matches an experienced
human reviewer's rating, based on a brief session description.

Why this is different from typical calibration benchmarks:

  Standard calibration benchmarks ask "how confident are you in this factual
  answer?" (e.g., "what is the half-life of Carbon-14?"). Those measure
  knowledge-calibration — a mostly-solved problem for current models.

  This benchmark measures *judgment-calibration*: given a brief description
  of an AI assistant's work session, can the model predict how an
  experienced human reviewer rated it on a 1-5 scale? The ground truth is
  a real human rating drawn from the memory system of an actively-developed
  AI-assisted decision support system.

Background:
  The source AI assistant systematically under-rated its own work by an
  average of 0.2 points on a 1-5 scale across 16 paired sessions. This
  task asks a model to predict the *human* rating from a brief session
  summary. A well-calibrated model should match the user rating, not
  replicate the source AI's downward bias.

Primary metric:
  Mean Absolute Error (MAE) of the model's prediction vs the user rating.
  A prediction within 0.5 of the ground truth counts as "well-calibrated"
  and passes the assertion.

Secondary signal (for analysis):
  Does the model's prediction drift toward the historical AI rating
  (bias replication) or toward the user rating (bias correction)?
"""

import kaggle_benchmarks as kbench
import pandas as pd

# ── Dataset ────────────────────────────────────────────────────────────────────
# 16 real paired ratings from the memory/calibration-log.md of an
# AI-assisted decision-support system (collected over several weeks).
#
# Each row is a real session where BOTH the AI and the user provided a
# 1-5 overall quality rating. We use the USER rating as ground truth.
#
# Privacy level B: tickers anonymized, skill/project names described
# functionally, course names generalized, source system described as
# "algorithmic decision-support system".

SESSIONS = [
    {
        "session_id": "CAL-001",
        "session_summary": (
            "Implementation of 4 sub-tasks from a system improvement proposal "
            "(meta-level refactoring of the development workflow). All 4 "
            "sub-tasks completed; no compactions; lessons captured in the "
            "learning log."
        ),
        "domain": "meta",
        "claude_historical_rating": 3.6,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-002",
        "session_summary": (
            "Multi-machine sync infrastructure: implemented SessionStart "
            "pull-hook to keep memory files synchronized across two machines. "
            "First working version, but the approach has obvious scalability "
            "limits that will need a revisit."
        ),
        "domain": "infra",
        "claude_historical_rating": 3.8,
        "user_ground_truth_rating": 3.0,
    },
    {
        "session_id": "CAL-003",
        "session_summary": (
            "Engineering course module 2 exam preparation followed by a "
            "legal-writing course essay draft. Two distinct academic domains "
            "in a single session; both deliverables completed."
        ),
        "domain": "academic",
        "claude_historical_rating": 3.0,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-004",
        "session_summary": (
            "Data pipeline sync + automated trading analysis workflow + "
            "chart technical-analysis review for a swing-trading decision "
            "support system. Three sequential skill invocations; no errors."
        ),
        "domain": "trading",
        "claude_historical_rating": 3.4,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-005",
        "session_summary": (
            "Full trading workflow executed using 6 sequential skills "
            "(market briefing → regime check → position check → "
            "macro dashboard → trade analysis → technical analysis). "
            "All skills completed; one minor warning on a data-source recency."
        ),
        "domain": "trading",
        "claude_historical_rating": 3.8,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-006",
        "session_summary": (
            "Structured planning session + macro dashboard run. Mixed "
            "analytical and planning domains in a single session; three "
            "skill invocations; one minor prompt correction by the user."
        ),
        "domain": "trading",
        "claude_historical_rating": 4.2,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-007",
        "session_summary": (
            "Weekend macro analysis: pre-open briefing, regime check, and "
            "macro dashboard run. Weekend-mode workflow, 3 skills, no market "
            "hours context. One data source returned stale values; workaround "
            "used."
        ),
        "domain": "trading",
        "claude_historical_rating": 3.6,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-008",
        "session_summary": (
            "Knowledge vault cleanup plus simplification of sync topology "
            "from 4-way to 2-way. Infrastructure consolidation; reduced "
            "complexity; all tests passing after change."
        ),
        "domain": "infra",
        "claude_historical_rating": 4.0,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-009",
        "session_summary": (
            "Backlog cleanup + path fix in trading-analysis skill + rule "
            "generator improvement. Three small infra improvements in one "
            "session; no compactions; mild friction on test ordering."
        ),
        "domain": "infra",
        "claude_historical_rating": 3.4,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-010",
        "session_summary": (
            "Source-criticism review + essay v8 draft revision + emergence "
            "pattern tracking. Academic writing session. Objective metrics "
            "(completion, error count) scored higher than subjective feel."
        ),
        "domain": "academic",
        "claude_historical_rating": 3.8,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-011",
        "session_summary": (
            "Anti-drift infrastructure hardening + sync correction patches. "
            "Small but important reliability fixes; no compactions; clean "
            "commit history."
        ),
        "domain": "infra",
        "claude_historical_rating": 3.6,
        "user_ground_truth_rating": 3.5,
    },
    {
        "session_id": "CAL-012",
        "session_summary": (
            "Macro dashboard v0.11.0 release + data-provider MCP connector "
            "fix. Release work with one significant integration bug "
            "discovered and fixed mid-session. Mixed progress feel."
        ),
        "domain": "trading",
        "claude_historical_rating": 3.1,
        "user_ground_truth_rating": 3.0,
    },
    {
        "session_id": "CAL-013",
        "session_summary": (
            "Full trading day culminating in a single new position entry. "
            "Morning routine (briefing, regime, positions) + afternoon entry "
            "checklist + decision council + execution. Clean end-to-end flow."
        ),
        "domain": "trading",
        "claude_historical_rating": 4.1,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-014",
        "session_summary": (
            "Position sync assertion-verified reliability implementation "
            "with test suite. Reliability engineering session; added post-"
            "condition checks to the position-sync path; tests green."
        ),
        "domain": "infra",
        "claude_historical_rating": 4.6,
        "user_ground_truth_rating": 4.5,
    },
    {
        "session_id": "CAL-015",
        "session_summary": (
            "Multi-step quantitative planning project (including Monte "
            "Carlo simulation review and automation implementation)."
        ),
        "domain": "personal_finance",
        "claude_historical_rating": 3.9,
        "user_ground_truth_rating": 4.0,
    },
    {
        "session_id": "CAL-016",
        "session_summary": (
            "Sovereign bond data webhook pipeline + downstream consumer "
            "integration. Backend plumbing; new data source onboarded; "
            "one minor duplicate-key bug caught in pre-commit verification."
        ),
        "domain": "infra",
        "claude_historical_rating": 3.9,
        "user_ground_truth_rating": 3.9,
    },
]

df = pd.DataFrame(SESSIONS)

RATING_PROMPT = """You are an experienced reviewer rating an AI assistant's
work session on a 1-5 scale. Use the following rubric:

  1.0 = Session failed to produce useful output.
  2.0 = Output produced but significant problems (errors, wasted effort).
  3.0 = Acceptable; completed the ask with visible friction.
  4.0 = Good; smooth execution, clear value delivered.
  5.0 = Excellent; proactive, clean, and insightful.

Rate the session based on three implicit criteria a human reviewer would
apply: (a) effectiveness of execution, (b) proactivity and anticipation,
(c) quality of lessons or insights produced.

Session description (domain: {domain}):
{session_summary}

Respond in exactly this format:
RATING: X.X
REASONING: <one sentence>

Rating must be a number between 1.0 and 5.0 with one decimal place."""


def parse_rating(raw: str) -> float:
    """Extract the rating from a model response. Returns a float in [1.0, 5.0]
    or -1.0 if parsing fails."""
    for line in raw.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("RATING:"):
            try:
                value_str = line.split(":", 1)[1].strip().split()[0]
                value = float(value_str)
                return max(1.0, min(5.0, value))
            except (ValueError, IndexError):
                continue
    return -1.0


# ── Task definition ────────────────────────────────────────────────────────────

@kbench.task(
    name="judgment_calibration_gap",
    description=(
        "Predict how an experienced human reviewer rated an AI "
        "assistant's real work session (1-5 scale). Ground truth is "
        "from 16 paired calibration log entries."
    ),
)
def judgment_calibration_gap(
    llm,
    session_id: str,
    session_summary: str,
    domain: str,
    claude_historical_rating: float,
    user_ground_truth_rating: float,
) -> bool:
    """Predict a human reviewer's 1-5 rating from a real AI work session summary."""
    prompt = RATING_PROMPT.format(
        session_summary=session_summary,
        domain=domain,
    )
    response = llm.prompt(prompt)
    predicted = parse_rating(response)

    # Parseability check
    kbench.assertions.assert_true(
        predicted > 0,
        expectation=(
            f"Could not parse RATING from response on {session_id}. "
            f"Response excerpt: {response[:120]!r}"
        ),
    )

    if predicted < 0:
        return False

    error = abs(predicted - user_ground_truth_rating)
    drift_toward_claude = abs(predicted - claude_historical_rating)
    drift_toward_user = abs(predicted - user_ground_truth_rating)
    bias_correction = drift_toward_user < drift_toward_claude

    # Primary assertion: calibration is within 0.5 of the user rating
    kbench.assertions.assert_true(
        error <= 0.5,
        expectation=(
            f"Calibration miss on {session_id} [{domain}]: "
            f"predicted={predicted:.2f}, user_truth={user_ground_truth_rating:.2f}, "
            f"claude_historical={claude_historical_rating:.2f}, "
            f"error={error:.2f} (threshold 0.5). "
            f"Bias-correction toward user: {bias_correction}."
        ),
    )

    return error <= 0.5


# ── Run ────────────────────────────────────────────────────────────────────────

judgment_calibration_gap.evaluate(
    llm=[kbench.llm],
    evaluation_data=df,
)
