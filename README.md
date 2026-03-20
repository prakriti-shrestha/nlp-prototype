# UXLens NLP Engine — Prototype

Proof of concept for my GSoC 2026 proposal: AI-Driven NLP Engine for Usability Test Results Analysis (RUXAILAB / Uramaki Labs).

Demonstrates the core idea: usability test transcripts → confidence-tiered semantic frame extraction → heuristic-mapped JSON report. No external API calls. Runs entirely locally.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt`:
```
spacy>=3.7.0
python-dotenv>=1.0.0
```

## Run

```bash
# Run on the included sample transcript
python prototype.py

# Show extraction detail per turn (tier used, confidence score, evidence)
python prototype.py --verbose

# Run on your own transcript file
python prototype.py --file path/to/transcript.txt
```

## Output

- Console: pipeline progress, tier breakdown, per-issue summary
- `report_output.json`: full structured report with semantic frames, confidence scores, heuristic mappings — Firestore-ready

## How the pipeline works

### 1. Transcript parsing
Splits raw text into structured speaker turns. Handles `PARTICIPANT:` / `MODERATOR:` prefixes, `TASK N:` boundary markers, and free-form continuation lines. Moderator turns are filtered out before extraction — only participant speech is analysed.

### 2. Behavioral signal gate
Scans participant turns for interaction breakdown patterns across four families:
- **Action breakdowns** — "nothing happened", "I tried to... but..."
- **Search / navigation failure** — "can't find", "going in circles"
- **Expectation gaps** — "I expected", "I thought", "should be"
- **Task failure** — "I give up", "would have left"

Frustration cues ("confusing", "weird") are secondary signal — they support detection but don't drive it. 10% of unflagged turns are sampled to catch implicit issues that don't use overt breakdown language.

### 3. Confidence-tiered extraction
Each flagged turn is processed through three tiers, escalating only when the cheaper tier fails:

| Tier | Method | Confidence | When used |
|------|--------|------------|-----------|
| T1 | Regex pattern templates | HIGH (0.6–1.0) | Common think-aloud patterns: "I can't find X", "X is confusing" |
| T2 | spaCy dependency parse | MEDIUM (0.3–0.5) | Well-formed sentences with clear verb-object structure |
| T3 | Keyword fallback | LOW (0.2) | Fragmented speech where T1 and T2 both fail |

T3 is not a blank unknown — it uses UI component keywords ("button", "menu", "settings") and action keywords ("click", "find", "submit") to populate a partial frame. A partial frame is more useful than silence.

Confidence is a numeric score, not just a label — the final report shows both.

### 4. Heuristic mapping
Each extracted frame maps deterministically to Nielsen's heuristics via a lookup table. No model inference at this step. The mapping is:

| Issue type | Primary heuristic |
|------------|------------------|
| Navigation difficulty | H6 Recognition over recall |
| Expectation mismatch | H2 Match with real world |
| Unclear affordance | H4 Consistency and standards |
| Missing system feedback | H1 Visibility of status |
| Error recovery failure | H9 Error recovery |

### 5. Report assembly
Produces structured JSON with:
- Per-tier extraction breakdown (how many frames came from T1 / T2 / T3)
- Severity distribution and heuristic breakdown
- Full frame list with evidence spans, confidence scores, and recommendations

## Transcript format

```
MODERATOR: Thanks for joining today. We'll ask you to complete a few tasks.

TASK 1: Find the pricing page and select a plan.

PARTICIPANT: I'm looking for pricing but I don't see it in the nav...

MODERATOR: Take your time.

PARTICIPANT: Oh wait, it's under "Company"? That's really weird.
```

Supported prefixes: `PARTICIPANT`, `MODERATOR`, `USER`, `EVALUATOR`. Task markers: `TASK N:` or `TASK N.`. Continuation lines (no prefix) are appended to the current speaker's turn.

## What this proves

The prototype demonstrates the three core claims of the proposal:

1. **Rule-first extraction works on real transcript data.** The signal gate correctly identifies interaction breakdowns without any model inference, and T1 pattern templates cover the most common think-aloud patterns with HIGH confidence.

2. **Tiered escalation produces honest uncertainty.** Frames extracted via T2 dep parse carry MEDIUM confidence scores; T3 keyword fallback frames carry LOW confidence and are flagged for manual review. The system never produces a confident-looking output on weak evidence.

3. **The output is Firestore-ready.** Every frame in `report_output.json` matches the `nlp_analyses` Firestore schema described in the proposal — `extraction_tier`, `confidence_score`, `heuristic`, `severity`, `evidence`, `affected_component`, `recommendation`, `task`.

## Known limitations of the prototype

- T2 dep parse descriptions are generic ("User attempted 'find' on 'pricing page'") — the full system replaces these with structured semantic frames using the complete `{goal, action, target, issue_type, outcome}` schema
- No cross-participant clustering — that requires Sentence-BERT + DBSCAN across multiple session inputs, which is Layer 5 of the full architecture
- No behavioral signals (learnability / efficiency / error burden) — those are computed at the aggregation layer, not per-turn
- BART-MNLI (the full system's T3 fallback) is not included — the keyword fallback here is a lightweight stand-in that demonstrates the fallback concept without the 1.6GB model dependency