# RUXAILAB NLP Engine — Prototype

Proof of concept for the GSoC 2026 AI-Driven NLP Engine project.
Tests the full pipeline: transcript → preprocessing → issue extraction → heuristic mapping → JSON report.

## Setup

```bash
cd nlp_prototype
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Make sure your `.env` file has:
```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4
```

## Run

```bash
# Run on the included sample transcript
python prototype.py

# Run with verbose output (shows parsed turns, flagged chunks, LLM prompt)
python prototype.py --verbose

# Run on your own transcript file
python prototype.py --file path/to/your_transcript.txt
```

## Output

- Console: live pipeline progress + issue summary
- `report_output.json`: full structured report ready for Firestore

## Pipeline stages

1. **Ingestion** — loads transcript from file or uses built-in sample
2. **Preprocessing** — splits into speaker turns (PARTICIPANT / MODERATOR / TASK), identifies task boundaries
3. **Pass 1 (rule scan)** — flags participant utterances containing UX signal language (frustration, expectation gaps, task failure patterns) without calling the LLM
4. **Pass 2 (LLM extraction)** — sends only flagged turns to GPT-4 with structured output schema; extracts issues with evidence spans, heuristic mapping, severity, and recommendations
5. **Sentiment trajectory** — estimates frustration density per task to show which part of the session caused most friction
6. **Report assembly** — structured JSON with summary stats, per-heuristic breakdown, and full issue list

## Transcript format

The transcript parser handles:
- `PARTICIPANT: text` / `MODERATOR: text` speaker prefixes
- `TASK 1: description` task labels
- Free-form paragraphs (treated as continuation of previous speaker)

## What this proves

- Two-pass architecture works: rule scan reduces LLM calls significantly
- Speaker-aware parsing correctly isolates participant speech from moderator prompts
- GPT-4 reliably extracts implicit issues (expectation gaps, mental model mismatches) — not just explicit complaints
- Evidence spans are preserved verbatim for auditability (XAI requirement)
- Structured JSON output is Firestore-ready