"""
RUXAILAB NLP Engine - Proof of Concept Prototype

Tests the core theory: raw transcript -> preprocessing -> issue extraction -> heuristic mapping -> severity scoring -> structured JSON report
"""

import os
import re
import json
import argparse
from typing import Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Constants

HEURISTICS = {
    "H1": "Visibility of system status",
    "H2": "Match between system and the real world",
    "H3": "User control and freedom",
    "H4": "Consistency and standards",
    "H5": "Error prevention",
    "H6": "Recognition rather than recall",
    "H7": "Flexibility and efficiency of use",
    "H8": "Aesthetic and minimalist design",
    "H9": "Help users recognize, diagnose, and recover from errors",
    "H10": "Help and documentation",
}

SEVERITY_DESCIPTIONS = {
    "critical": "Prevents task completion - user cannot proceed",
    "major": "Significant difficulty or delay - user struggles badly",
    "minor": "Minor confusion or inconvenience - user recovers",
    "cosmetic": "Aesthetic issue - does not affect usability",
}

# STEP 1 - INGESTION
# Load transcript from file or use built-in sample

def load_transcript(filepath: Optional[str] = None) -> str:
    if filepath:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    
    default = os.path.join(os.path.dirname(__file__), "sample_transcript.txt")
    if os.path.exists(default):
        with open(default, "r", encoding="utf-8") as f:
            return f.read()
        
    raise FileNotFoundError("No transcript file found. Pass --file or add sample_transcript.txt")

# STEP 2 - PREPROCESSING
# Split into speaker turns and task segments
# Filter to participant speech only for issue extraction

def parse_speaker_turns(transcript: str) -> list[dict]:
    """
        Split transcript into structured speaker turns.
        Returns list of: {speaker, text, turn_index}
        Handles: PARTICIPANT:, MODERATOR:, TASK N:, free form paragraphs.
    """

    turns = []
    lines = transcript.strip().split("\n")
    current_speaker = "UNKNOWN"
    current_text = []
    turn_index = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Task boundary - treat as metadata turn
        task_match = re.match(r"^(TASK\s+\d+[:\.].*)", line, re.IGNORECASE)
        if task_match:
            if current_text:
                turns.append({
                    "speaker": current_speaker,
                    "text": " ".join(current_text).strip(),
                    "turn_index": turn_index,
                })
                turn_index += 1
                current_text = []
            
            turns.append({
                "speaker": "TASK",
                "text": task_match.group(1).strip(),
                "turn_index": turn_index,
            })
            turn_index += 1
            current_speaker = "UNKNOWN"
            continue

        # Speaker prefix line 
        speaker_match = re.match(r"^(PARTICIPANT|MODERATOR|USER|EVALUATOR)[:\s]+(.*)", line, re.IGNORECASE)
        if speaker_match:
            if current_text:
                turns.append({
                    "speaker": current_speaker,
                    "text": " ".join(current_text).strip(),
                    "turn_index": turn_index,
                })
                turn_index += 1
                current_text = []
            
            current_speaker = speaker_match.group(1).upper()
            rest = speaker_match.group(2).strip()
            if rest:
                current_text.append(rest)
        
        else:
            current_text.append(line)
        
    if current_text:
        turns.append({
            "speaker": current_speaker,
            "text": " ".join(current_text).strip(),
            "turn_index": turn_index,
        })

    return turns

def get_current_task(turns: list[dict], up_to_index: int) -> str:
    """Find the most recent TASK label before this turn."""

    for turn in reversed(turns[:up_to_index]):
        if turn["speaker"] == "TASK":
            return turn["text"]
        
    return "Unknown task"

# STEP 3 - PASS 1 : RULE-BASED SIGNAL SCAN
# Fast, cheap scan to flag candidate utterances before LLM call
# Reduces tokens sent to GPT-4

# Patterns that signal potential usability issues
FRUSTRATION_PATTERNS = [
    r"\b(confused?|confusing|frustrat\w+|annoying|annoyed)\b",
    r"\b(give up|given up|can'?t find|can'?t see|don'?t see)\b",
    r"\b(going in circles|stuck|lost|no idea)\b",
    r"\b(weird|strange|odd|doesn'?t make sense)\b",
]
 
EXPECTATION_GAP_PATTERNS = [
    r"\b(i (thought|expected|assumed|figured|would expect))\b",
    r"\b(should(n'?t)? (be|have))\b",
    r"\b(normally|usually|typically).{0,30}(would|should|expect)\b",
    r"\b(makes (no|more) sense)\b",
]
 
TASK_FAILURE_PATTERNS = [
    r"\b(i('?ll)? just|i give up|have to (call|contact|google|search))\b",
    r"\b(would('?ve)? left|would (have )?stopped)\b",
    r"\b(can'?t (figure|work) (it )?out)\b",
    r"\b(no (cancel|back|undo|help|search))\b",
]
 
ALL_PATTERNS = FRUSTRATION_PATTERNS + EXPECTATION_GAP_PATTERNS + TASK_FAILURE_PATTERNS

def rule_based_scan(turns: list[dict]) -> list[dict]:
    """
        Pass 1: Flag participant turns that contain UX signal language.
        Returns only flagged participant turns with matched signals attached.
    """

    flagged = []
    for turn in turns:
        if turn["speaker"] not in ("PARTICIPANT", "USER"):
            continue
        
        text_lower = turn["text"].lower()
        matched = []
        for pattern in ALL_PATTERNS:
            if re.search(pattern, text_lower):
                matched.append(pattern)

        if matched:
            flagged.append({
                **turn, 
                "signals": matched,
                "task": get_current_task(turns, turn["turn_index"]),
            })

    return flagged

# STEP 4 - PASS 2: LLM EXTRACTION
# Send flagged chunks to GPT-4 for structured issue extraction

EXTRACTION_SYSTEM_PROMPT = """You are an expert UX researcher and usability analyst.
Your job is to extract usability issues from participant quotes in think-aloud usability tests.
 
Nielsen's 10 Heuristics for reference:
H1: Visibility of system status
H2: Match between system and the real world
H3: User control and freedom
H4: Consistency and standards
H5: Error prevention
H6: Recognition rather than recall
H7: Flexibility and efficiency of use
H8: Aesthetic and minimalist design
H9: Help users recognize, diagnose, and recover from errors
H10: Help and documentation
 
Severity scale:
- critical: prevents task completion
- major: causes significant difficulty or delay
- minor: causes minor confusion or inconvenience
- cosmetic: aesthetic issue only
 
Rules:
- Extract ONLY real usability issues, not general observations
- Each issue must be grounded in a specific evidence quote from the participant
- A single utterance can contain multiple issues — extract all of them
- Identify IMPLICIT issues too (expectation gaps, mental model mismatches)
- Respond ONLY with valid JSON, no preamble, no markdown fences
 
Output format:
{
  "issues": [
    {
      "description": "Clear one-sentence description of the usability issue",
      "evidence": "Verbatim quote from the participant that reveals this issue",
      "heuristic": "H1-H10",
      "heuristic_name": "Full heuristic name",
      "severity": "critical|major|minor|cosmetic",
      "affected_component": "Specific UI element or area (e.g. 'main navigation', 'pricing page')",
      "recommendation": "Concrete, actionable fix for this issue"
    }
  ]
}"""

def build_extraction_prompt(flagged_turns: list[dict]) -> str:
    """Build the user prompt from flagged turns, grouped by task."""
    sections = []
    for turn in flagged_turns:
        sections.append(
            f"[{turn['task']}]\n"
            f"Participant said: \"{turn['text']}\""
        )
    joined = "\n\n".join(sections)
    return (
        f"Extract all usability issues from the following participant utterances.\n\n"
        f"{joined}\n\n"
        f"Return JSON only."
    )

def extract_issues_llm(flagged_turns: list[dict], client, verbose: bool = False) -> list[dict]:
    """
    Pass 2: Call Gemini to extract structured usability issues
    from the rule-flagged participant utterances.
    """

    if not flagged_turns:
        print("No flagged turns to extract from - no issues found by rule scan.")
        return []

    prompt = build_extraction_prompt(flagged_turns)
    full_prompt = EXTRACTION_SYSTEM_PROMPT + "\n\n" + prompt

    if verbose:
        print("\n-- LLM PROMPT (user turn) ------------------------------")
        print(prompt)
        print("----------------------------------------------------------\n")

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=full_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    parsed = json.loads(response.text)
    return parsed.get("issues", [])

# STEP 5 - SENTIMENT TRAJECTORY
# Simple session-level sentiment scoring per task
# Shows which task caused the most friction

NEGATIVE_WORDS = {
    "frustrated", "confusing", "confused", "annoying", "weird", "strange",
    "lost", "stuck", "circles", "give up", "can't", "don't", "no idea",
    "expected", "assumed", "thought", "hidden", "deliberately"
}
        
def compute_sentiment_trajectory(turns: list[dict]) -> list[dict]:
    """
    Produce a per-task frustration score based on negative language density in participant utterances. Simple proxy for a real sentiment model.
    """
    task_buckets: dict[str, list[float]] = {}
    current_task = "Pre-task"
 
    for turn in turns:
        if turn["speaker"] == "TASK":
            current_task = turn["text"]
            continue
        if turn["speaker"] not in ("PARTICIPANT", "USER"):
            continue
        words = turn["text"].lower().split()
        if not words:
            continue
        hits = sum(1 for w in words if any(neg in w for neg in NEGATIVE_WORDS))
        score = round(hits / len(words), 3)  # frustration density
        task_buckets.setdefault(current_task, []).append(score)
 
    trajectory = []
    for task, scores in task_buckets.items():
        avg = round(sum(scores) / len(scores), 3) if scores else 0.0
        trajectory.append({
            "task": task,
            "frustration_score": avg,
            "label": "high" if avg > 0.08 else "medium" if avg > 0.03 else "low",
        })
    return trajectory

# STEP 6 - REPORT ASSEMBLY
# Combine everything into a structed JSON report

def assemble_report(
    issues: list[dict],
    turns: list[dict],
    trajectory: list[dict],
    source_file: str,
) -> dict:
    """
    Produce the final structured report ready for Firestore or PDF generation.
    """
    participant_turns = [t for t in turns if t["speaker"] in ("PARTICIPANT", "USER")]
    word_count = sum(len(t["text"].split()) for t in participant_turns)
 
    severity_counts = {"critical": 0, "major": 0, "minor": 0, "cosmetic": 0}
    heuristic_counts = {h: 0 for h in HEURISTICS}
 
    for issue in issues:
        sev = issue.get("severity", "minor")
        if sev in severity_counts:
            severity_counts[sev] += 1
        h = issue.get("heuristic", "")
        if h in heuristic_counts:
            heuristic_counts[h] += 1
 
    most_violated = max(heuristic_counts, key=heuristic_counts.get) if issues else None
 
    return {
        "meta": {
            "source": source_file,
            "participant_turns": len(participant_turns),
            "participant_word_count": word_count,
            "total_issues_found": len(issues),
        },
        "summary": {
            "severity_breakdown": severity_counts,
            "heuristic_breakdown": {k: v for k, v in heuristic_counts.items() if v > 0},
            "most_violated_heuristic": most_violated,
            "most_violated_heuristic_name": HEURISTICS.get(most_violated, "") if most_violated else "",
        },
        "sentiment_trajectory": trajectory,
        "issues": issues,
    }

# MAIN

def run_pipeline(filepath: Optional[str] = None, verbose: bool = False):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found in .env")
    
    client = genai.Client(api_key=api_key)
 
    print("-----------------------------------------")
    print("RUXAILAB NLP Engine — Prototype Run")
    print("-----------------------------------------\n")
 
    # Step 1: Load
    print("[ 1/5 ] Loading transcript...")
    transcript = load_transcript(filepath)
    source = filepath or "sample_transcript.txt"
    print(f"Loaded {len(transcript)} characters from {source}")
 
    # Step 2: Preprocess
    print("[ 2/5 ] Parsing speaker turns...")
    turns = parse_speaker_turns(transcript)
    participant_turns = [t for t in turns if t["speaker"] in ("PARTICIPANT", "USER")]
    task_turns = [t for t in turns if t["speaker"] == "TASK"]
    print(f"{len(turns)} total turns | {len(participant_turns)} participant | {len(task_turns)} tasks")
 
    if verbose:
        print("\n-- PARSED TURNS -----------------------------------------")
        for t in turns:
            print(f"[{t['speaker']}] {t['text'][:80]}{'...' if len(t['text']) > 80 else ''}")
        print("-----------------------------------------------------------\n")
 
    # Step 3: Pass 1 rule scan
    print("[ 3/5 ] Running rule-based signal scan (Pass 1)...")
    flagged = rule_based_scan(turns)
    print(f"{len(flagged)} / {len(participant_turns)} participant turns flagged as candidate issues")
 
    if verbose and flagged:
        print("\n-- FLAGGED TURNS -----------------------------------------")
        for f in flagged:
            print(f"[{f['task'][:40]}] \"{f['text'][:80]}...\"")
        print("------------------------------------------------------------\n")
 
    # Step 4: Pass 2 LLM extraction
    print("[ 4/5 ] Extracting issues via GPT-4 (Pass 2)...")
    issues = extract_issues_llm(flagged, client, verbose=verbose)
    print(f"{len(issues)} usability issues extracted")
 
    # Step 5: Sentiment trajectory
    print("[ 5/5 ] Computing sentiment trajectory...")
    trajectory = compute_sentiment_trajectory(turns)
    for t in trajectory:
        bar = "█" * int(t["frustration_score"] * 300)
        print(f"{t['task'][:45]:<45}  [{t['label']:6}]  {bar}")
 
    # Assemble report
    report = assemble_report(issues, turns, trajectory, source)
 
    # Print summary
    print("\n---------------------------------------")
    print("RESULTS SUMMARY")
    print("-----------------------------------------")
    print(f"Total issues found:  {len(issues)}")
    sev = report["summary"]["severity_breakdown"]
    print(f"Critical: {sev['critical']}  Major: {sev['major']}  Minor: {sev['minor']}  Cosmetic: {sev['cosmetic']}")
    if report["summary"]["most_violated_heuristic"]:
        print(f"Most violated: {report['summary']['most_violated_heuristic']} — {report['summary']['most_violated_heuristic_name']}")
 
    print("\n  Issues found:")
    for i, issue in enumerate(issues, 1):
        print(f"\n [{i}] {issue.get('heuristic', '?')} | {issue.get('severity', '?').upper()}")
        print(f"{issue.get('description', '')}")
        print(f"Evidence: \"{issue.get('evidence', '')[:100]}\"")
        print(f"Fix: {issue.get('recommendation', '')}")
 
    # Save JSON output
    output_path = os.path.join(os.path.dirname(__file__), "report_output.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report saved → {output_path}")
    print("---------------------------------------\n")
 
    return report
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RUXAILAB NLP Engine Prototype")
    parser.add_argument("--file", type=str, help="Path to transcript file (default: sample_transcript.txt)")
    parser.add_argument("--verbose", action="store_true", help="Print intermediate pipeline steps")
    args = parser.parse_args()
 
    run_pipeline(filepath=args.file, verbose=args.verbose)
