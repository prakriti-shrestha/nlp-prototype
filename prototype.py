"""
RUXAILAB NLP Engine - Proof of Concept Prototype

Tests the core theory: raw transcript -> preprocessing -> issue extraction -> heuristic mapping -> severity scoring -> structured JSON report
"""

import os
import re
import json
import argparse
import spacy
from typing import Optional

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

SEVERITY_DESCRIPTIONS = {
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
# Fast, cheap scan to flag candidate utterances before tiered extraction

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

# STEP 4 - TIERED EXTRACTION
# Confidence-tiered extraction: pattern templates -> dep parse -> unknown

nlp = spacy.load("en_core_web_sm")

TEMPLATES = [
    (r"I (couldn't|can't|cannot) find (?P<target>.+)", "navigation_difficulty", "H6"),
    (r"I (couldn't|can't|cannot) (?P<action>\w+) (?P<target>.+)", "unclear_affordance", "H4"),
    (r"I (expected|thought|assumed) (?P<target>.+?) (would|should|to)", "navigation_difficulty", "H2"),
    (r"(?P<target>.+?) (is|was|seems) (confusing|weird|unclear|strange)", "unclear_affordance", "H4"),
    (r"(nothing happened|didn't work|kept loading|no response)", "missing_feedback", "H1"),
    (r"I give up|going in circles|can't figure", "error_recovery_failure", "H9"),
]

HEURISTIC_SEVERITY = {
    "H1": "major", "H2": "minor", "H3": "major", "H4": "minor", "H6": "major", "H9": "critical",
}

def confidence_score(tier: int, target: str = None, action: str = None) -> dict:
    """
    Compute a numeric confidence score based on extraction tier and quality of recovered frame fields.
    """
    if tier == 1:
        # Penalise vague or unresolved targets.
        vague = {"it", "that", "this", "UNKNOWN", None, ""}
        target_quality = 0.0 if (not target or target.lower() in vague) else 1.0
        score = round(0.6 + 0.4 * target_quality, 2)
        label = "HIGH" if score >= 0.8 else "MEDIUM"
    elif tier == 2:
        # Score based on how many meaningful frame fields were recovered
        fields = sum([
            bool(action),
            bool(target and target.lower() not in {"it", "that", "this"}),
        ])
        score = round(0.3 + 0.2 * fields, 2)
        label = "MEDIUM" if score >= 0.4 else "LOW"
    else:
        score = 0.1
        label = "LOW"
    return {"confidence_score": score, "confidence": label}


WEAK_VERBS = {"be", "is", "are", "was", "were", "feel", "seem", "look", "get", "have", "do"}

def extract_issues_tiered(flagged_turns: list[dict], verbose: bool = False) -> list[dict]:
    issues = []
    for turn in flagged_turns:
        text = turn["text"]
        text_lower = text.lower()
        extracted = False

        # Tier 1: pattern templates
        for pattern, issue_type, heuristic in TEMPLATES:
            m = re.search(pattern, text_lower)
            if m:
                target = m.groupdict().get("target", "UNKNOWN") or "UNKNOWN"
                conf = confidence_score(1, target=target)
                issues.append({
                    "description": f"{issue_type.replace('_', ' ').title()} involving {target}",
                    "evidence": text,
                    "heuristic": heuristic,
                    "heuristic_name": HEURISTICS[heuristic],
                    "severity": HEURISTIC_SEVERITY.get(heuristic, "minor"),
                    "affected_component": target,
                    "issue_type": issue_type,
                    "extraction_tier": "T1_pattern",
                    **conf,
                    "recommendation": f"Review {target} for {issue_type.replace('_', ' ')} issues.",
                    "task": turn.get("task", "Unknown"),
                })
                extracted = True
                break

        if extracted:
            continue

        # Tier 2: dependency parse
        # Filters weak verbs and prefers noun chunks over single tokens
        doc = nlp(text)
        action, target, outcome = None, None, None

        for token in doc:
            # Skip weak verbs that produce meaningless descriptions
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                if token.lemma_ not in WEAK_VERBS:
                    action = token.lemma_
            # Prefer noun chunks over bare tokens for richer targets
            if token.dep_ in ("dobj", "pobj"):
                candidate = token.text
                for chunk in doc.noun_chunks:
                    if token in chunk:
                        candidate = chunk.text
                        break
                # Reject pronouns and very short targets
                if candidate.lower() not in {"it", "that", "this", "he", "she"} and len(candidate) > 2:
                    if not target or len(candidate) > len(target):
                        target = candidate
            if token.dep_ == "conj" and token.head.dep_ == "ROOT":
                outcome = token.text

        # Only accept the frame if we have a meaningful action + at least one other field
        # If action is missing or only a weak verb was found, fall through to Tier 3
        if action and (target or outcome):
            conf = confidence_score(2, action=action, target=target)
            issues.append({
                "description": f"User encountered issue during '{action}' on '{target or outcome}'",
                "evidence": text,
                "heuristic": "H6",
                "heuristic_name": HEURISTICS["H6"],
                "severity": "minor",
                "affected_component": target or "UNKNOWN",
                "issue_type": "unclassified",
                "extraction_tier": "T2_depparse",
                **conf,
                "recommendation": f"Review '{target or outcome}' for usability issues.",
                "task": turn.get("task", "Unknown"),
            })
            continue

        # Tier 3: explicit unknown
        # Reached when both pattern match and dep parse failed or produced weak results
        conf = confidence_score(3)
        issues.append({
            "description": "Potential usability issue detected — extraction inconclusive",
            "evidence": text,
            "heuristic": "UNKNOWN",
            "heuristic_name": "Requires manual review",
            "severity": "minor",
            "affected_component": "UNKNOWN",
            "issue_type": "unknown",
            "extraction_tier": "T3_unknown",
            **conf,
            "recommendation": "Manual review required.",
            "task": turn.get("task", "Unknown"),
        })

        if verbose:
            last = issues[-1]
            print(f"[{last['task'][:35]}] → {last['extraction_tier']} | {last['confidence']}")
            print(f"Evidence: \"{text[:80]}\"")

    return issues

# STEP 5 - REPORT ASSEMBLY
# Combine everything into a structed JSON report

def assemble_report(
    issues: list[dict],
    turns: list[dict],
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
        "issues": issues,
    }

# MAIN

def run_pipeline(filepath: Optional[str] = None, verbose: bool = False):
    print("-----------------------------------------")
    print("RUXAILAB NLP Engine — Prototype Run")
    print("-----------------------------------------\n")
 
    # Step 1: Load
    print("[ 1/4 ] Loading transcript...")
    transcript = load_transcript(filepath)
    source = filepath or "sample_transcript.txt"
    print(f"Loaded {len(transcript)} characters from {source}")
 
    # Step 2: Preprocess
    print("[ 2/4 ] Parsing speaker turns...")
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
    print("[ 3/4 ] Running rule-based signal scan (Pass 1)...")
    flagged = rule_based_scan(turns)
    print(f"{len(flagged)} / {len(participant_turns)} participant turns flagged as candidate issues")
 
    if verbose and flagged:
        print("\n-- FLAGGED TURNS -----------------------------------------")
        for f in flagged:
            print(f"[{f['task'][:40]}] \"{f['text'][:80]}...\"")
        print("------------------------------------------------------------\n")
 
    # Step 4: Pass 2 Tiered extraction
    print("[ 4/4 ] Extracting issues via tiered pipeline (Pass 2)...")
    issues = extract_issues_tiered(flagged, verbose=verbose)
    print(f"{len(issues)} usability issues extracted")
 
    # Assemble report
    report = assemble_report(issues, turns, source)
 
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
