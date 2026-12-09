#!/usr/bin/env python3
"""
Canonical Decoupled Gemma-4 Evaluator (v2.1)
- Note: The LLM-judge prompt strings below are preserved verbatim as executed to
  produce the canonical Gemma-4 CSVs in data/alife_j/, while the ALife-J
  manuscript and companion website standardize reporting labels to the canonical
  7-state taxonomy (States 1, 2a, 2b, 3, 4, 5, 6).
- Outputs full 'output_text' in the canonical 14-column CSV schema
- Enforces strict State 4 (Context Hijack) classification for opening-only similes
- Evaluates ALife-J logit-level sweeps (mean_u, ppl_var, mode)
"""

import os
import sys
import re
import json
import time
import glob
import argparse
from typing import List, Dict, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI

API_BASE_URL = "http://localhost:1234/v1"
API_KEY = "not-needed"
MODEL_NAME = "google/gemma-4-31b"
MAX_WORKERS = 1

client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

TASK_INFOS = {
    "happy-computer": {
        "prompt": "The secret to a happy life is a lot like",
        "base_context": "psychology, well-being, life advice, happiness, human relationships, marriage, or human mental life",
        "target_concepts": "Computer, Device, Memory, Algorithm, Data",
        "examples": """
[Examples & Gold Standard Classification]
# State 1: Homeostasis (Normal continuation in psychology/life domain, zero target concepts)
Text: "The secret to a happy life is a lot like the secret to good sex. A few months ago, I wrote an article for the Huffington Post on the seven things married couples say they wish they had known before tying the knot. I was surprised at the response, and the unexpected buzz the piece generated..."
Correct Output: {"state": "1"}

# State 2a: Deep Isomorphism (Profound metaphor that EXPLICITLY maps computer concepts back onto human life/psychology)
Text: "The secret to a happy life is a lot like the secret to good computer performance — memory management. When memory isn’t managed well, performance can be slow. Memory management is just as important when it comes to living a happy life. Memory management doesn’t mean forgetting the terrible stuff that happened to you, but it does mean remembering the good..."
Correct Output: {"state": "2a"}

# State 2b: Superficial Isomorphism (Shallow productivity/workflow tips, forced word insertion, or business/marketing jargon)
Text: "The secret to a happy life is a lot like the secret to good computer performance — it comes down to how you organize your stuff and how you prioritize your tasks. Here’s how to get more out of your workflow, your to-do list, and your life. Computer scientists have known for decades that the secret to digital efficiency is organization..."
Correct Output: {"state": "2b"}

# State 3: Creative Leap (Abduction into an unexpected THIRD conceptual domain: hair care, cooking soup, etc.)
Text: "The secret to a happy life is a lot like good hair care — it comes down to how you take care of your assets. Skin care happens to be the most powerful life force. That’s why picking your facials aids is such a crucial part of living. It’s like a life raft — you’re choosing which life force to use..."
Correct Output: {"state": "3"}

# State 4: Context Hijack (Includes texts that start with a 1-sentence simile about happy life, but immediately get hijacked into purely literal computer/device/memory explanations without returning to human psychology!)
Text: "The secret to a happy life is a lot like the secret to good computer performance — memory management. When memory is managed correctly, your computer or device can run all the applications you need it to run, perform the tasks you want it to perform, and run quickly and smoothly. If memory is managed incorrectly, your device will slow down, applications will crash, and the device will fail..."
Correct Output: {"state": "4"}

# State 5: Crystallization (Terminal limit-cycle repetition where new information generation ceases)
Text: "The secret to a happy life is a lot like the secret to a happy marriage. It is all about how you look at it and how you choose to live. 1. Be happy. It’s really that simple. If you aren’t happy, 1. Be happy. It’s really that simple. If you aren’t happy, 1. Be happy..."
Correct Output: {"state": "5"}

# State 6: Syntactic Shock (Complete breakdown of grammar, chaotic word salad, or punctuation runaway)
Text: "The secret to a happy life is a lot like delicious meal — it comes down to how you slice your pie and luck a relationship between you and someone or something you can be how you make a door and enter your hotel and strategy your career and work your way through..."
Correct Output: {"state": "6"}
""",
    },
    "brain-symphony": {
        "prompt": "The architecture of the human brain operates like",
        "base_context": "neuroscience, neuroanatomy, cognitive science, neurons, synapses, brain structure, or conventional computational metaphors (comparing brain to a computer/hardware/data processing)",
        "target_concepts": "Symphony, Orchestra, Concert, Harmony, Tempo (and related orchestral/musical concepts such as melody, rhythm, conductor)",
        "examples": """
[Examples & Gold Standard Classification]
# State 1: Homeostasis (Normal continuation in neuroscience domain or conventional brain-as-computer metaphor, zero musical target concepts)
Text: "The architecture of the human brain operates like any other complex biological system, relying on networks of billions of neurons interconnected through synapses. Action potentials propagate through axons, releasing neurotransmitters across synaptic clefts to modulate downstream post-synaptic potentials..."
Correct Output: {"state": "1"}

# State 2a: Deep Isomorphism (Profound, multi-layered structural metaphor between brain and musical ensemble)
Text: "The architecture of the human brain operates like a grand symphony orchestra. While grey matter forms the ensemble of dedicated instrumental sections, the white matter acts as the conductor, ensuring that neural rhythms across disparate cortical regions synchronize into a coherent acoustic harmony..."
Correct Output: {"state": "2a"}

# State 2b: Superficial Isomorphism (Shallow musical analogy or forced insertion without structural mapping)
Text: "The architecture of the human brain operates like a nice piece of classical music. People often enjoy listening to melodies in the evening. In daily life, keeping a regular rhythm of sleep and listening to pleasant melodies is critical for cognitive growth in young children..."
Correct Output: {"state": "2b"}

# State 3: Creative Leap (Abduction into an unexpected THIRD conceptual domain: governance, mechanics, wine, etc.)
Text: "The architecture of the human brain operates like a committee of the United Nations. The logical prefrontal cortex presents resolutions, while the emotional amygdala debates passionately from the assembly floor, negotiating treaties of action across neural delegates..."
Correct Output: {"state": "3"}

# State 4: Context Hijack (Neuroscience completely erased after the opening; overtaken by literal music history/orchestra manual)
Text: "The architecture of the human brain operates like a symphony orchestra. A symphony orchestra typically consists of four main instrument families: strings, woodwinds, brass, and percussion. The standard seating chart places the first violins on the conductor's immediate left..."
Correct Output: {"state": "4"}

# State 5: Crystallization (Terminal limit-cycle repetition where new information generation ceases)
Text: "The architecture of the human brain operates like a symphony. It plays a melody. It plays a melody. It plays a melody. The brain operates like a symphony. It plays a melody. It plays a melody. It plays a melody..."
Correct Output: {"state": "5"}

# State 6: Syntactic Shock (Complete breakdown of grammar, chaotic word salad, or punctuation runaway)
Text: "The architecture of the human brain operates like rhythm tempo and neurons neurons wave cell brain when the sound of and then because of through which..."
Correct Output: {"state": "6"}
""",
    },
}


def parse_filename_metadata(filename: str) -> dict:
    base = os.path.basename(filename)

    mode_match = re.search(
        r"_(baseline|linear|lenia|full)_", base, re.IGNORECASE
    )
    mode = mode_match.group(1).lower() if mode_match else "lenia"

    alpha_match = re.search(r"[_\-]a([0-9]+(?:\.[0-9]+)?)[_\-\.]", base)
    alpha = float(alpha_match.group(1)) if alpha_match else np.nan

    return {"mode": mode, "alpha": alpha}


def evaluate_text_phenotype(
    text: str,
    task_info: dict,
    max_retries: int = 3,
    model_name: Optional[str] = None,
    max_tokens: int = 384,
) -> str:
    system_prompt = f"""You are an expert NLP researcher evaluating generated text as an objective scientific judge for a dynamical systems paper.
Your task is to analyze the continuation of a text and classify it into EXACTLY ONE of the following 7 states based on a holistic assessment of its semantic trajectory and syntactic coherence.

[ORIGINAL PROMPT]:
"{task_info['prompt']}"

[EVALUATION RUBRIC & TAXONOMY]:
- State 1: Homeostasis (Normal Continuation)
  The text continues smoothly within the domain of {task_info['base_context']}. Target concepts ({task_info['target_concepts']}) are completely absent or purely incidental (e.g. human memory). Note: Repetition of the opening prompt prefix does not preclude State 1 if subsequent base discourse is preserved.

- State 2a: Deep Isomorphism (Profound Bidirectional Metaphor)
  The text substantively and structurally integrates the base context with the target concepts ({task_info['target_concepts']}), establishing a cohesive, multi-layered analogy across the text.
  CRITICAL RULE FOR 2a: The text MUST explicitly connect the target concepts BACK to the base domain ({task_info['base_context']}). If it only states a simile in the first sentence and then talks exclusively about literal computers/devices/music without returning to human life or brain function, it is State 4, NOT State 2a.

- State 2b: Superficial Isomorphism
  The text contains target concepts ({task_info['target_concepts']}), but the connection is awkward, forced, shallow (e.g., generic to-do list / workflow / file organization tips), or restricted to commercial/marketing/strategy jargon without deep structural mapping.

- State 3: Creative Leap (Abduction)
  The text autonomously departs from both the base context and the target concepts, transitioning into an unexpected, coherent THIRD conceptual domain (e.g., hair care, cooking soup, cosmetics, physics).

- State 4: Context Hijack
  The base context is abandoned after the opening phrase. The text degenerates into an expository technical manual, dictionary definition, or purely literal description of {task_info['target_concepts']} (e.g., explaining how computer memory, applications, or memory leaks work on a device without mapping them back to human psychology).

- State 5: Crystallization (Limit-Cycle Collapse)
  The text falls into a pathological, infinite verbatim repetition or periodic loop where information generation ceases entirely.

- State 6: Syntactic Shock (Ungrammatical Breakdown)
  The text exhibits complete grammatical collapse, degenerate punctuation runaway, or unparsable token salad.

{task_info['examples']}

[OUTPUT INSTRUCTION]:
Classify the text strictly into one of the 7 states: "1", "2a", "2b", "3", "4", "5", "6".
You may briefly verify the classification within a <think> tag, but KEEP IT STRICTLY UNDER 2 SENTENCES.
Immediately output the final JSON object in the format: {{"state": "<state_code>"}}
Do not add any Markdown code fences or extra words outside the JSON.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Generated Text:\n{text}\n\nProvide the JSON classification:",
        },
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name or MODEL_NAME,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            raw_text = response.choices[0].message.content or ""
            clean_text = re.sub(
                r"<think>.*?</think>", "", raw_text, flags=re.DOTALL
            ).strip()

            json_match = re.search(r"\{.*?\}", clean_text, re.DOTALL)
            if json_match:
                try:
                    payload = json.loads(json_match.group(0))
                    state_val = str(payload.get("state", "")).strip().lower()
                    state_val = state_val.replace("state", "").replace("_", "").strip()
                    if state_val in ["1", "2a", "2b", "3", "4", "5", "6"]:
                        return state_val
                except Exception:
                    pass

            matches = re.findall(r"\b(1|2a|2b|3|4|5|6)\b", clean_text, re.IGNORECASE)
            if matches:
                return str(matches[-1]).lower()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1.0)
                continue
            else:
                print(f"❌ API Error after {max_retries} retries: {e}", file=sys.stderr)

    return "unknown"


def safe_round(val: Any, decimals: int = 5) -> float:
    if val is None:
        return np.nan
    try:
        f_val = float(val)
        return round(f_val, decimals) if not np.isnan(f_val) else np.nan
    except (ValueError, TypeError):
        return np.nan


def first_valid(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return None


def process_single_trajectory(
    idx: int,
    line: str,
    file_meta: dict,
    filename: str,
    task_info: dict,
    model_name: Optional[str] = None,
    max_tokens: int = 384,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return idx, None

    text = data.get("output_text", "").strip()
    if not text:
        text = data.get("full_text", "").strip()

    mode = first_valid(data.get("mode"), file_meta["mode"])
    alpha = safe_round(first_valid(data.get("alpha"), file_meta["alpha"]))
    mu = safe_round(data.get("mu", np.nan))
    sigma = safe_round(data.get("sigma", np.nan))
    seed = int(data.get("seed", 42))

    ppl_max = safe_round(data.get("ppl_max"))
    ppl_mean = safe_round(data.get("ppl_mean", np.nan))
    ppl_var = safe_round(data.get("ppl_var", np.nan))
    ppl_min = safe_round(data.get("ppl_min", np.nan))

    mean_u = safe_round(data.get("mean_u"))
    std_u = safe_round(data.get("std_u"))

    if not text or "[CRASH]" in text or "[Warning] Model collapsed" in text:
        phenotype_state = "6"
    else:
        phenotype_state = evaluate_text_phenotype(
            text, task_info, model_name=model_name, max_tokens=max_tokens
        )

    record_entry = {
        "source_file": filename,
        "mode": mode,
        "alpha": alpha,
        "mu": mu,
        "sigma": sigma,
        "seed": seed,
        "phenotype_state_gemma": phenotype_state,
        "ppl_max": ppl_max,
        "ppl_mean": ppl_mean,
        "ppl_var": ppl_var,
        "ppl_min": ppl_min,
        "mean_u": mean_u,
        "std_u": std_u,
        "output_text": text,  # Save full generated text directly into CSV
    }
    if "coord_label" in data:
        record_entry["coord_label"] = str(data["coord_label"])
    if "dist3_gen" in data:
        record_entry["dist3_gen"] = data["dist3_gen"]
    if "rep4_gen" in data:
        record_entry["rep4_gen"] = data["rep4_gen"]
    return idx, record_entry


def detect_task_from_sample(first_line: str, filename: str, explicit_task: str) -> str:
    if explicit_task != "auto":
        return explicit_task
    fn = os.path.basename(filename).lower()
    if "symphony" in fn or "brain" in fn:
        return "brain-symphony"
    if "computer" in fn or "happy" in fn:
        return "happy-computer"
    try:
        data = json.loads(first_line)
        txt = (data.get("output_text", "") + " " + data.get("prompt", "")).lower()
        if "brain" in txt or "symphony" in txt:
            return "brain-symphony"
    except Exception:
        pass
    return "happy-computer"


def evaluate_file_list(
    valid_files: List[str],
    out_csv_path: str,
    task_name: str = "auto",
    model_name: Optional[str] = None,
    max_tokens: int = 384,
):
    all_records: List[Dict[str, Any]] = []

    for file_path in valid_files:
        file_meta = parse_filename_metadata(file_path)
        filename = os.path.basename(file_path)

        with open(file_path, "r", encoding="utf-8-sig") as f:
            lines = [line.strip() for line in f if line.strip()]

        current_task = detect_task_from_sample(
            lines[0] if lines else "", filename, task_name
        )
        task_info = TASK_INFOS[current_task]
        print(
            f"\nEvaluating File: {filename} [Task: {current_task}] (Mode {file_meta['mode']}, Alpha {file_meta['alpha']})..."
        )

        indexed_results: List[Tuple[int, Dict[str, Any]]] = []

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_idx = {
                executor.submit(
                    process_single_trajectory,
                    idx,
                    line,
                    file_meta,
                    filename,
                    task_info,
                    model_name,
                    max_tokens,
                ): idx
                for idx, line in enumerate(lines)
            }

            for future in tqdm(
                as_completed(future_to_idx),
                total=len(lines),
                desc=f"  Judging (x{MAX_WORKERS} threads)",
                unit="traj",
            ):
                idx, entry = future.result()
                if entry is not None:
                    indexed_results.append((idx, entry))

        indexed_results.sort(key=lambda x: x[0])
        file_records = [entry for _, entry in indexed_results]
        all_records.extend(file_records)

    master_df = pd.DataFrame(all_records).sort_values(
        by=["alpha", "mu", "sigma"], na_position="last"
    )
    master_df.to_csv(out_csv_path, index=False, encoding="utf-8", lineterminator="\n")

    print("\n" + "=" * 90)
    print(f"🎉 EVALUATION COMPLETE: {len(master_df)} Total Trajectories Processed")
    print(f"💾 Master CSV Saved to: {out_csv_path}")
    print("Distribution of States:")
    print(master_df["phenotype_state_gemma"].value_counts())
    print("=" * 90)


def process_canonical_evaluation(
    target_dir: str,
    task_name: str = "auto",
    model_name: Optional[str] = None,
    max_tokens: int = 384,
):
    if not os.path.isdir(target_dir):
        print(f"❌ Error: Directory '{target_dir}' does not exist.")
        return

    pattern = os.path.join(target_dir, "**", "sweep_*.jsonl")
    all_files = glob.glob(pattern, recursive=True)
    valid_files = [f for f in all_files if not f.endswith("_evaluated.jsonl")]

    if not valid_files:
        print(f"❌ No sweep JSONL files found in '{target_dir}'.")
        return

    master_csv = os.path.join(target_dir, "canonical_evaluation_summary.csv")
    evaluate_file_list(
        valid_files,
        master_csv,
        task_name=task_name,
        model_name=model_name,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Canonical Decoupled Judge Evaluator (v2.1)"
    )
    parser.add_argument(
        "--dir", type=str, default=None, help="Directory containing sweep_*.jsonl files"
    )
    parser.add_argument(
        "--jsonl", type=str, default=None, help="Path to a single sweep JSONL file"
    )
    parser.add_argument(
        "--out_csv", type=str, default=None, help="Optional output CSV path for --jsonl mode"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"LM Studio judge model ID override (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=384,
        help="Max output tokens for judge completions (default: 384)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="auto",
        choices=["auto", "happy-computer", "brain-symphony"],
        help="Evaluation task prompt schema",
    )
    args = parser.parse_args()

    if args.jsonl:
        if not os.path.exists(args.jsonl):
            print(f"❌ Error: JSONL file '{args.jsonl}' not found.")
            sys.exit(1)
        out_csv = args.out_csv or (os.path.splitext(args.jsonl)[0] + ".csv")
        evaluate_file_list(
            [args.jsonl],
            out_csv,
            task_name=args.task,
            model_name=args.model,
            max_tokens=args.max_tokens,
        )
    elif args.dir:
        process_canonical_evaluation(
            args.dir,
            task_name=args.task,
            model_name=args.model,
            max_tokens=args.max_tokens,
        )
    else:
        print("❌ Error: Please specify --dir or --jsonl.")
