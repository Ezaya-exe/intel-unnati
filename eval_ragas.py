    #!/usr/bin/env python3
"""
RAGAS Evaluation Script for NCERT Doubt Solver
Uses RAGAS 0.2.x API to compute reference-free metrics.

Usage:
    python eval_ragas.py                 # full 50 questions
    python eval_ragas.py -n 5            # quick test with 5 questions
"""
import sys
import io
import json
import time
import os
import argparse
from collections import defaultdict
from pathlib import Path

# Force UTF-8 on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from core.doubt_solver import NCERTDoubtSolver

# Paths
EVAL_DATASET_PATH = Path(__file__).parent / "data" / "evaluation" / "eval_dataset.json"
RAGAS_CSV = Path(__file__).parent / "data" / "evaluation" / "ragas_scores.csv"
RAGAS_JSON = Path(__file__).parent / "data" / "evaluation" / "ragas_summary.json"

# Config
SLEEP_BETWEEN_QUESTIONS = int(os.environ.get(
    "EVAL_SLEEP_BETWEEN_QUESTIONS",
    "2" if os.environ.get("GENERATION_PROVIDER", "groq").lower() == "airouter" else "20",
))
JUDGE_PROVIDER = os.environ.get(
    "RAGAS_JUDGE_PROVIDER", os.environ.get("GENERATION_PROVIDER", "groq")
).lower()


def create_judge_llm():
    """Create a RAGAS judge from Groq or an OpenAI-compatible AIRouter endpoint."""
    if JUDGE_PROVIDER == "airouter":
        model = os.environ.get(
            "RAGAS_JUDGE_MODEL", os.environ.get("AIROUTER_MODEL", "tencent/hy4-flash")
        )
        api_key = os.environ.get("AIROUTER_API_KEY")
        if not api_key:
            raise ValueError("AIROUTER_API_KEY is required when RAGAS_JUDGE_PROVIDER=airouter")
        return model, ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=os.environ.get("AIROUTER_BASE_URL", "https://api.airouter.in/v1"),
            temperature=0.0,
            max_tokens=8192,
            reasoning_effort="none",
        )
    if JUDGE_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        model = os.environ.get("RAGAS_JUDGE_MODEL", "openai/gpt-oss-20b")
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required when RAGAS_JUDGE_PROVIDER=groq")
        return model, ChatGroq(
            model=model,
            groq_api_key=api_key,
            temperature=0.0,
            max_tokens=4096,
            reasoning_effort="low" if "gpt-oss" in model.lower() else None,
        )
    raise ValueError("RAGAS_JUDGE_PROVIDER must be 'groq' or 'airouter'")


def load_dataset():
    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def select_stratified_questions(questions, limit):
    """Round-robin grade/subject groups so small batches cover more of the corpus."""
    groups = defaultdict(list)
    for entry in questions:
        groups[(str(entry.get("grade", "unknown")), str(entry.get("subject", "unknown")))].append(entry)
    selected = []
    depth = 0
    while len(selected) < limit:
        added = False
        for key in sorted(groups):
            if depth < len(groups[key]):
                selected.append(groups[key][depth])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def run_pipeline(solver, entry):
    """Run pipeline on one question, return question/answer/contexts."""
    result = solver.ask(
        question=entry["question"],
        grade=entry.get("grade"),
        subject=entry.get("subject"),
        language=entry.get("language"),
        n_context_chunks=5,
        include_retrieved_contexts=True,
    )

    return {
        "question": entry["question"],
        "answer": result["answer"],
        "contexts": result["retrieved_contexts"],
        "ground_truth": ", ".join(entry.get("expected_keywords", [])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num", type=int, default=None,
                        help="Number of questions to evaluate (default: all)")
    parser.add_argument("--stratified", action="store_true",
                        help="Round-robin across grade/subject groups and save separate stratified result files")
    parser.add_argument("--ids", nargs="+", metavar="ID",
                        help="Evaluate only these question IDs and save to focused result files")
    parser.add_argument("--score-existing", action="store_true",
                        help="Re-score saved answers from ragas_scores.csv without rerunning the RAG pipeline")
    parser.add_argument("--faithfulness-only", action="store_true",
                        help="Re-score faithfulness only and preserve any existing relevancy scores")
    args = parser.parse_args()
    if args.ids:
        csv_path = RAGAS_CSV.with_name("ragas_scores_focused.csv")
        json_path = RAGAS_JSON.with_name("ragas_summary_focused.json")
    else:
        csv_path = RAGAS_CSV.with_name("ragas_scores_stratified.csv") if args.stratified else RAGAS_CSV
        json_path = RAGAS_JSON.with_name("ragas_summary_stratified.json") if args.stratified else RAGAS_JSON

    print("=" * 70)
    print("RAGAS EVALUATION")
    print("=" * 70)
    print(f"Judge provider: {JUDGE_PROVIDER}")
    print()

    if args.score_existing:
        import ast
        import pandas as pd
        if not csv_path.exists():
            raise FileNotFoundError(f"No saved evaluation records found at {csv_path}")
        existing = pd.read_csv(csv_path)
        required = ["user_input", "retrieved_contexts", "response"]
        missing = [column for column in required if column not in existing.columns]
        if missing:
            raise ValueError(f"Saved scores are missing required columns: {missing}")
        existing = existing[required].where(existing[required].notna(), "")
        existing["retrieved_contexts"] = existing["retrieved_contexts"].apply(
            lambda value: ast.literal_eval(value) if isinstance(value, str) and value.startswith("[") else [str(value)]
        )
        dataset = Dataset.from_pandas(existing, preserve_index=False)
        print(f"Loaded {len(dataset)} saved answers for rescoring.\n")
    else:
        questions = load_dataset()
        if args.ids:
            requested_ids = set(args.ids)
            questions = [entry for entry in questions if entry.get("id") in requested_ids]
            found_ids = {entry.get("id") for entry in questions}
            missing_ids = requested_ids - found_ids
            if missing_ids:
                raise ValueError(f"Unknown evaluation question IDs: {', '.join(sorted(missing_ids))}")
        if args.stratified:
            questions = select_stratified_questions(questions, args.num or len(questions))
            print("Grade/subject coverage:", sorted({(q.get("grade"), q.get("subject")) for q in questions}))
        elif args.num:
            questions = questions[:args.num]
        print(f"Loaded {len(questions)} questions.\n")

        print("Initializing solver...")
        solver = NCERTDoubtSolver()
        print("✓ Ready.\n")

        print("Warming up...")
        try:
            solver.ask("What is photosynthesis?", grade=10, subject="Science")
        except Exception:
            pass

        print(f"\nCollecting responses (with {SLEEP_BETWEEN_QUESTIONS}s sleep between)...\n")
        records = []
        for i, entry in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {entry['question'][:60]}")
            try:
                rec = run_pipeline(solver, entry)
                records.append(rec)
                print(f"    ✓ answer: {len(rec['answer'])} chars, contexts: {len(rec['contexts'])}")
            except Exception as e:
                print(f"    ❌ {e}")

            if i < len(questions):
                time.sleep(SLEEP_BETWEEN_QUESTIONS)

        if not records:
            raise RuntimeError("No RAG responses were collected; cannot evaluate.")
        print(f"\n✓ Collected {len(records)} records.\n")
        dataset = Dataset.from_list(records)

    # Judge LLM + embeddings
    judge_model_name, judge_chat_model = create_judge_llm()
    print(f"Judge model: {judge_model_name}")
    judge_llm = LangchainLLMWrapper(judge_chat_model)

    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    
    # RAGAS run config — critical for Groq
    config = RunConfig(
        timeout=120,
        max_retries=5,
        max_workers=1,
    )

    # Both metrics use the retrieved contexts and generated response. A
    # strictness of one keeps relevance judging within Groq's request limits.
    relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings, strictness=1)
    faithfulness = Faithfulness(llm=judge_llm)
    print("Running RAGAS evaluation...\n")
    metrics = [faithfulness] if args.faithfulness_only else [faithfulness, relevancy]
    result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=judge_llm,
    embeddings=judge_embeddings,
    run_config=config,
    raise_exceptions=False,
    )

    # Save
    df = result.to_pandas()
    if args.faithfulness_only:
        import pandas as pd
        prior_scores = pd.read_csv(csv_path)
        if len(prior_scores) != len(df):
            raise ValueError("Faithfulness-only result count differs from saved score rows")
        prior_scores["faithfulness"] = df["faithfulness"].to_numpy()
        df = prior_scores
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"✓ Saved per-question to {csv_path}")

    summary = {
        "num_questions": int(len(df)),
        "complete": True,
        "generation_provider": os.environ.get("GENERATION_PROVIDER", "groq").lower(),
        "generation_model": os.environ.get(
            "AIROUTER_MODEL" if os.environ.get("GENERATION_PROVIDER", "groq").lower() == "airouter" else "GROQ_MODEL",
            "unknown",
        ),
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": judge_model_name,
    }
    for metric in ["faithfulness", "answer_relevancy"]:
        if metric not in df.columns:
            summary["complete"] = False
            summary[metric] = None
            summary[f"{metric}_scored"] = 0
            continue
        scored = int(df[metric].notna().sum())
        summary[f"{metric}_scored"] = scored
        if scored == len(df):
            summary[metric] = round(float(df[metric].mean()), 4)
        else:
            summary["complete"] = False
            summary[metric] = None
            summary[f"{metric}_partial_mean"] = round(float(df[metric].mean()), 4) if scored else None

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print
    print("\n" + "=" * 70)
    print("RAGAS SUMMARY")
    print("=" * 70)
    if not summary["complete"]:
        print(f"  INCOMPLETE: RAGAS scores available for fewer than {len(df)} questions.")
    for k in ["faithfulness", "answer_relevancy"]:
        v = summary[k]
        if v is None:
            print(f"  {k:22s} incomplete ({summary[f'{k}_scored']}/{len(df)} scored)")
            continue
        if v != v:   # NaN check
            print(f"  {k:22s} NaN")
            continue
        bar = "█" * int(v * 30)
        print(f"  {k:22s} {v:.3f}  {bar}")
    print("=" * 70)
    print(f"\n✓ Summary: {json_path}")


if __name__ == "__main__":
    main()
