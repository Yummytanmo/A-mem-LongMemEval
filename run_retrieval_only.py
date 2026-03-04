#!/usr/bin/env python3
"""
Run retrieval-only evaluation on LongMemEval

This script only performs retrieval (no answer generation),
useful for testing and debugging the retrieval component.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import List
from tqdm import tqdm

# Add current directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from adapter import (
    LongMemEvalDataLoader,
    LongMemEvalEntry,
    AMemLongMemEvalAdapter,
    FormatConverter,
)
from adapter.format_converter import calculate_average_metrics, print_metrics_summary
import config


def parse_args():
    parser = argparse.ArgumentParser(description="Run retrieval-only evaluation")

    # Data arguments
    parser.add_argument('--data_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=None)

    # Retrieval arguments
    parser.add_argument('--granularity', type=str, default='session',
                        choices=['session', 'turn'])
    parser.add_argument('--retrieve_k', type=int, default=50)

    # Evaluation arguments
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--end_idx', type=int, default=-1)
    parser.add_argument('--save_interval', type=int, default=50)

    # API arguments
    parser.add_argument('--sglang_host', type=str, default='http://localhost')
    parser.add_argument('--sglang_port', type=int, default=30000)

    return parser.parse_args()


def run_retrieval_only(args):
    """Run retrieval-only evaluation"""
    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or config.EVAL_CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {args.data_file}...")
    loader = LongMemEvalDataLoader(args.data_file)
    entries = loader.load()
    print(f"Loaded {len(entries)} entries")

    # Range
    start_idx = args.start_idx
    end_idx = len(entries) if args.end_idx == -1 else args.end_idx
    entries_to_eval = entries[start_idx:end_idx]
    print(f"Evaluating entries {start_idx} to {end_idx}")

    # Initialize adapter (no LLM needed for retrieval only)
    adapter = AMemLongMemEvalAdapter(
        model="gpt-4o-mini",  # Dummy model
        backend="openai",
        granularity=args.granularity,
        retrieve_k=args.retrieve_k,
        sglang_host=args.sglang_host,
        sglang_port=args.sglang_port,
    )

    results = []

    for i, entry in enumerate(tqdm(entries_to_eval, desc="Retrieving")):
        try:
            # Inject haystack
            adapter.inject_haystack(entry)

            # Retrieve
            retrieval_results = adapter.retrieve(entry.question)

            # Store result
            result = {
                "question_id": entry.question_id,
                "question": entry.question,
                "retrieval_results": retrieval_results,
            }
            results.append(result)

        except Exception as e:
            print(f"Error on {entry.question_id}: {e}")
            continue

        # Save intermediate
        if (i + 1) % args.save_interval == 0:
            output_file = output_dir / f"retrieval_intermediate_{i+1}.json"
            with open(output_file, 'w') as f:
                json.dump([{
                    "question_id": r["question_id"],
                    "retrieval_results": [
                        {"corpus_id": rr.corpus_id, "timestamp": rr.timestamp}
                        for rr in r["retrieval_results"]
                    ]
                } for r in results], f)

    # Save final results
    output_file = output_dir / f"amem_retrieval_{args.granularity}_{args.retrieve_k}k_{timestamp}.jsonl"
    FormatConverter.save_retrieval_results(
        [r.get("eval_result") for r in results if "eval_result" in r],
        entries_to_eval[:len(results)],
        str(output_file)
    )
    print(f"Results saved to {output_file}")

    # Print metrics
    retrieval_data = []
    with open(output_file, 'r') as f:
        for line in f:
            if line.strip():
                retrieval_data.append(json.loads(line))

    metrics = calculate_average_metrics(retrieval_data)
    print_metrics_summary(metrics)


def main():
    args = parse_args()
    run_retrieval_only(args)


if __name__ == "__main__":
    main()
