#!/usr/bin/env python3
"""
Run A-mem evaluation on LongMemEval benchmark

This script performs the full evaluation pipeline:
1. Load LongMemEval data
2. For each question:
   a. Inject haystack sessions into A-mem
   b. Retrieve relevant memories
   c. Generate answer
3. Save results in LongMemEval format
4. (Optional) Run evaluation using LongMemEval tools
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple
from tqdm import tqdm
import multiprocessing
from multiprocessing import get_context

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


def setup_logging(output_dir: str, log_name: str = "evaluation.log") -> logging.Logger:
    """Setup logging configuration"""
    log_path = Path(output_dir) / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("amem_eval")
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)

    # File handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def parse_args():
    parser = argparse.ArgumentParser(description="Run A-mem on LongMemEval")

    # Data arguments
    parser.add_argument(
        '--data_file', type=str, required=True,
        help='Path to LongMemEval data file (JSON)'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Output directory for results (default: ./results)'
    )

    # Model arguments
    parser.add_argument(
        '--model', type=str, default='gpt-4o-mini',
        help='LLM model name'
    )
    parser.add_argument(
        '--backend', type=str, default='openai',
        choices=['openai', 'sglang', 'ollama'],
        help='LLM backend'
    )

    # Retrieval arguments
    parser.add_argument(
        '--granularity', type=str, default='session',
        choices=['session', 'turn'],
        help='Retrieval granularity'
    )
    parser.add_argument(
        '--retrieve_k', type=int, default=50,
        help='Number of memories to retrieve'
    )

    # Memory arguments
    parser.add_argument(
        '--evolution_threshold', type=int, default=100,
        help='Evolution threshold'
    )

    # Generation arguments
    parser.add_argument(
        '--use_cot', action='store_true',
        help='Use chain-of-thought prompting'
    )
    parser.add_argument(
        '--user_only', action='store_true',
        help='Only include user turns in context'
    )
    parser.add_argument(
        '--max_tokens', type=int, default=500,
        help='Maximum tokens for generation'
    )
    parser.add_argument(
        '--temperature', type=float, default=0.0,
        help='Generation temperature'
    )

    # Evaluation arguments
    parser.add_argument(
        '--start_idx', type=int, default=0,
        help='Start index for evaluation (for resuming)'
    )
    parser.add_argument(
        '--end_idx', type=int, default=-1,
        help='End index for evaluation (-1 for all)'
    )
    parser.add_argument(
        '--save_interval', type=int, default=10,
        help='Save intermediate results every N questions'
    )
    parser.add_argument(
        '--resume_from', type=str, default=None,
        help='Resume from previous results file'
    )

    # Cache arguments
    parser.add_argument(
        '--cache_dir', type=str, default=None,
        help='Directory for caching memories (default: ./results/cache/<model>_<backend>_<granularity>)'
    )
    parser.add_argument(
        '--no_cache', action='store_true',
        help='Disable memory caching (caching is enabled by default)'
    )

    # Parallel arguments
    parser.add_argument(
        '--num_workers', type=int, default=1,
        help='Number of parallel workers (default: 1, sequential)'
    )

    # API arguments
    parser.add_argument(
        '--sglang_host', type=str, default='http://localhost',
        help='SGLang server host'
    )
    parser.add_argument(
        '--sglang_port', type=int, default=30000,
        help='SGLang server port'
    )
    parser.add_argument(
        '--api_key', type=str, default=None,
        help='OpenAI API key (default: from environment)'
    )
    parser.add_argument(
        '--api_base', type=str, default=None,
        help='OpenAI API base URL (default: from environment)'
    )

    return parser.parse_args()


class DictObject:
    """Simple wrapper to allow dict access via attributes"""
    def __init__(self, data: dict):
        for key, value in data.items():
            setattr(self, key, value)


def load_previous_results(results_file: str) -> dict:
    """Load previous results for resuming"""
    results = {}
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    # Wrap in DictObject for attribute access
                    results[data['question_id']] = DictObject(data)
    return results


def evaluate_single_entry(
    entry_idx: int,
    entry_dict: dict,
    adapter_config: dict,
    cache_dir: str,
    use_cache: bool,
) -> Tuple[int, dict]:
    """
    Evaluate a single entry (for parallel execution).

    Args:
        entry_idx: Index of the entry
        entry_dict: Entry data as dictionary
        adapter_config: Configuration for creating adapter
        cache_dir: Cache directory
        use_cache: Whether to use cache

    Returns:
        Tuple of (entry_idx, result_dict)
    """
    import sys
    import os

    # Add path for imports in subprocess
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from adapter import AMemLongMemEvalAdapter, LongMemEvalEntry

    # Reconstruct entry from dict
    entry = LongMemEvalEntry.from_dict(entry_dict)

    # Create adapter for this worker
    adapter = AMemLongMemEvalAdapter(
        model=adapter_config['model'],
        backend=adapter_config['backend'],
        granularity=adapter_config['granularity'],
        retrieve_k=adapter_config['retrieve_k'],
        evolution_threshold=adapter_config['evolution_threshold'],
        use_cot=adapter_config['use_cot'],
        user_only=adapter_config['user_only'],
        api_key=adapter_config['api_key'],
        api_base=adapter_config['api_base'],
        sglang_host=adapter_config['sglang_host'],
        sglang_port=adapter_config['sglang_port'],
    )

    try:
        # Try to load from cache first
        cache_loaded = False
        if use_cache:
            cache_loaded = adapter.load_cache(cache_dir, entry_idx)

        # If no cache, inject haystack
        if not cache_loaded:
            adapter.inject_haystack(entry)
            if use_cache:
                adapter.save_cache(cache_dir, entry_idx)

        # Evaluate entry
        result = adapter.evaluate_entry(entry, skip_inject=True)

        # Convert result to dict for serialization
        result_dict = {
            'question_id': result.question_id,
            'question_type': result.question_type,
            'question': result.question,
            'answer': result.answer,
            'hypothesis': result.hypothesis,
            'retrieval_results': [
                {
                    'corpus_id': r.corpus_id,
                    'text': r.text,
                    'timestamp': r.timestamp
                }
                for r in result.retrieval_results
            ],
            'context_used': result.context_used,
        }

        return (entry_idx, result_dict)

    except Exception as e:
        error_dict = {
            'question_id': entry.question_id,
            'error': str(e),
        }
        return (entry_idx, error_dict)


def _wrapper_evaluate_single_entry(args_tuple):
    """Wrapper function to unpack arguments for Pool.imap_unordered"""
    return evaluate_single_entry(*args_tuple)


def run_evaluation(args):
    """Main evaluation function"""
    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or config.EVAL_CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logging(output_dir, f"eval_{timestamp}.log")
    logger.info("=" * 60)
    logger.info("A-mem LongMemEval Evaluation")
    logger.info("=" * 60)
    logger.info(f"Data file: {args.data_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Backend: {args.backend}")
    logger.info(f"Granularity: {args.granularity}")
    logger.info(f"Retrieve K: {args.retrieve_k}")
    logger.info(f"Evolution threshold: {args.evolution_threshold}")
    logger.info(f"Use cache: {not args.no_cache}")
    logger.info(f"Num workers: {args.num_workers}")

    # Setup cache directory
    use_cache = not args.no_cache
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = output_dir / "cache" / f"{args.model}_{args.backend}_{args.granularity}"
    else:
        cache_dir = Path(cache_dir)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Cache directory: {cache_dir}")

    # Load data
    logger.info("Loading data...")
    loader = LongMemEvalDataLoader(args.data_file)
    entries = loader.load()
    logger.info(f"Loaded {len(entries)} entries")

    # Print dataset statistics
    stats = loader.get_statistics()
    logger.info(f"Dataset statistics: {json.dumps(stats, indent=2)}")

    # Determine evaluation range
    start_idx = args.start_idx
    end_idx = len(entries) if args.end_idx == -1 else args.end_idx
    entries_to_eval = entries[start_idx:end_idx]
    logger.info(f"Evaluating entries {start_idx} to {end_idx} ({len(entries_to_eval)} total)")

    # Initialize adapter
    logger.info("Initializing adapter (this may take a while to load embedding model)...")
    logger.info("Step 1/2: Creating LLM Controller...")
    adapter = AMemLongMemEvalAdapter(
        model=args.model,
        backend=args.backend,
        granularity=args.granularity,
        retrieve_k=args.retrieve_k,
        evolution_threshold=args.evolution_threshold,
        use_cot=args.use_cot,
        user_only=args.user_only,
        api_key=args.api_key or os.getenv("OPENAI_PROXY_API_KEY"),
        api_base=args.api_base or os.getenv("PROXY_BASE_URL"),
        sglang_host=args.sglang_host,
        sglang_port=args.sglang_port,
    )
    logger.info("Step 2/2: Adapter initialized successfully!")

    # Load previous results if resuming
    results_file = output_dir / f"amem_results_{args.granularity}_{args.retrieve_k}k_{timestamp}.jsonl"
    previous_results = {}
    if args.resume_from:
        logger.info(f"Resuming from {args.resume_from}")
        previous_results = load_previous_results(args.resume_from)
        logger.info(f"Loaded {len(previous_results)} previous results")

    # Results storage
    results: List = []
    qa_results: List = []
    retrieval_results: List = []

    # Prepare adapter config for parallel workers
    adapter_config = {
        'model': args.model,
        'backend': args.backend,
        'granularity': args.granularity,
        'retrieve_k': args.retrieve_k,
        'evolution_threshold': args.evolution_threshold,
        'use_cot': args.use_cot,
        'user_only': args.user_only,
        'api_key': args.api_key or os.getenv("OPENAI_PROXY_API_KEY"),
        'api_base': args.api_base or os.getenv("PROXY_BASE_URL"),
        'sglang_host': args.sglang_host,
        'sglang_port': args.sglang_port,
    }

    # Filter out already evaluated entries
    entries_to_process = []
    for i, entry in enumerate(entries_to_eval):
        idx = start_idx + i
        if entry.question_id in previous_results:
            logger.info(f"Skipping {entry.question_id} (already evaluated)")
            results.append(previous_results[entry.question_id])
        else:
            entries_to_process.append((idx, entry))

    logger.info(f"Starting evaluation ({len(entries_to_process)} entries to process)...")

    if args.num_workers > 1:
        # Parallel evaluation with spawn method (required for CUDA)
        logger.info(f"Using {args.num_workers} parallel workers (spawn method)")

        # Use spawn context for CUDA compatibility
        ctx = get_context('spawn')
        with ctx.Pool(processes=args.num_workers) as pool:
            # Prepare arguments for parallel processing
            tasks = [
                (idx, entry.__dict__, adapter_config, str(cache_dir), use_cache)
                for idx, entry in entries_to_process
            ]

            # Process in parallel with progress bar
            for result_idx, result_dict in tqdm(
                pool.imap_unordered(_wrapper_evaluate_single_entry, tasks),
                total=len(tasks),
                desc="Evaluating"
            ):
                try:
                    if 'error' in result_dict:
                        logger.error(f"Error evaluating entry {result_dict.get('question_id', result_idx)}: {result_dict['error']}")
                    else:
                        # Convert dict back to EvaluationResult-like object
                        from dataclasses import dataclass
                        from adapter.memory_adapter import RetrievalResult

                        @dataclass
                        class TempResult:
                            question_id: str
                            question_type: str
                            question: str
                            answer: str
                            hypothesis: str
                            retrieval_results: List
                            context_used: str

                        result = TempResult(
                            question_id=result_dict['question_id'],
                            question_type=result_dict['question_type'],
                            question=result_dict['question'],
                            answer=result_dict['answer'],
                            hypothesis=result_dict['hypothesis'],
                            retrieval_results=[RetrievalResult(**r) for r in result_dict['retrieval_results']],
                            context_used=result_dict['context_used'],
                        )
                        results.append(result)

                        logger.info(f"Completed {result.question_id}")

                except Exception as e:
                    logger.error(f"Error getting result for entry {result_idx}: {e}")

                # Save intermediate results
                if len(results) % args.save_interval == 0:
                    FormatConverter.save_qa_results(results, str(results_file))
                    logger.info(f"Saved intermediate results ({len(results)} total)")

    else:
        # Sequential evaluation (original behavior)
        for i, (idx, entry) in enumerate(tqdm(entries_to_process, desc="Evaluating")):
            try:
                # Try to load from cache first
                cache_loaded = False
                if use_cache:
                    cache_loaded = adapter.load_cache(str(cache_dir), idx)
                    if cache_loaded:
                        logger.info(f"Loaded cached memories for entry {idx}")

                # If no cache, inject haystack
                if not cache_loaded:
                    adapter.inject_haystack(entry)
                    # Save to cache if enabled
                    if use_cache:
                        adapter.save_cache(str(cache_dir), idx)

                # Evaluate entry (retrieval + generation)
                # skip_inject=True because we already injected or loaded from cache
                result = adapter.evaluate_entry(entry, skip_inject=True)
                results.append(result)

                # Log progress
                logger.info(f"\n{'='*40}")
                logger.info(f"Question {idx+1}/{len(entries)}: {entry.question_id}")
                logger.info(f"Type: {entry.question_type}")
                logger.info(f"Q: {entry.question}")
                logger.info(f"Reference: {entry.answer}")
                logger.info(f"Hypothesis: {result.hypothesis[:200]}...")
                logger.info(f"Retrieved: {len(result.retrieval_results)} sessions")

            except Exception as e:
                logger.error(f"Error evaluating {entry.question_id}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue

            # Save intermediate results
            if (i + 1) % args.save_interval == 0:
                FormatConverter.save_qa_results(results, str(results_file))
                logger.info(f"Saved intermediate results ({len(results)} total)")

    # Save final results
    logger.info("Saving final results...")

    # Save QA results (for LongMemEval evaluation)
    qa_file = output_dir / f"amem_qa_{args.granularity}_{args.retrieve_k}k_{timestamp}.jsonl"
    FormatConverter.save_qa_results(results, str(qa_file))
    logger.info(f"QA results saved to: {qa_file}")

    # Save full results (for analysis) - only for results with full data
    full_results_file = output_dir / f"amem_full_{args.granularity}_{args.retrieve_k}k_{timestamp}.json"
    full_results_data = []
    for r in results:
        # Check if result has all required attributes (not from resume)
        if hasattr(r, 'retrieval_results') and r.retrieval_results is not None:
            full_results_data.append({
                "question_id": r.question_id,
                "question_type": getattr(r, 'question_type', ''),
                "question": getattr(r, 'question', ''),
                "answer": getattr(r, 'answer', ''),
                "hypothesis": r.hypothesis,
                "retrieval_results": [
                    {
                        "corpus_id": rr.corpus_id,
                        "text": rr.text,
                        "timestamp": rr.timestamp
                    }
                    for rr in r.retrieval_results
                ],
                "context_used": getattr(r, 'context_used', '')[:1000] + "..." if len(getattr(r, 'context_used', '')) > 1000 else getattr(r, 'context_used', '')
            })
    with open(full_results_file, 'w') as f:
        json.dump(full_results_data, f, indent=2)
    logger.info(f"Full results saved to: {full_results_file} ({len(full_results_data)} entries with full data)")

    # Save retrieval log (for retrieval metrics) - only for results with retrieval data
    retrieval_file = output_dir / f"amem_retrieval_{args.granularity}_{args.retrieve_k}k_{timestamp}.jsonl"
    retrieval_results_data = []
    for r, entry in zip(results, entries_to_eval):
        if hasattr(r, 'retrieval_results') and r.retrieval_results is not None:
            retrieval_format = FormatConverter.evaluation_result_to_retrieval_format(r, entry)
            retrieval_results_data.append(retrieval_format)
    with open(retrieval_file, 'w') as f:
        for item in retrieval_results_data:
            f.write(json.dumps(item) + '\n')
    logger.info(f"Retrieval results saved to: {retrieval_file} ({len(retrieval_results_data)} entries)")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Evaluation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total questions evaluated: {len(results)}")
    logger.info(f"QA output: {qa_file}")
    logger.info(f"Retrieval output: {retrieval_file}")
    logger.info("\nTo evaluate QA performance, run:")
    logger.info(f"  cd {config.LONGMEMEVAL_ROOT}/src/evaluation")
    logger.info(f"  python evaluate_qa.py gpt-4o {qa_file} {args.data_file}")

    # Print retrieval metrics
    retrieval_data = []
    with open(retrieval_file, 'r') as f:
        for line in f:
            if line.strip():
                retrieval_data.append(json.loads(line))

    metrics = calculate_average_metrics(retrieval_data)
    print_metrics_summary(metrics)

    return results


def main():
    args = parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
