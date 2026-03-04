"""
Format Converter for LongMemEval

This module handles conversion between A-mem output format and
LongMemEval expected input format for evaluation.
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np

from .data_loader import LongMemEvalEntry
from .memory_adapter import EvaluationResult, RetrievalResult


class FormatConverter:
    """Converts between different output formats"""

    @staticmethod
    def evaluation_result_to_qa_format(result: EvaluationResult) -> Dict[str, str]:
        """
        Convert EvaluationResult to LongMemEval QA evaluation format.

        Expected format:
        {
            "question_id": "...",
            "hypothesis": "..."
        }
        """
        return {
            "question_id": result.question_id,
            "hypothesis": result.hypothesis,
        }

    @staticmethod
    def evaluation_result_to_retrieval_format(
        result: EvaluationResult,
        entry: LongMemEvalEntry
    ) -> Dict[str, Any]:
        """
        Convert EvaluationResult to LongMemEval retrieval log format.

        Expected format:
        {
            "question_id": "...",
            "question_type": "...",
            "question": "...",
            "answer": "...",
            "question_date": "...",
            "haystack_dates": [...],
            "haystack_sessions": [...],
            "haystack_session_ids": [...],
            "answer_session_ids": [...],
            "retrieval_results": {
                "query": "...",
                "ranked_items": [
                    {
                        "corpus_id": "...",
                        "text": "...",
                        "timestamp": "..."
                    },
                    ...
                ],
                "metrics": {
                    "session": {...},
                    "turn": {...}
                }
            }
        }
        """
        # Calculate retrieval metrics
        correct_docs = set(entry.answer_session_ids)
        ranked_ids = [r.corpus_id for r in result.retrieval_results]
        corpus_ids = ranked_ids.copy()

        metrics = {
            "session": {},
            "turn": {}
        }

        # Calculate metrics for different k values
        for k in [1, 3, 5, 10, 30, 50]:
            recall_any, recall_all, ndcg = evaluate_retrieval(
                list(range(len(ranked_ids))),  # rankings (indices)
                list(correct_docs),
                ranked_ids,
                k=k
            )
            metrics["session"][f"recall_any@{k}"] = recall_any
            metrics["session"][f"recall_all@{k}"] = recall_all
            metrics["session"][f"ndcg_any@{k}"] = ndcg

        return {
            "question_id": result.question_id,
            "question_type": result.question_type,
            "question": result.question,
            "answer": result.answer,
            "question_date": result.question_date,
            "haystack_dates": entry.haystack_dates,
            "haystack_sessions": entry.haystack_sessions,
            "haystack_session_ids": entry.haystack_session_ids,
            "answer_session_ids": entry.answer_session_ids,
            "retrieval_results": {
                "query": result.question,
                "ranked_items": [
                    {
                        "corpus_id": r.corpus_id,
                        "text": r.text,
                        "timestamp": r.timestamp
                    }
                    for r in result.retrieval_results
                ],
                "metrics": metrics
            }
        }

    @staticmethod
    def save_qa_results(
        results: List[EvaluationResult],
        output_path: str
    ):
        """
        Save results in LongMemEval QA format (JSONL).

        Args:
            results: List of evaluation results
            output_path: Path to output file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for result in results:
                qa_format = FormatConverter.evaluation_result_to_qa_format(result)
                f.write(json.dumps(qa_format) + '\n')

    @staticmethod
    def save_retrieval_results(
        results: List[EvaluationResult],
        entries: List[LongMemEvalEntry],
        output_path: str
    ):
        """
        Save results in LongMemEval retrieval log format (JSONL).

        Args:
            results: List of evaluation results
            entries: Corresponding LongMemEval entries
            output_path: Path to output file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for result, entry in zip(results, entries):
                retrieval_format = FormatConverter.evaluation_result_to_retrieval_format(
                    result, entry
                )
                f.write(json.dumps(retrieval_format) + '\n')

    @staticmethod
    def load_qa_results(file_path: str) -> List[Dict[str, str]]:
        """Load QA results from JSONL file"""
        results = []
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        return results


def dcg(relevances: List[float], k: int) -> float:
    """Discounted Cumulative Gain at k."""
    relevances = np.asfarray(relevances)[:k]
    if relevances.size:
        return relevances[0] + np.sum(relevances[1:] / np.log2(np.arange(2, relevances.size + 1)))
    return 0.0


def ndcg(rankings: List[int], correct_docs: List[str], corpus_ids: List[str], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    relevances = [1 if doc_id in correct_docs else 0 for doc_id in corpus_ids]
    sorted_relevances = [relevances[idx] for idx in rankings[:k]]
    ideal_relevance = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal_relevance, k)
    actual_dcg = dcg(sorted_relevances, k)
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_retrieval(
    rankings: List[int],
    correct_docs: List[str],
    corpus_ids: List[str],
    k: int = 10
) -> tuple:
    """
    Evaluate retrieval performance.

    Args:
        rankings: List of indices (sorted by relevance)
        correct_docs: List of correct document IDs
        corpus_ids: List of all corpus IDs
        k: Number of results to consider

    Returns:
        Tuple of (recall_any, recall_all, ndcg_score)
    """
    recalled_docs = set(corpus_ids[idx] for idx in rankings[:k] if idx < len(corpus_ids))

    # Handle answer/noans ID variants
    correct_set = set()
    for doc in correct_docs:
        correct_set.add(doc)
        if "answer" in doc:
            correct_set.add(doc.replace("answer", "noans"))
        if "noans" in doc:
            correct_set.add(doc.replace("noans", "answer"))

    recall_any = float(any(doc in recalled_docs for doc in correct_set))
    recall_all = float(all(doc in recalled_docs for doc in correct_set))
    ndcg_score = ndcg(rankings, list(correct_set), corpus_ids, k)

    return recall_any, recall_all, ndcg_score


def calculate_average_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate average metrics across all results.

    Args:
        results: List of retrieval result dictionaries

    Returns:
        Dictionary of averaged metrics
    """
    all_metrics = {
        "session": {},
        "turn": {}
    }

    # Collect all metric values
    for result in results:
        if "retrieval_results" not in result:
            continue
        metrics = result["retrieval_results"].get("metrics", {})

        for granularity in ["session", "turn"]:
            if granularity in metrics:
                for metric_name, value in metrics[granularity].items():
                    if metric_name not in all_metrics[granularity]:
                        all_metrics[granularity][metric_name] = []
                    all_metrics[granularity][metric_name].append(value)

    # Calculate averages
    averaged = {
        "session": {},
        "turn": {}
    }

    for granularity in ["session", "turn"]:
        for metric_name, values in all_metrics[granularity].items():
            if values:
                averaged[granularity][metric_name] = np.mean(values)

    return averaged


def print_metrics_summary(metrics: Dict[str, Dict[str, float]]):
    """Print a summary of metrics"""
    print("\n" + "=" * 60)
    print("Retrieval Metrics Summary")
    print("=" * 60)

    for granularity in ["session", "turn"]:
        print(f"\n{granularity.upper()} Level:")
        if granularity in metrics:
            for metric_name, value in sorted(metrics[granularity].items()):
                print(f"  {metric_name}: {value:.4f}")
        else:
            print("  No metrics available")

    print("=" * 60 + "\n")
