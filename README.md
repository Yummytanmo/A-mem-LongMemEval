# A-mem LongMemEval Evaluation

This project adapts the A-mem memory system for evaluation on the LongMemEval benchmark.

## Overview

LongMemEval is a comprehensive benchmark for evaluating long-term memory capabilities of chat assistants. This adapter allows A-mem to be evaluated on LongMemEval without modifying the core A-mem codebase.

## Directory Structure

```
eval_longmemeval/
├── README.md                    # This file
├── config.py                    # Configuration settings
├── adapter/
│   ├── __init__.py
│   ├── data_loader.py          # Load LongMemEval data
│   ├── memory_adapter.py       # Core adapter for A-mem
│   └── format_converter.py     # Output format conversion
├── run_evaluation.py            # Main evaluation script
├── run_retrieval_only.py        # Retrieval-only evaluation
├── scripts/
│   ├── run_s.sh                 # Small scale evaluation
│   ├── run_m.sh                 # Medium scale evaluation
│   └── run_oracle.sh            # Oracle baseline
└── results/                     # Output directory
```

## Prerequisites

1. A-mem core code (../memory_layer.py)
2. LongMemEval data files (typically in /path/to/LongMemEval/data/)
3. Required Python packages (see requirements)

```bash
pip install sentence-transformers rank-bm25 openai tqdm numpy scikit-learn
```

## Quick Start

### 1. Run Full Evaluation (Retrieval + Generation)

```bash
# Small scale (longmemeval_s)
python run_evaluation.py \
    --data_file /path/to/LongMemEval/data/longmemeval_s_cleaned.json \
    --output_dir ./results \
    --model gpt-4o-mini \
    --backend openai \
    --granularity session \
    --retrieve_k 50

# Medium scale (longmemeval_m)
python run_evaluation.py \
    --data_file /path/to/LongMemEval/data/longmemeval_m_cleaned.json \
    --output_dir ./results \
    --model gpt-4o-mini \
    --backend openai \
    --granularity session \
    --retrieve_k 50
```

### 2. Run Retrieval Only

```bash
python run_retrieval_only.py \
    --data_file /path/to/LongMemEval/data/longmemeval_s_cleaned.json \
    --output_dir ./results \
    --granularity session \
    --retrieve_k 50
```

### 3. Evaluate Results with LongMemEval Tools

After running evaluation, use the official LongMemEval evaluation scripts:

```bash
# QA Evaluation
cd /path/to/LongMemEval/src/evaluation
python evaluate_qa.py gpt-4o /path/to/results/amem_results.jsonl /path/to/LongMemEval/data/longmemeval_s_cleaned.json
```

## Configuration

Edit `config.py` to customize:

- LLM backend (openai, sglang, ollama)
- Model name
- SGLang server settings
- Retrieval parameters
- Memory evolution settings

## Key Features

### Memory Injection Strategies

1. **Session-level**: Each entire session is added as one memory
2. **Turn-level**: Each user turn is added as a separate memory

### Retrieval Metrics

- Recall@k (k=1,3,5,10,30,50)
- NDCG@k
- Session and turn level metrics

### Answer Generation

- Context-aware prompt engineering
- Support for different question types
- CoT (Chain of Thought) support

## Notes

1. **Memory Evolution**: Memory evolution is always enabled (same as original A-mem behavior).

2. **Caching**: Results are cached to allow resuming interrupted evaluations.

3. **API Costs**: The evaluation requires LLM API calls for both memory processing and answer generation.

## Citation

If you use this evaluation, please cite both A-mem and LongMemEval:

```bibtex
@misc{longmemeval2024,
  title={LongMemEval: Benchmarking Long-term Memory of LLM-powered Conversational Agents},
  author={...}
}
```
