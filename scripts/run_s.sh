#!/bin/bash
# Run A-mem evaluation on LongMemEval-S (small scale)

# Configuration
DATA_FILE="/mnt/petrelfs/share_data/sunhaoyu/agent_memory_1/datasets/longmemeval-cleaned/longmemeval_s_cleaned.json"
OUTPUT_DIR="./results"
MODEL="gpt-4o-mini"
BACKEND="openai"
GRANULARITY="session"
RETRIEVE_K=10

# Create output directory
mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "A-mem LongMemEval-S Evaluation"
echo "=========================================="
echo "Data: $DATA_FILE"
echo "Model: $MODEL"
echo "Backend: $BACKEND"
echo "Granularity: $GRANULARITY"
echo "Retrieve K: $RETRIEVE_K"
echo "=========================================="

# Run evaluation
python -u run_evaluation.py \
    --data_file $DATA_FILE \
    --output_dir $OUTPUT_DIR \
    --model $MODEL \
    --backend $BACKEND \
    --granularity $GRANULARITY \
    --retrieve_k $RETRIEVE_K \
    --save_interval 10 \
    --num_workers 8 \
    --resume_from ./results/amem_results_session_10k_20260302_140940.jsonl

echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
