#!/bin/bash
# Run A-mem evaluation on LongMemEval-S with turn-level granularity

# Configuration
DATA_FILE="/mnt/petrelfs/wangwenxuan/code/LongMemEval/data/longmemeval_s_cleaned.json"
OUTPUT_DIR="./results"
MODEL="gpt-4o-mini"
BACKEND="openai"
GRANULARITY="turn"
RETRIEVE_K=50

# Create output directory
mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "A-mem LongMemEval-S Evaluation (Turn-level)"
echo "=========================================="
echo "Data: $DATA_FILE"
echo "Model: $MODEL"
echo "Backend: $BACKEND"
echo "Granularity: $GRANULARITY"
echo "Retrieve K: $RETRIEVE_K"
echo "=========================================="

# Run evaluation
python run_evaluation.py \
    --data_file $DATA_FILE \
    --output_dir $OUTPUT_DIR \
    --model $MODEL \
    --backend $BACKEND \
    --granularity $GRANULARITY \
    --retrieve_k $RETRIEVE_K \
    --save_interval 10

echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
