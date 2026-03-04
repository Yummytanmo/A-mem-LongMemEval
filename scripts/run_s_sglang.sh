#!/bin/bash
# Run A-mem evaluation using SGLang backend

# Configuration
DATA_FILE="/mnt/petrelfs/wangwenxuan/code/LongMemEval/data/longmemeval_s_cleaned.json"
OUTPUT_DIR="./results"
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"  # Change to your model
BACKEND="sglang"
GRANULARITY="session"
RETRIEVE_K=50
SGLANG_HOST="http://localhost"
SGLANG_PORT=30000

# Create output directory
mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "A-mem LongMemEval-S Evaluation (SGLang)"
echo "=========================================="
echo "Data: $DATA_FILE"
echo "Model: $MODEL"
echo "Backend: $BACKEND"
echo "SGLang: $SGLANG_HOST:$SGLANG_PORT"
echo "Granularity: $GRANULARITY"
echo "Retrieve K: $RETRIEVE_K"
echo "=========================================="

# Check if SGLang server is running
echo "Checking SGLang server..."
curl -s $SGLANG_HOST:$SGLANG_PORT/health || {
    echo "ERROR: SGLang server not responding at $SGLANG_HOST:$SGLANG_PORT"
    echo "Please start the SGLang server first:"
    echo "  python -m sglang.launch_server --model-path $MODEL --port $SGLANG_PORT"
    exit 1
}

# Run evaluation
python run_evaluation.py \
    --data_file $DATA_FILE \
    --output_dir $OUTPUT_DIR \
    --model $MODEL \
    --backend $BACKEND \
    --granularity $GRANULARITY \
    --retrieve_k $RETRIEVE_K \
    --sglang_host $SGLANG_HOST \
    --sglang_port $SGLANG_PORT \
    --save_interval 10

echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
