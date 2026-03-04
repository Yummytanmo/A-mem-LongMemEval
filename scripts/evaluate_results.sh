#!/bin/bash
# Evaluate A-mem results using LongMemEval evaluation tools

# Configuration
LONGMEMEVAL_ROOT="/mnt/petrelfs/wangwenxuan/code/LongMemEval"
RESULTS_FILE=$1
DATA_FILE=$2
METRIC_MODEL="gpt-4o-mini"

if [ -z "$RESULTS_FILE" ] || [ -z "$DATA_FILE" ]; then
    echo "Usage: ./evaluate_results.sh <results_file> <data_file>"
    echo ""
    echo "Example:"
    echo "  ./evaluate_results.sh ./results/amem_qa_session_50k_xxx.jsonl /path/to/longmemeval_s_cleaned.json"
    exit 1
fi

echo "=========================================="
echo "Evaluating A-mem Results"
echo "=========================================="
echo "Results: $RESULTS_FILE"
echo "Data: $DATA_FILE"
echo "Metric Model: $METRIC_MODEL"
echo "=========================================="

# Check if files exist
if [ ! -f "$RESULTS_FILE" ]; then
    echo "ERROR: Results file not found: $RESULTS_FILE"
    exit 1
fi

if [ ! -f "$DATA_FILE" ]; then
    echo "ERROR: Data file not found: $DATA_FILE"
    exit 1
fi

# Run evaluation
cd $LONGMEMEVAL_ROOT/src/evaluation

echo "Running QA evaluation..."
python evaluate_qa.py $METRIC_MODEL $RESULTS_FILE $DATA_FILE

echo ""
echo "Evaluation complete!"
echo "Results saved to: ${RESULTS_FILE}.eval-results-${METRIC_MODEL}"
