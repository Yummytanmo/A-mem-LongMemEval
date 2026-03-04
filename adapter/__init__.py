"""
A-mem LongMemEval Adapter Package

This package provides adapters to run A-mem on the LongMemEval benchmark.
"""

from .data_loader import LongMemEvalDataLoader, LongMemEvalEntry, Session, Turn
from .memory_adapter import AMemLongMemEvalAdapter, RetrievalResult, EvaluationResult, OracleRetriever
from .format_converter import FormatConverter

# Also expose memory system components for direct use
from memory_system import (
    AgenticMemorySystem,
    LLMController,
    MemoryNote,
    SimpleEmbeddingRetriever,
    HybridRetriever,
)

__all__ = [
    # Data loading
    'LongMemEvalDataLoader',
    'LongMemEvalEntry',
    'Session',
    'Turn',
    # Memory adapter
    'AMemLongMemEvalAdapter',
    'RetrievalResult',
    'EvaluationResult',
    'OracleRetriever',
    # Format converter
    'FormatConverter',
    # Memory system (for direct use if needed)
    'AgenticMemorySystem',
    'LLMController',
    'MemoryNote',
    'SimpleEmbeddingRetriever',
    'HybridRetriever',
]
