"""
Configuration for A-mem LongMemEval evaluation
"""

import os

# =============================================================================
# LongMemEval Data Paths
# =============================================================================
LONGMEMEVAL_ROOT = "/mnt/petrelfs/wangwenxuan/code/LongMemEval"
DATA_FILES = {
    "s": os.path.join(LONGMEMEVAL_ROOT, "data", "longmemeval_s_cleaned.json"),
    "m": os.path.join(LONGMEMEVAL_ROOT, "data", "longmemeval_m_cleaned.json"),
    "oracle": os.path.join(LONGMEMEVAL_ROOT, "data", "longmemeval_oracle.json"),
}

# =============================================================================
# A-mem Core Path
# =============================================================================
AMEM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_LAYER_PATH = os.path.join(AMEM_ROOT, "memory_layer.py")

# =============================================================================
# LLM Configuration
# =============================================================================
LLM_CONFIG = {
    # Backend: "openai", "sglang", or "ollama"
    "backend": "openai",

    # Model name
    "model": "gpt-4o-mini",

    # OpenAI settings
    "openai_api_key": os.getenv("OPENAI_PROXY_API_KEY"),
    "openai_base_url": os.getenv("PROXY_BASE_URL"),

    # SGLang settings (if backend is "sglang")
    "sglang_host": "http://localhost",
    "sglang_port": 30000,

    # Ollama settings (if backend is "ollama")
    "ollama_host": "http://localhost:11434",
}

# =============================================================================
# Memory System Configuration
# =============================================================================
MEMORY_CONFIG = {
    # Embedding model for retrieval
    "embedding_model": "all-MiniLM-L6-v2",

    # Evolution threshold
    "evolution_threshold": 100,
}

# =============================================================================
# Retrieval Configuration
# =============================================================================
RETRIEVAL_CONFIG = {
    # Granularity: "session" or "turn"
    "granularity": "session",

    # Number of memories to retrieve
    "top_k": 50,

    # Alpha for hybrid retrieval (if using HybridRetriever)
    "alpha": 0.5,
}

# =============================================================================
# Generation Configuration
# =============================================================================
GENERATION_CONFIG = {
    # Use Chain of Thought reasoning
    "use_cot": False,

    # Maximum tokens for generation
    "max_tokens": 500,

    # Temperature for generation
    "temperature": 0,

    # Format: "json" or "nl" (natural language)
    "history_format": "nl",

    # Only include user turns (not assistant responses)
    "user_only": False,
}

# =============================================================================
# Evaluation Configuration
# =============================================================================
EVAL_CONFIG = {
    # Output directory for results
    "output_dir": os.path.join(os.path.dirname(__file__), "results"),

    # Cache directory for memory states
    "cache_dir": os.path.join(os.path.dirname(__file__), "cache"),

    # Enable progress bar
    "show_progress": True,

    # Save intermediate results every N questions
    "save_interval": 10,

    # Resume from previous run if interrupted
    "enable_resume": True,
}

# =============================================================================
# Prompt Templates
# =============================================================================
PROMPT_TEMPLATES = {
    "answer_generation": """I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.

History Chats:

{context}

Current Date: {question_date}
Question: {question}
Answer:""",

    "answer_generation_cot": """I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.

History Chats:

{context}

Current Date: {question_date}
Question: {question}
Answer (step by step):""",

    "session_format": """### Session {session_num}:
Session Date: {date}
Session Content:
{content}""",

    "turn_format": """{role}: {content}""",
}


def get_llm_config():
    """Get LLM configuration"""
    return LLM_CONFIG.copy()


def get_memory_config():
    """Get memory system configuration"""
    return MEMORY_CONFIG.copy()


def get_retrieval_config():
    """Get retrieval configuration"""
    return RETRIEVAL_CONFIG.copy()


def get_generation_config():
    """Get generation configuration"""
    return GENERATION_CONFIG.copy()


def get_eval_config():
    """Get evaluation configuration"""
    return EVAL_CONFIG.copy()
