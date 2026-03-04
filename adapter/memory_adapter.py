"""
A-mem Memory Adapter for LongMemEval

This module provides the core adapter that bridges A-mem memory system
with LongMemEval benchmark format.
"""

import os
import sys
import pickle
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import json

# Import from local memory_system module
from memory_system import (
    AgenticMemorySystem,
    LLMController,
    MemoryNote,
    SimpleEmbeddingRetriever
)

from .data_loader import LongMemEvalEntry, Session, Turn


@dataclass
class RetrievalResult:
    """Represents a retrieval result"""
    corpus_id: str
    text: str
    timestamp: str
    score: float = 0.0


@dataclass
class EvaluationResult:
    """Represents a complete evaluation result for one question"""
    question_id: str
    question_type: str
    question: str
    answer: str  # Ground truth
    hypothesis: str  # Model prediction
    retrieval_results: List[RetrievalResult]
    context_used: str
    metrics: Dict[str, Any] = None


class AMemLongMemEvalAdapter:
    """
    Adapter to run A-mem on LongMemEval benchmark.

    This class:
    1. Injects LongMemEval sessions into A-mem memory system
    2. Performs retrieval using A-mem's retriever
    3. Generates answers using A-mem's LLM controller
    4. Formats output compatible with LongMemEval evaluation
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        backend: str = "openai",
        granularity: str = "session",
        retrieve_k: int = 50,
        evolution_threshold: int = 100,
        embedding_model: str = "all-MiniLM-L6-v2",
        use_cot: bool = False,
        user_only: bool = False,
        # OpenAI settings
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        # SGLang settings
        sglang_host: str = "http://localhost",
        sglang_port: int = 30000,
    ):
        """
        Initialize the adapter.

        Args:
            model: LLM model name
            backend: LLM backend ("openai", "sglang")
            granularity: "session" or "turn"
            retrieve_k: Number of memories to retrieve
            evolution_threshold: Threshold for triggering consolidation
            embedding_model: Embedding model for retrieval
            use_cot: Use chain-of-thought prompting
            user_only: Only include user turns in context
        """
        self.model = model
        self.backend = backend
        self.granularity = granularity
        self.retrieve_k = retrieve_k
        self.evolution_threshold = evolution_threshold
        self.embedding_model = embedding_model
        self.use_cot = use_cot
        self.user_only = user_only

        # Store settings for creating memory systems
        self.api_key = api_key
        self.api_base = api_base
        self.sglang_host = sglang_host
        self.sglang_port = sglang_port

        # LLM Controller for answer generation
        print(f"[DEBUG] Initializing LLM Controller (backend={backend}, model={model})...")
        self.llm_controller = LLMController(
            backend=backend,
            model=model,
            api_key=api_key,
            api_base=api_base,
            sglang_host=sglang_host,
            sglang_port=sglang_port,
        )
        print(f"[DEBUG] LLM Controller initialized successfully!")

        # Memory system will be created per entry
        self.memory_system: Optional[AgenticMemorySystem] = None
        print(f"[DEBUG] Adapter initialization complete (memory system will be created per entry)")

    def _create_memory_system(self) -> AgenticMemorySystem:
        """Create a fresh memory system for a new entry"""
        return AgenticMemorySystem(
            model_name=self.embedding_model,
            llm_backend=self.backend,
            llm_model=self.model,
            evo_threshold=self.evolution_threshold,
            api_key=self.api_key,
            api_base=self.api_base,
            sglang_host=self.sglang_host,
            sglang_port=self.sglang_port,
        )

    def _session_to_text(self, session: Session, include_assistant: bool = True) -> str:
        """Convert a session to text format for memory storage"""
        lines = []
        for turn in session.turns:
            if include_assistant or turn.role == "user":
                lines.append(f"{turn.role}: {turn.content}")
        return "\n".join(lines)

    def _turn_to_text(self, turn: Turn) -> str:
        """Convert a turn to text format"""
        return f"{turn.role}: {turn.content}"

    def load_cache(self, cache_dir: str, entry_idx: int) -> bool:
        """
        Load cached memories for a specific entry.

        Args:
            cache_dir: Directory containing cache files
            entry_idx: Index of the entry

        Returns:
            True if cache was loaded successfully, False otherwise
        """
        memory_cache_file = os.path.join(cache_dir, f"memory_cache_entry_{entry_idx}.pkl")
        retriever_cache_file = os.path.join(cache_dir, f"retriever_cache_entry_{entry_idx}.pkl")
        retriever_cache_embeddings_file = os.path.join(cache_dir, f"retriever_cache_embeddings_entry_{entry_idx}.npy")

        if not os.path.exists(memory_cache_file):
            return False

        try:
            # Create memory system first
            self.memory_system = self._create_memory_system()

            # Load cached memories
            with open(memory_cache_file, 'rb') as f:
                cached_memories = pickle.load(f)

            # Restore memories to memory system
            self.memory_system.memories = cached_memories

            # Restore memory_to_corpus mapping
            self.memory_system.memory_to_corpus = {}
            for memory_id, memory in cached_memories.items():
                if memory.corpus_id:
                    self.memory_system.memory_to_corpus[memory_id] = memory.corpus_id

            # Restore retriever
            if os.path.exists(retriever_cache_file) and os.path.exists(retriever_cache_embeddings_file):
                self.memory_system.retriever = self.memory_system.retriever.load(
                    retriever_cache_file, retriever_cache_embeddings_file
                )
            else:
                # Rebuild retriever from memories
                self.memory_system.retriever = SimpleEmbeddingRetriever.load_from_local_memory(
                    cached_memories, self.embedding_model
                )

            print(f"Loaded cached memories for entry {entry_idx}: {len(cached_memories)} memories")
            return True

        except Exception as e:
            print(f"Error loading cache for entry {entry_idx}: {e}")
            self.memory_system = None
            return False

    def save_cache(self, cache_dir: str, entry_idx: int):
        """
        Save memories to cache for a specific entry.

        Args:
            cache_dir: Directory to save cache files
            entry_idx: Index of the entry
        """
        if self.memory_system is None:
            return

        os.makedirs(cache_dir, exist_ok=True)

        memory_cache_file = os.path.join(cache_dir, f"memory_cache_entry_{entry_idx}.pkl")
        retriever_cache_file = os.path.join(cache_dir, f"retriever_cache_entry_{entry_idx}.pkl")
        retriever_cache_embeddings_file = os.path.join(cache_dir, f"retriever_cache_embeddings_entry_{entry_idx}.npy")

        # Save memories
        with open(memory_cache_file, 'wb') as f:
            pickle.dump(self.memory_system.memories, f)

        # Save retriever state
        self.memory_system.retriever.save(retriever_cache_file, retriever_cache_embeddings_file)

        print(f"Saved cache for entry {entry_idx}: {len(self.memory_system.memories)} memories")

    def inject_haystack(self, entry: LongMemEvalEntry):
        """
        Inject haystack sessions into the memory system.

        This clears the previous memory and loads all haystack sessions.
        """
        # Create fresh memory system
        self.memory_system = self._create_memory_system()

        sessions = entry.get_haystack_sessions_parsed()

        for session in sessions:
            if self.granularity == "session":
                # Add entire session as one memory
                text = self._session_to_text(session, include_assistant=not self.user_only)
                if text.strip():
                    memory_id = self.memory_system.add_note(
                        text,
                        time=session.date,
                        corpus_id=session.session_id  # Store original corpus_id
                    )

            elif self.granularity == "turn":
                # Add each turn as separate memory
                for i, turn in enumerate(session.turns):
                    if self.user_only and turn.role != "user":
                        continue

                    text = self._turn_to_text(turn)
                    if text.strip():
                        turn_id = f"{session.session_id}_{i+1}"
                        memory_id = self.memory_system.add_note(
                            text,
                            time=session.date,
                            corpus_id=turn_id  # Store original corpus_id
                        )

    def retrieve(self, question: str, k: Optional[int] = None) -> List[RetrievalResult]:
        """
        Retrieve relevant memories for a question.

        Args:
            question: The question to retrieve context for
            k: Number of results (defaults to self.retrieve_k)

        Returns:
            List of RetrievalResult objects
        """
        if self.memory_system is None:
            raise ValueError("No memory system initialized. Call inject_haystack first.")

        k = k or self.retrieve_k

        # Get memories using A-mem's retriever
        # find_related_memories returns (memory_str, indices)
        _, indices = self.memory_system.find_related_memories(question, k=k)
        all_memories = list(self.memory_system.memories.values())

        results = []
        seen_corpus_ids = set()

        for idx in indices:
            if idx < len(all_memories):
                memory = all_memories[idx]
                # Get corpus_id from memory
                corpus_id = memory.corpus_id or self.memory_system.get_corpus_id_for_memory(memory.id)

                if corpus_id and corpus_id not in seen_corpus_ids:
                    results.append(RetrievalResult(
                        corpus_id=corpus_id,
                        text=memory.content,
                        timestamp=memory.timestamp,
                    ))
                    seen_corpus_ids.add(corpus_id)

        return results[:k]

    def format_context(
        self,
        retrieval_results: List[RetrievalResult],
        history_format: str = "nl"
    ) -> str:
        """
        Format retrieval results into context string.

        Args:
            retrieval_results: List of retrieval results
            history_format: "nl" for natural language, "json" for JSON format

        Returns:
            Formatted context string
        """
        if not retrieval_results:
            return ""

        context_parts = []

        for i, result in enumerate(retrieval_results, 1):
            if history_format == "json":
                context_parts.append(json.dumps({
                    "session_date": result.timestamp,
                    "content": result.text
                }))
            else:  # nl format
                context_parts.append(
                    f"\n### Session {i}:\n"
                    f"Session Date: {result.timestamp}\n"
                    f"Session Content:\n{result.text}\n"
                )

        return "\n".join(context_parts)

    def generate_answer(
        self,
        question: str,
        context: str,
        question_date: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """
        Generate an answer using the LLM.

        Args:
            question: The question to answer
            context: The retrieved context
            question_date: The date of the question
            temperature: Generation temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated answer
        """
        if self.use_cot:
            prompt = f"""Based on the following chat history, answer the question directly and concisely.

History Chats:

{context}

Current Date: {question_date}
Question: {question}

Answer:"""
        else:
            prompt = f"""Based on the following chat history, answer the question directly and concisely.

History Chats:

{context}

Current Date: {question_date}
Question: {question}

Instructions:
- Output ONLY the direct answer. No JSON, no markdown, no explanations.

Answer:"""

        try:
            response = self.llm_controller.llm.get_completion(
                prompt,
                response_format=None,  # Plain text response
                temperature=temperature,
            )
        except Exception as e:
            print(f"Warning: LLM completion failed: {e}")
            response = ""

        return response.strip() if response else ""

    def evaluate_entry(self, entry: LongMemEvalEntry, skip_inject: bool = False) -> EvaluationResult:
        """
        Evaluate a single LongMemEval entry.

        This performs the full pipeline:
        1. Inject haystack sessions (if skip_inject=False)
        2. Retrieve relevant memories
        3. Generate answer
        4. Return results

        Args:
            entry: LongMemEval entry to evaluate
            skip_inject: Skip haystack injection (if already loaded from cache)

        Returns:
            EvaluationResult with all information
        """
        # Step 1: Inject haystack (if not already loaded from cache)
        if not skip_inject:
            self.inject_haystack(entry)

        # Step 2: Retrieve
        retrieval_results = self.retrieve(entry.question)

        # Step 3: Format context
        context = self.format_context(retrieval_results)

        # Step 4: Generate answer
        hypothesis = self.generate_answer(
            question=entry.question,
            context=context,
            question_date=entry.question_date,
        )

        return EvaluationResult(
            question_id=entry.question_id,
            question_type=entry.question_type,
            question=entry.question,
            answer=entry.answer,
            hypothesis=hypothesis,
            retrieval_results=retrieval_results,
            context_used=context,
        )


class OracleRetriever:
    """
    Oracle retriever that returns ground truth sessions.
    Used as a baseline for upper-bound performance.
    """

    def retrieve(self, entry: LongMemEvalEntry, k: int = 50) -> List[RetrievalResult]:
        """
        Retrieve the ground truth answer sessions first.

        Args:
            entry: LongMemEval entry
            k: Number of results

        Returns:
            Ground truth sessions followed by other sessions
        """
        sessions = entry.get_haystack_sessions_parsed()

        answer_sessions = set(entry.answer_session_ids)
        correct = []
        incorrect = []

        for session in sessions:
            result = RetrievalResult(
                corpus_id=session.session_id,
                text=session.get_text(include_assistant=True),
                timestamp=session.date,
            )

            # Check if this is an answer session
            is_answer = session.session_id in answer_sessions
            if not is_answer:
                # Also check with answer/noans variants
                is_answer = any(
                    session.session_id.replace("answer", "noans") in answer_sessions,
                    session.session_id.replace("noans", "answer") in answer_sessions
                )

            if is_answer:
                correct.append(result)
            else:
                incorrect.append(result)

        # Return correct first, then incorrect
        return (correct + incorrect)[:k]
