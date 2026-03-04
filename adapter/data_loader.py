"""
LongMemEval Data Loader

This module handles loading and parsing LongMemEval data format.
"""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from pathlib import Path


@dataclass
class Turn:
    """Represents a single turn in a conversation"""
    role: str  # "user" or "assistant"
    content: str
    has_answer: Optional[bool] = None  # Only present in answer sessions


@dataclass
class Session:
    """Represents a conversation session"""
    session_id: str
    date: str
    turns: List[Turn]

    def get_user_turns(self) -> List[Turn]:
        """Get only user turns"""
        return [t for t in self.turns if t.role == "user"]

    def get_text(self, include_assistant: bool = True) -> str:
        """Convert session to text format"""
        lines = []
        for turn in self.turns:
            if include_assistant or turn.role == "user":
                lines.append(f"{turn.role}: {turn.content}")
        return "\n".join(lines)


@dataclass
class LongMemEvalEntry:
    """Represents a single evaluation entry in LongMemEval"""
    question_id: str
    question_type: str  # e.g., "single-session-user", "multi-session", etc.
    question: str
    answer: str
    question_date: str

    # Haystack (all sessions to search through)
    haystack_session_ids: List[str] = field(default_factory=list)
    haystack_dates: List[str] = field(default_factory=list)
    haystack_sessions: List[List[Dict]] = field(default_factory=list)

    # Answer location (ground truth)
    answer_session_ids: List[str] = field(default_factory=list)

    def get_haystack_sessions_parsed(self) -> List[Session]:
        """Parse haystack sessions into Session objects"""
        sessions = []
        for session_id, date, turns_data in zip(
            self.haystack_session_ids,
            self.haystack_dates,
            self.haystack_sessions
        ):
            turns = []
            for turn_data in turns_data:
                turn = Turn(
                    role=turn_data["role"],
                    content=turn_data["content"],
                    has_answer=turn_data.get("has_answer")
                )
                turns.append(turn)
            sessions.append(Session(
                session_id=session_id,
                date=date,
                turns=turns
            ))
        return sessions

    def get_answer_sessions(self) -> List[str]:
        """Get session IDs that contain the answer"""
        return self.answer_session_ids

    def is_abstention(self) -> bool:
        """Check if this is an abstention question (unanswerable)"""
        return "_abs" in self.question_id

    @classmethod
    def from_dict(cls, data: Dict) -> 'LongMemEvalEntry':
        """Create LongMemEvalEntry from dictionary"""
        return cls(
            question_id=data["question_id"],
            question_type=data["question_type"],
            question=data["question"],
            answer=data["answer"],
            question_date=data["question_date"],
            haystack_session_ids=data.get("haystack_session_ids", []),
            haystack_dates=data.get("haystack_dates", []),
            haystack_sessions=data.get("haystack_sessions", []),
            answer_session_ids=data.get("answer_session_ids", []),
        )


class LongMemEvalDataLoader:
    """Data loader for LongMemEval benchmark"""

    def __init__(self, data_path: str):
        """
        Initialize data loader.

        Args:
            data_path: Path to LongMemEval JSON data file
        """
        self.data_path = Path(data_path)
        self._data: Optional[List[Dict]] = None
        self._entries: Optional[List[LongMemEvalEntry]] = None

    def load(self) -> List[LongMemEvalEntry]:
        """Load and parse all entries from the data file"""
        if self._entries is not None:
            return self._entries

        if self._data is None:
            self._load_raw_data()

        self._entries = [
            LongMemEvalEntry.from_dict(item)
            for item in self._data
        ]
        return self._entries

    def _load_raw_data(self):
        """Load raw JSON data"""
        with open(self.data_path, 'r') as f:
            content = f.read()

        # Try loading as JSON array first
        try:
            self._data = json.loads(content)
        except json.JSONDecodeError:
            # Try loading as JSONL
            self._data = [
                json.loads(line)
                for line in content.strip().split('\n')
                if line.strip()
            ]

    def get_entry(self, index: int) -> LongMemEvalEntry:
        """Get a specific entry by index"""
        entries = self.load()
        return entries[index]

    def get_entries_by_type(self, question_type: str) -> List[LongMemEvalEntry]:
        """Filter entries by question type"""
        entries = self.load()
        return [e for e in entries if e.question_type == question_type]

    def get_question_types(self) -> List[str]:
        """Get all unique question types in the dataset"""
        entries = self.load()
        return list(set(e.question_type for e in entries))

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        entries = self.load()

        stats = {
            "total_entries": len(entries),
            "question_types": {},
            "abstention_count": 0,
            "avg_haystack_sessions": 0,
            "avg_answer_sessions": 0,
        }

        total_haystack = 0
        total_answer = 0

        for entry in entries:
            # Count by type
            qtype = entry.question_type
            stats["question_types"][qtype] = stats["question_types"].get(qtype, 0) + 1

            # Count abstentions
            if entry.is_abstention():
                stats["abstention_count"] += 1

            # Average lengths
            total_haystack += len(entry.haystack_session_ids)
            total_answer += len(entry.answer_session_ids)

        stats["avg_haystack_sessions"] = total_haystack / len(entries) if entries else 0
        stats["avg_answer_sessions"] = total_answer / len(entries) if entries else 0

        return stats

    def __len__(self) -> int:
        """Get number of entries"""
        return len(self.load())

    def __iter__(self):
        """Iterate over entries"""
        return iter(self.load())


def print_dataset_stats(data_path: str):
    """Print statistics for a LongMemEval dataset"""
    loader = LongMemEvalDataLoader(data_path)
    stats = loader.get_statistics()

    print(f"\n{'='*60}")
    print(f"LongMemEval Dataset Statistics")
    print(f"{'='*60}")
    print(f"File: {data_path}")
    print(f"Total entries: {stats['total_entries']}")
    print(f"Abstention questions: {stats['abstention_count']}")
    print(f"Avg haystack sessions: {stats['avg_haystack_sessions']:.1f}")
    print(f"Avg answer sessions: {stats['avg_answer_sessions']:.1f}")
    print(f"\nQuestion Types:")
    for qtype, count in sorted(stats['question_types'].items()):
        pct = count / stats['total_entries'] * 100
        print(f"  {qtype}: {count} ({pct:.1f}%)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print_dataset_stats(sys.argv[1])
