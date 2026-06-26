"""
agent/retriever.py
Manages the Q&A retrieval and interview progress state.
Does not talk to any API. Pure Python state management.
"""

import sys
import os

# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.questions import QUESTIONS


class QARetriever:
    """
    Tracks interview progress and returns the right Q&A reference.

    State it holds:
    - current_index: which question we're on (0-based)
    - follow_up_count: how many follow-ups asked for current question
    - asked_ids: list of question IDs already asked

    Usage:
        retriever = QARetriever()
        ref = retriever.get_current()     # get current Q&A dict
        retriever.advance()               # move to next question
    """

    MAX_FOLLOW_UPS = 2   # matches config but hardcoded here for simplicity

    def __init__(self):
        self.questions = QUESTIONS
        self.current_index = 0
        self.follow_up_count = 0
        self.asked_ids = []

    def get_current(self) -> dict | None:
        """
        Returns the current Q&A dict.
        Returns None if all questions have been asked.
        """
        if self.is_done():
            return None
        return self.questions[self.current_index]

    def advance(self) -> None:
        """
        Move to the next question.
        Records the current question as asked.
        Resets follow-up counter.
        """
        current = self.get_current()
        if current:
            self.asked_ids.append(current["id"])
        self.current_index += 1
        self.follow_up_count = 0
        print(f"[RETRIEVER] Advanced to question {self.current_index + 1}")

    def can_follow_up(self) -> bool:
        """Returns True if we haven't hit the max follow-ups for this question."""
        return self.follow_up_count < self.MAX_FOLLOW_UPS

    def record_follow_up(self) -> None:
        """Call this each time the LLM asks a follow-up question."""
        self.follow_up_count += 1
        print(f"[RETRIEVER] Follow-up {self.follow_up_count}/{self.MAX_FOLLOW_UPS} recorded")

    def is_done(self) -> bool:
        """Returns True when all questions have been asked."""
        return self.current_index >= len(self.questions)

    def questions_completed(self) -> int:
        """Returns how many questions have been fully answered and advanced past."""
        return len(self.asked_ids)

    def questions_remaining(self) -> int:
        """Returns how many questions are left (including the current one)."""
        return max(0, len(self.questions) - self.current_index)

    def total(self) -> int:
        """Total number of questions in the interview."""
        return len(self.questions)

    def progress(self) -> str:
        """Human-readable progress string for UI display."""
        return f"Question {self.current_index + 1} of {self.total()}"

    def get_all_asked(self) -> list[dict]:
        """
        Returns list of all Q&A dicts that have been asked.
        Used by the evaluator at the end of the interview.
        """
        return [q for q in self.questions if q["id"] in self.asked_ids]

    def build_context_block(self) -> str:
        """
        Builds the grounded context string to inject into the LLM system prompt.
        This is the PRIVATE reference block — never shown to the candidate.

        Returns empty string if interview is done.
        """
        ref = self.get_current()
        if not ref:
            return ""

        can_followup = self.can_follow_up()
        followup_note = (
            f'If the answer is shallow, you may ask this follow-up: "{ref["follow_up"]}"'
            if can_followup
            else "You have already asked the maximum follow-ups. Move to the next question."
        )

        remaining = self.questions_remaining()
        completed = self.questions_completed()
        end_guard = ""
        if remaining > 1:
            end_guard = f"\n⚠ CRITICAL: {remaining} questions remaining (including this one). DO NOT use ##END##. You MUST continue asking questions."
        elif remaining == 1:
            end_guard = "\nThis is the LAST question. After the candidate answers, use ##END##."

        return f"""
── PRIVATE REFERENCE (do not reveal to candidate) ──────────────────
Progress    : {self.progress()} ({completed} completed, {remaining} remaining)
Question    : {ref["question"]}
Ideal answer covers: {ref["ideal_answer"]}
Key concepts expected: {", ".join(ref["keywords"])}
{followup_note}{end_guard}
────────────────────────────────────────────────────────────────────
""".strip()


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    r = QARetriever()

    print("=== Retriever test ===\n")

    # Test get_current
    q1 = r.get_current()
    print(f"Current question: {q1['question']}")
    print(f"Progress: {r.progress()}")
    print(f"Can follow up: {r.can_follow_up()}")

    # Test context block
    print("\n--- Context block for LLM ---")
    print(r.build_context_block())

    # Test follow-up tracking
    r.record_follow_up()
    r.record_follow_up()
    print(f"\nAfter 2 follow-ups, can_follow_up: {r.can_follow_up()}")

    # Test advance
    r.advance()
    q2 = r.get_current()
    print(f"\nAfter advance, current question: {q2['question']}")
    print(f"Progress: {r.progress()}")

    # Test get_all_asked (after advancing from q1)
    asked = r.get_all_asked()
    print(f"\nAsked question IDs: {[q['id'] for q in asked]}")

    # Test is_done
    print(f"\nis_done: {r.is_done()}")
