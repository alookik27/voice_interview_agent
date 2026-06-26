"""
agent/evaluator.py
Post-interview feedback generation using Gemini.
Separate from the interview loop — called once at the end.
"""

import sys
import os

# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from config.settings import SETTINGS

load_dotenv()


class Evaluator:
    """
    Generates structured feedback after the interview ends.

    Usage:
        evaluator = Evaluator()
        feedback = evaluator.generate(
            conversation_history=interviewer.conversation_history,
            qa_refs_used=retriever.get_all_asked()
        )
    """

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in environment or .env file")
        self.client = genai.Client(api_key=api_key)
        self.model_name = self._pick_model()
        self.language = SETTINGS["language"]

    def _pick_model(self) -> str:
        """Tries each model in order and returns the first one that's available."""
        candidates = [
            "models/gemini-3.1-flash-lite",
            "models/gemini-2.5-flash-lite",
            "models/gemini-2.0-flash-lite",
            "models/gemini-2.5-flash",
            "models/gemini-2.0-flash",
            "models/gemini-flash-lite-latest",
        ]
        for model in candidates:
            try:
                self.client.models.generate_content(model=model, contents="hi")
                print(f"[EVALUATOR] Using model: {model}")
                return model
            except Exception as e:
                print(f"[EVALUATOR] Model {model} unavailable: {str(e)[:60]}")
        # fall back to first candidate and let the error surface naturally
        print("[EVALUATOR] WARNING: all models exhausted, defaulting to gemini-3.1-flash-lite")
        return candidates[0]

    def _format_transcript(self, history: list) -> str:
        """Converts conversation history list to a readable string."""
        lines = []
        for msg in history:
            role = "Interviewer" if msg["role"] == "assistant" else "Candidate"
            lines.append(f"{role}: {msg['content']}")
        return "\n\n".join(lines)

    def _format_refs(self, qa_refs: list) -> str:
        """Formats Q&A references into a readable block for the evaluator prompt."""
        blocks = []
        for q in qa_refs:
            block = (
                f"Q{q['id']}: {q['question']}\n"
                f"Ideal covers: {q['ideal_answer']}\n"
                f"Expected keywords: {', '.join(q['keywords'])}"
            )
            blocks.append(block)
        return "\n\n".join(blocks)

    def generate(self, conversation_history: list, qa_refs_used: list) -> dict:
        """
        Generates structured feedback for the full interview.

        Args:
            conversation_history: list of {"role": str, "content": str}
            qa_refs_used: list of Q&A dicts from retriever.get_all_asked()

        Returns:
            dict matching the feedback schema below.
            Returns a fallback dict if Gemini call fails.
        """
        transcript_str = self._format_transcript(conversation_history)
        refs_str = self._format_refs(qa_refs_used)

        prompt = f"""You are an expert interview evaluator. You have the full transcript of a
software engineering interview and the reference ideal answers for each question.

Evaluate ONLY from the transcript of candidate and your evaluation should be based on their performance honestly and specifically.

=== INTERVIEW TRANSCRIPT ===
{transcript_str}

=== REFERENCE ANSWERS (for your evaluation only) ===
{refs_str}

Return ONLY valid JSON. No markdown. No preamble. No explanation outside the JSON.
Use this exact schema:

{{
  "overall_score": <integer 0-100>,
  "overall_summary": "<2-3 sentence summary of overall performance>",
  "hiring_signal": "<one of: strong yes | yes | maybe | no>",
  "strengths": [
    "<specific strength with example from transcript>",
    "<specific strength with example from transcript>",
    "<specific strength with example from transcript>"
  ],
  "improvements": [
    "<specific area with example of what was missing>",
    "<specific area with example of what was missing>",
    "<specific area with example of what was missing>"
  ],
  "per_question": [
    {{
      "question_id": <int>,
      "question": "<the question that was asked>",
      "score": <integer 1-5>,
      "what_was_good": "<what the candidate said that was correct or strong>",
      "what_was_missing": "<what key concept or detail was absent>",
      "tip": "<one specific, actionable improvement tip>"
    }}
  ]
}}

Rules:
- Be specific. Reference actual words the candidate used, not generic statements.
- ONLY evaluate questions that were actually asked by the Interviewer in the transcript AND where the Candidate had an opportunity to answer.
- If a question from the REFERENCE ANSWERS was never asked, or was asked but the transcript ends immediately after it without any response from the Candidate, DO NOT include it in the `per_question` list. DO NOT score it, and DO NOT count it towards the overall_score.
- overall_score should reflect the average of the scores in `per_question` (scale of 1-5, so average * 20), scaled to 100. If no questions were evaluated, overall_score should be 0.
- Write all text fields in: {"English" if self.language == "en" else "Hindi" if self.language == "hi" else "German"}
"""

        max_retries = 3
        raw = ""
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    )
                )
                raw = response.text.strip()
                break
            except Exception as e:
                err = str(e)
                if ("429" in err or "RESOURCE_EXHAUSTED" in err or "503" in err or "UNAVAILABLE" in err) and attempt < max_retries - 1:
                    import re as _re, time
                    delay_match = _re.search(r'retry in (\d+\.?\d*)s', err)
                    wait = float(delay_match.group(1)) if delay_match else (10 * (attempt + 1))
                    print(f"[EVALUATOR] API rate limit/unavailable. Waiting {wait:.0f}s then retrying (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    print(f"[EVALUATOR] Gemini call failed: {e}")
                    return self._fallback_feedback(qa_refs_used)

        try:
            # strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            feedback = json.loads(raw)
            
            # Recalculate overall_score in Python for mathematical accuracy
            per_q = feedback.get("per_question", [])
            valid_scores = [q["score"] for q in per_q if isinstance(q.get("score"), (int, float))]
            if valid_scores:
                avg = sum(valid_scores) / len(valid_scores)
                feedback["overall_score"] = round(avg * 20)
                
                # Align hiring signal based on the calculated score
                score = feedback["overall_score"]
                if score >= 80:
                    feedback["hiring_signal"] = "strong yes"
                elif score >= 65:
                    feedback["hiring_signal"] = "yes"
                elif score >= 50:
                    feedback["hiring_signal"] = "maybe"
                else:
                    feedback["hiring_signal"] = "no"
            else:
                feedback["overall_score"] = 0
                feedback["hiring_signal"] = "no"

            return feedback

        except json.JSONDecodeError as e:
            print(f"[EVALUATOR] JSON parse error: {e}")
            print(f"[EVALUATOR] Raw response: {raw[:500]}")
            return self._fallback_feedback(qa_refs_used)

    def _fallback_feedback(self, qa_refs_used: list) -> dict:
        """Returns a minimal valid feedback dict when generation fails."""
        return {
            "overall_score": 0,
            "overall_summary": "Feedback generation failed. Please review the transcript manually.",
            "hiring_signal": "unknown",
            "strengths": [],
            "improvements": [],
            "per_question": [
                {
                    "question_id": q["id"],
                    "question": q["question"],
                    "score": 0,
                    "what_was_good": "N/A",
                    "what_was_missing": "Evaluation failed",
                    "tip": "N/A"
                }
                for q in qa_refs_used
            ]
        }

    def get_spoken_summary(self, feedback: dict) -> str:
        """
        Returns a short spoken summary of the feedback for TTS.
        3 sentences max — spoken after the interview ends.
        """
        score = feedback.get("overall_score", 0)
        signal = feedback.get("hiring_signal", "unknown")
        
        strengths = feedback.get("strengths", [])
        top_strength = strengths[0] if strengths else "good communication"
        
        improvements = feedback.get("improvements", [])
        top_improvement = improvements[0] if improvements else "depth of technical answers"

        return (
            f"Your interview is complete. "
            f"You scored {score} out of 100, with a hiring signal of {signal}. "
            f"Your strongest area was {top_strength}. "
            f"The main thing to work on is {top_improvement}. "
            f"Full written feedback is now on your screen."
        )


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config.questions import QUESTIONS

    # Fake transcript for testing
    fake_history = [
        {"role": "assistant", "content": "Welcome! Let's start. Tell me about yourself."},
        {"role": "user", "content": "I'm a second year CS student. I've built a RAG chatbot and a property tax dashboard using React and FastAPI."},
        {"role": "assistant", "content": "Nice projects! What is the difference between a stack and a queue?"},
        {"role": "user", "content": "Stack is LIFO and queue is FIFO. Stack uses push and pop, queue uses enqueue and dequeue."},
        {"role": "assistant", "content": "Good. Can you give a real-world example of each?"},
        {"role": "user", "content": "Stack is like browser history, queue is like a printer queue."},
    ]

    # Fake Q&A refs (first 2 questions)
    fake_refs = QUESTIONS[:2]

    evaluator = Evaluator()
    print("[EVALUATOR] Generating feedback...")
    feedback = evaluator.generate(fake_history, fake_refs)

    print("\n=== Feedback JSON ===")
    print(json.dumps(feedback, indent=2))

    print("\n=== Spoken summary ===")
    print(evaluator.get_spoken_summary(feedback))
