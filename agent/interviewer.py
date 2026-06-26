"""
agent/interviewer.py
LLM interview brain using Gemini.
Manages conversation history and decides when to advance questions.
"""

import sys
import os

# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from agent.retriever import QARetriever
from config.settings import SETTINGS

load_dotenv()


class Interviewer:
    """
    Manages the interview conversation with Gemini.

    Usage:
        retriever = QARetriever()
        interviewer = Interviewer(retriever)

        # Start the interview
        opening = interviewer.start()
        print(opening)

        # Each turn
        response, is_done, stream = interviewer.chat("my answer here")
    """

    TOKENS = {
        "advance":  "##ADVANCE##",
        "followup": "##FOLLOWUP##",
        "end":      "##END##",
    }

    def __init__(self, retriever: QARetriever):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in environment or .env file")

        self.client = genai.Client(api_key=api_key)
        self.model_name = self._pick_model()
        self.retriever = retriever
        self.language = SETTINGS["language"]
        self.conversation_history = []   # list of {"role": str, "content": str}
        self.is_done = False
        self.question_asked_index = -1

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
                print(f"[INTERVIEWER] Using model: {model}")
                return model
            except Exception as e:
                print(f"[INTERVIEWER] Model {model} unavailable: {str(e)[:60]}")
        # fall back to first candidate and let the error surface naturally
        print("[INTERVIEWER] WARNING: all models exhausted, defaulting to gemini-3.1-flash-lite")
        return candidates[0]


    # ── System prompt ────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """
        Builds the full system prompt for this turn.
        Includes the private Q&A reference from the retriever.
        Rebuilt every turn because the reference changes as questions advance.
        """
        context_block = self.retriever.build_context_block()

        language_map = {"en": "English", "hi": "Hindi", "de": "German"}
        lang_name = language_map.get(self.language, "English")

        return f"""You are a professional interviewer conducting a mock software engineering interview.
You are warm, concise, and encouraging — like a real senior engineer at a tech company.

LANGUAGE: Respond only in {lang_name}. Every single word of your response must be in {lang_name}.

{context_block}

STRICT RULES — follow these exactly:
1. Ask ONE question per turn. Never ask two questions in one response.
2. Keep your responses short — 2-4 sentences max during the interview.
3. Do NOT reveal the ideal answer to the candidate. Ever.
4. Do NOT say "the correct answer is" or "you should have said".
5. If the answer is shallow or misses key concepts, probe with the follow-up question.
6. If the answer is completely wrong, give a Socratic hint: "Think about what happens when..."
7. Be specific in feedback — reference what the candidate actually said.
8. After your response, append EXACTLY one of these tokens on a new line:
   - {self.TOKENS["advance"]}  → candidate answered well enough, ready for next question
   - {self.TOKENS["followup"]} → answer was weak or incomplete, ask the follow-up
   - {self.TOKENS["end"]}      → ALL questions are done, close the interview

TOKEN RULES:
- The token must be on its own line at the very end of your response.
- Never put the token mid-sentence.
- Never explain the token to the candidate.
- If retriever says max follow-ups reached, use {self.TOKENS["advance"]} regardless of answer quality.
- CRITICAL: You must ONLY use {self.TOKENS["end"]} when the progress shows the LAST question (remaining = 0 or 1) AND the candidate has answered it.
- If there are still questions remaining, you MUST use {self.TOKENS["advance"]} or {self.TOKENS["followup"]}. NEVER {self.TOKENS["end"]}.
- Even if the candidate says "bye" or "I want to stop", if questions remain, use {self.TOKENS["advance"]} and gently continue.

INTERVIEW STATE:
- If this is the first turn, welcome the candidate and ask the first question naturally.
- If the interview is over (progress shows all questions done), use {self.TOKENS["end"]} and
  give a warm closing: "Thank you for your time. I'll prepare your feedback now."
"""

    # ── Conversation ─────────────────────────────────────────────────────────

    def _build_gemini_messages(self) -> list:
        """
        Converts our conversation_history format to Gemini's expected format.
        Gemini uses "user" and "model" roles (not "assistant").
        """
        messages = []
        for msg in self.conversation_history:
            role = "model" if msg["role"] == "assistant" else "user"
            messages.append(
                types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
            )
        return messages

    def _strip_token(self, text: str) -> tuple[str, str | None]:
        """
        Removes the control token from the end of the LLM response.
        Uses regex to catch ALL variations: ##END##, ##END, ## FOLLOWUP ##, etc.
        Returns (clean_text, token_found).
        """
        import re
        # Match tokens with or without trailing ##, with optional spaces
        patterns = {
            "advance":  re.compile(r'#{1,2}\s*ADVANCE\s*#{0,2}', re.IGNORECASE),
            "followup": re.compile(r'#{1,2}\s*(?:FOLLOWUP|FOLLOW[\s_-]*UP)\s*#{0,2}', re.IGNORECASE),
            "end":      re.compile(r'#{1,2}\s*END\s*#{0,2}', re.IGNORECASE),
        }
        for key, pattern in patterns.items():
            if pattern.search(text):
                clean = pattern.sub('', text).strip()
                return clean, key
        return text.strip(), None

    def _handle_token(self, token_key: str | None, response_text: str = "") -> None:
        """
        Updates retriever state based on which token the LLM returned.
        If no token is found, uses content-based detection as fallback.
        If no token AND no closing phrases, defaults to followup (safer).
        """
        if not token_key:
            # CONTENT-BASED DETECTION: check if LLM wrote a closing phrase without a token
            closing_phrases = [
                "prepare your feedback", "feedback now", "interview is complete",
                "interview has ended", "interview is over", "thank you for your time",
                "that concludes", "end of the interview", "wrapping up"
            ]
            response_lower = response_text.lower()
            is_closing = any(phrase in response_lower for phrase in closing_phrases)
            
            if is_closing:
                print(f"[INTERVIEWER] No token but closing phrase detected in response. Treating as ##END##.")
                token_key = "end"
            elif self.retriever.can_follow_up():
                token_key = "followup"
            else:
                token_key = "advance"
            
            if not is_closing:
                print(f"[INTERVIEWER] No token detected in LLM response. Defaulting to ##{token_key.upper()}##.")

        # HARD GUARD: if LLM attempts to end before all questions are asked,
        # override it to advance to prevent premature interview ending.
        # This catches ALL cases where the LLM tries to end early.
        if token_key == "end" and not self.retriever.is_done():
            remaining = self.retriever.questions_remaining()
            last_index = self.retriever.total() - 1
            if remaining == 1 and self.question_asked_index < last_index:
                print(f"[INTERVIEWER] LLM sent ##END## on last question before it was asked. Overriding to ##ADVANCE##.")
                token_key = "advance"
            elif remaining > 1:
                print(f"[INTERVIEWER] LLM sent ##END## prematurely with {remaining} questions remaining. Overriding to ##ADVANCE##.")
                token_key = "advance"
            elif remaining == 1:
                # Last question and already asked — allow END
                print(f"[INTERVIEWER] LLM sent ##END## on last question. Advancing and marking done.")
                self.retriever.advance()
                self.is_done = True
                return

        if token_key == "advance":
            if not self.retriever.is_done():
                self.retriever.advance()
            if self.retriever.is_done():
                self.is_done = True

        elif token_key == "followup":
            self.retriever.record_follow_up()

        elif token_key == "end":
            self.is_done = True

    def start(self) -> str:
        """
        Generates the opening message to kick off the interview.
        Returns the opening text (no streaming — it's short).
        """
        system = self._build_system_prompt()
        prompt = "Start the interview. Welcome the candidate warmly and ask the first question."

        max_retries = 3
        raw_text = ""
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                    )
                )
                raw_text = response.text
                break
            except Exception as e:
                err = str(e)
                if ("429" in err or "RESOURCE_EXHAUSTED" in err or "503" in err or "UNAVAILABLE" in err) and attempt < max_retries - 1:
                    import re as _re, time
                    delay_match = _re.search(r'retry in (\d+\.?\d*)s', err)
                    wait = float(delay_match.group(1)) if delay_match else (10 * (attempt + 1))
                    print(f"[INTERVIEWER] Quota/Rate limit in start. Waiting {wait:.0f}s then retrying...")
                    time.sleep(wait)
                else:
                    print(f"[INTERVIEWER] start failed: {e}")
                    # Fallback welcoming message to prevent crash
                    return "Welcome! I am your AI interviewer. Let's begin our mock interview. Can you tell me about yourself and your background?"

        clean_text, token_key = self._strip_token(raw_text)
        # Note: Do not call _handle_token here. The retriever should remain at index 0 (Question 1)
        # until the candidate provides their first answer.

        self.conversation_history.append({"role": "assistant", "content": clean_text})
        self.question_asked_index = self.retriever.current_index
        return clean_text

    def chat(self, user_message: str) -> tuple[str, bool]:
        """
        Processes one turn of the interview.

        Args:
            user_message: transcript of what the candidate just said

        Returns:
            (response_text, is_done)
            response_text: what the interviewer says next (clean, no tokens)
            is_done: True when the interview is over
        """
        if self.is_done:
            return "The interview has ended. Please check your feedback.", True

        # add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})

        # build system prompt with current Q&A reference
        system = self._build_system_prompt()

        # call Gemini with retry on rate limit (429)
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=self._build_gemini_messages(),
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                    )
                )
                raw_text = response.text
                break
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err and attempt < max_retries - 1:
                    import re as _re, time
                    delay_match = _re.search(r'retry in (\d+\.?\d*)s', err)
                    wait = float(delay_match.group(1)) if delay_match else (10 * (attempt + 1))
                    print(f"[INTERVIEWER] Rate limited. Waiting {wait:.0f}s then retrying...")
                    time.sleep(wait)
                else:
                    print(f"[INTERVIEWER] Gemini error: {e}")
                    return "I'm sorry, I had trouble processing that. Could you repeat your answer?", False
        else:
            return "I'm sorry, I had trouble processing that. Could you repeat your answer?", False

        # strip token and handle state
        clean_text, token_key = self._strip_token(raw_text)
        self._handle_token(token_key, response_text=clean_text)

        # add to history
        self.conversation_history.append({"role": "assistant", "content": clean_text})
        self.question_asked_index = self.retriever.current_index

        print(f"[INTERVIEWER] Token detected: {token_key} | is_done: {self.is_done}")
        return clean_text, self.is_done

    def chat_stream(self, user_message: str):
        """
        Streaming version of chat().
        Yields text chunks as they arrive from Gemini.
        Used by Layer 4 (TTS) to start speaking before full response is ready.

        Usage:
            for chunk in interviewer.chat_stream(user_input):
                # feed chunk to TTS sentence buffer
                tts.feed(chunk)

        Yields: str chunks
        After all chunks yielded: self.is_done is updated.
        """
        if self.is_done:
            yield "The interview has ended."
            return

        self.conversation_history.append({"role": "user", "content": user_message})
        system = self._build_system_prompt()

        try:
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    stream = self.client.models.generate_content_stream(
                        model=self.model_name,
                        contents=self._build_gemini_messages(),
                        config=types.GenerateContentConfig(
                            system_instruction=system,
                        )
                    )

                    full_response = ""
                    for chunk in stream:
                        if chunk.text:
                            full_response += chunk.text
                            yield chunk.text
                    break  # success, exit retry loop

                except Exception as e:
                    err = str(e)
                    if ("429" in err or "RESOURCE_EXHAUSTED" in err) and attempt < max_retries - 1:
                        import re as _re, time
                        delay_match = _re.search(r'retry in (\d+\.?\d*)s', err)
                        wait = float(delay_match.group(1)) if delay_match else (10 * (attempt + 1))
                        print(f"[INTERVIEWER] Rate limited. Waiting {wait:.0f}s then retrying...")
                        time.sleep(wait)
                    else:
                        raise  # re-raise if not rate limit or out of retries

            # after full response received, process token
            clean_text, token_key = self._strip_token(full_response)
            self._handle_token(token_key, response_text=clean_text)
            self.conversation_history.append({"role": "assistant", "content": clean_text})
            self.question_asked_index = self.retriever.current_index
            print(f"[INTERVIEWER] Stream done. Token: {token_key} | is_done: {self.is_done}")

        except Exception as e:
            print(f"[INTERVIEWER] Streaming error: {e}")
            yield "I had trouble with that. Could you repeat your answer?"


# ── Standalone test (text only, no voice) ────────────────────────────────────
if __name__ == "__main__":
    from agent.retriever import QARetriever

    retriever = QARetriever()
    interviewer = Interviewer(retriever)

    print("=== Text-only interview test (type your answers) ===")
    print("Type 'quit' to exit.\n")

    # opening
    opening = interviewer.start()
    print(f"\nInterviewer: {opening}\n")

    while not interviewer.is_done:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        response, done = interviewer.chat(user_input)
        print(f"\nInterviewer: {response}\n")

    print("\n=== Interview ended ===")
    print(f"Questions asked: {retriever.get_all_asked()}")
