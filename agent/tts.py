"""
agent/tts.py
Text-to-speech with sentence-level streaming.

Sentence streaming works like this:
  LLM streams tokens → buffer accumulates → sentence boundary detected
  → send sentence to TTS → play audio → repeat

This means the candidate hears the first sentence while the second is
being synthesised — cutting perceived latency significantly.
"""

import sys
import os

# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import io
import numpy as np
import sounddevice as sd
import threading
from config.settings import SETTINGS


# ── Module-level text cleaning utilities ─────────────────────────────────────

# Control tokens the LLM uses for flow control — must NEVER be spoken or shown
# These are exact strings for simple replacement
_CONTROL_TOKENS = {"##ADVANCE##", "##FOLLOWUP##", "##END##"}

# Regex pattern that catches ALL variations of control tokens:
# ##ADVANCE##, ##ADVANCE, ## ADVANCE ##, #ADVANCE#, ADVANCE##, etc.
_CONTROL_TOKEN_PATTERN = re.compile(
    r'#{1,2}\s*(?:ADVANCE|FOLLOWUP|FOLLOW[\s_-]*UP|END)\s*#{0,2}',
    re.IGNORECASE
)

# LaTeX math pattern: $...$ and $$...$$
_LATEX_PATTERN = re.compile(r'\$\$?(.+?)\$\$?')


def clean_for_speech(text: str) -> str:
    """
    Strips all control tokens, LaTeX math, and markdown formatting from text.
    Use this everywhere text goes to TTS or to the user's screen.
    Handles ALL variations: ##END##, ##END, ## FOLLOWUP ##, etc.
    """
    # Remove control tokens using robust regex (catches ##END, ##FOLLOWUP, etc.)
    cleaned = _CONTROL_TOKEN_PATTERN.sub('', text)
    # Remove LaTeX math delimiters but keep the content: $O(n)$ → O(n)
    cleaned = _LATEX_PATTERN.sub(r'\1', cleaned)
    # Remove markdown bold, italic, inline code
    cleaned = cleaned.replace("**", "").replace("*", "").replace("`", "")
    # Remove standalone underscores (markdown italic) but keep underscores in words
    cleaned = re.sub(r'(?<=\s)_|_(?=\s)|^_|_$', ' ', cleaned)
    # Collapse multiple spaces and newlines
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def _normalize_for_tts(text: str) -> str:
    """
    Normalizes text to prevent Kokoro pronunciation artifacts.
    Collapses repeated characters (tiiiime → time, undersssstand → understand),
    strips LaTeX math notation, expands tricky abbreviations, and cleans up for the phonemizer.
    """
    # Strip any remaining control tokens (safety net)
    normalized = _CONTROL_TOKEN_PATTERN.sub('', text)
    # Strip LaTeX math delimiters: $O(n \log n)$ → O(n log n)
    normalized = _LATEX_PATTERN.sub(r'\1', normalized)
    # Remove LaTeX commands like \log, \text, etc.
    normalized = re.sub(r'\\(log|text|mathrm|mathbf|frac|sqrt)\b', r'\1', normalized)
    # Collapse 3+ repeated chars to 1 (covers stuttering like tiiiime, undersssstand)
    normalized = re.sub(r'(.)\1{2,}', r'\1', normalized)
    # Expand common abbreviations Kokoro struggles with
    normalized = normalized.replace("O(n", "O of n").replace("O(1)", "O of 1")
    normalized = normalized.replace("e.g.", "for example").replace("i.e.", "that is")
    # Remove carets and special math chars
    normalized = normalized.replace("^", " to the power of ").replace("\\", " ")
    # Collapse multiple spaces
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized.strip()


# ── Sentence splitter ────────────────────────────────────────────────────────

def split_into_sentences(text: str) -> list[str]:
    """
    Splits text into sentences on . ? ! । (Hindi danda) boundaries and newlines.
    Handles abbreviations like "Mr." and "e.g." to avoid false splits.
    Returns list of sentence strings, each stripped.
    """
    # Split on English/Hindi punctuation followed by space/end, or newline sequences
    pattern = r'(?<=[.?!।])\s+|(?<=[.?!।])$|\n+'
    parts = re.split(pattern, text.strip())
    return [p.strip() for p in parts if p.strip()]


class SentenceBuffer:
    """
    Accumulates streaming tokens and fires a callback when a sentence is complete.

    Usage:
        def on_sentence(sentence):
            tts.speak(sentence)

        buf = SentenceBuffer(on_sentence)
        for token in llm_stream:
            buf.feed(token)
        buf.flush()   # handle any remaining text
    """

    SENTENCE_ENDINGS = {'.', '?', '!', '।'}

    def __init__(self, on_sentence_callback):
        """
        on_sentence_callback: callable that receives a complete sentence string.
        """
        self.callback = on_sentence_callback
        self.buffer = ""

    def _clean_text(self, text: str) -> str:
        """Uses the module-level clean_for_speech utility."""
        return clean_for_speech(text)

    def feed(self, token: str) -> None:
        """
        Add a token to the buffer.
        If the buffer now ends with a sentence boundary (English/Hindi punctuation or newline), fire the callback.
        """
        self.buffer += token

        # check if we have at least one complete sentence
        while True:
            # Match period, question mark, exclamation mark, Hindi period followed by space/end, or newlines
            match = re.search(r'([.?!।])(\s|$)|(\n+)', self.buffer)
            if not match:
                break

            end_pos = match.end()
            sentence = self.buffer[:end_pos].strip()
            self.buffer = self.buffer[end_pos:].lstrip()

            cleaned_sentence = self._clean_text(sentence)
            if cleaned_sentence:
                print(f"[TTS] Sentence ready: {cleaned_sentence[:60]}...")
                self.callback(cleaned_sentence)

    def flush(self) -> None:
        """
        Call after the stream ends to speak any remaining text in the buffer.
        """
        remaining = self.buffer.strip()
        cleaned_remaining = self._clean_text(remaining)
        if cleaned_remaining:
            print(f"[TTS] Flushing remaining: {cleaned_remaining[:60]}...")
            self.callback(cleaned_remaining)
        self.buffer = ""


# ── Kokoro TTS ───────────────────────────────────────────────────────────────

class KokoroTTS:
    """
    Local TTS using Kokoro ONNX model.
    Runs on CPU. No API key needed.
    """

    VOICE_MAP = {
        "en": "af_sarah",   # English female voice
        "hi": "af_sarah",   # Fallback
        "de": "af_sarah",   # Fallback
    }

    def __init__(self):
        lang = SETTINGS["language"]
        voice = self.VOICE_MAP.get(lang, "af_heart")

        print(f"[TTS] Loading Kokoro model (voice: {voice})...")
        try:
            from kokoro_onnx import Kokoro
            self.kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")
            self.voice = voice
            self.sample_rate = 24000   # Kokoro outputs at 24kHz
            print("[TTS] Kokoro loaded.")
        except ImportError:
            raise ImportError(
                "kokoro-onnx not installed. Run: pip install kokoro-onnx"
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                "Kokoro model files not found. Download from: "
                "https://github.com/thewh1teagle/kokoro-onnx/releases\n"
                "Place kokoro-v0_19.onnx and voices.bin in the project root."
            )

    def synthesize(self, text: str) -> np.ndarray:
        """
        Converts text to audio samples.
        Applies normalization to prevent pronunciation artifacts before synthesis.
        Returns numpy float32 array.
        """
        if not text.strip():
            return np.array([], dtype=np.float32)
        # Normalize to prevent Kokoro pronunciation flickering
        normalized_text = _normalize_for_tts(text)
        samples, sample_rate = self.kokoro.create(
            normalized_text,
            voice=self.voice,
            speed=1.05,   # Slightly faster to reduce vowel dwelling artifacts
            lang="en-us",
        )
        return samples

    def speak(self, text: str) -> None:
        """
        Synthesises text and plays it immediately (blocking until done).
        """
        if not text.strip():
            return
        try:
            samples = self.synthesize(text)
            sd.play(samples, samplerate=self.sample_rate, latency='high')
            sd.wait()   # block until audio finishes
        except Exception as e:
            print(f"[TTS] Speak error: {e}")

    def speak_nonblocking(self, text: str) -> threading.Thread:
        t = threading.Thread(target=self.speak, args=(text,), daemon=True)
        t.start()
        return t


# ── TTSEngine — unified interface ─────────────────────────────────────────────

class TTSEngine:
    """
    Unified TTS interface. Use this class everywhere else in the project.
    """

    def __init__(self, provider: str = "kokoro"):
        self.provider = provider
        self._stop_flag = threading.Event()

        if provider == "kokoro":
            self.engine = KokoroTTS()
        else:
            raise ValueError(f"Unknown TTS provider: {provider}. Only 'kokoro' is supported.")

    def speak(self, text: str) -> None:
        """Speak a complete text string. Blocking."""
        self._stop_flag.clear()
        self.engine.speak(text)

    def stop(self) -> None:
        """Stop currently playing audio (for interruption handling)."""
        self._stop_flag.set()
        sd.stop()
        print("[TTS] Playback stopped (interruption).")

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesizes text into audio samples without playing it."""
        return self.engine.synthesize(text)

    @property
    def sample_rate(self) -> int:
        return self.engine.sample_rate

    def stream_from_llm(self, token_generator, on_sentence_callback=None, on_playback_start_callback=None) -> str:
        """
        Core sentence streaming method with double-buffering.

        Takes a generator that yields text tokens from the LLM.
        - Text is buffered into sentences.
        - Control tokens are stripped at ingestion level (never reach TTS or callbacks).
        - A background synthesis worker thread immediately synthesizes sentences into audio.
        - A background playback worker thread plays the synthesized audio samples.
        This cuts perceived latency and prevents pause gaps between sentences.

        Args:
            token_generator: any iterable that yields str chunks
            on_sentence_callback: optional callback invoked when a sentence is ready (for debug/logging)
            on_playback_start_callback: optional callback fired just before audio plays — use this
                                         to sync UI text display with audio output

        Returns:
            full_response: the complete response text (concatenation of all tokens)
        """
        self._stop_flag.clear()
        full_response = ""
        
        # Paired queues: each entry is (sentence_text, audio_samples)
        sentence_queue = []
        audio_queue = []       # list of (sentence_text, np.ndarray)
        queue_lock = threading.Lock()
        
        sentence_event = threading.Event()  # signals synthesis worker
        audio_event = threading.Event()     # signals playback worker
        
        stream_done = threading.Event()     # LLM stream completed
        synthesis_done = threading.Event()  # Synthesis completed
        
        def on_sentence(sentence: str):
            """Called by SentenceBuffer when a sentence is ready."""
            with queue_lock:
                sentence_queue.append(sentence)
            sentence_event.set()            # wake up synthesis worker
            if on_sentence_callback:
                on_sentence_callback(sentence)
            
        def synthesis_worker():
            """Runs in background thread — synthesizes sentences from the queue."""
            while True:
                sentence_event.wait()
                sentence_event.clear()
                
                while True:
                    with queue_lock:
                        if not sentence_queue:
                            break
                        sentence = sentence_queue.pop(0)
                        
                    if self._stop_flag.is_set():
                        break
                        
                    try:
                        # Synthesize text to numpy samples in background
                        print(f"[TTS] Starting synthesis for: {sentence[:40]}...")
                        samples = self.synthesize(sentence)
                        with queue_lock:
                            audio_queue.append((sentence, samples))  # pair text with audio
                        audio_event.set()   # wake up playback worker
                    except Exception as e:
                        print(f"[TTS] Background synthesis error: {e}")
                        
                if stream_done.is_set():
                    with queue_lock:
                        if not sentence_queue:
                            break
                            
            synthesis_done.set()
            audio_event.set()  # wake up playback worker to finish any remaining audio
            
        def playback_worker():
            """Runs in background thread — drains audio queue and plays samples.
            Fires on_playback_start_callback just before audio starts playing,
            so UI text appears in perfect sync with the voice."""
            while True:
                audio_event.wait()
                audio_event.clear()
                
                while True:
                    with queue_lock:
                        if not audio_queue:
                            break
                        sentence_text, samples = audio_queue.pop(0)
                        
                    if not self._stop_flag.is_set() and len(samples) > 0:
                        # Fire callback RIGHT BEFORE audio plays — this syncs text with voice
                        if on_playback_start_callback:
                            try:
                                on_playback_start_callback(sentence_text)
                            except Exception as e:
                                print(f"[TTS] Playback callback error: {e}")
                        sd.play(samples, samplerate=self.sample_rate, latency='high')
                        sd.wait()   # block until audio finishes playing
                        
                if synthesis_done.is_set():
                    with queue_lock:
                        if not audio_queue:
                            break
                            
        buf = SentenceBuffer(on_sentence_callback=on_sentence)
        
        # Start workers
        synth_thread = threading.Thread(target=synthesis_worker, daemon=True)
        play_thread = threading.Thread(target=playback_worker, daemon=True)
        synth_thread.start()
        play_thread.start()
        
        # Consume the LLM generator
        # Strip control tokens at ingestion level so they never reach TTS or callbacks
        for raw_token in token_generator:
            if self._stop_flag.is_set():
                print("[TTS] Stream interrupted by user.")
                break
            full_response += raw_token
            # Strip control tokens using robust regex (catches ##END, ##FOLLOWUP, etc.)
            clean_token = _CONTROL_TOKEN_PATTERN.sub('', raw_token)
            if clean_token:  # only feed non-empty tokens
                buf.feed(clean_token)
            
        # flush remaining buffer
        buf.flush()
        stream_done.set()
        sentence_event.set()   # wake up synth thread to process any flushed sentence
        
        # wait for worker threads to complete
        synth_thread.join()
        play_thread.join()
        
        return full_response


# ── Standalone tests ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time

    print("=== TTS Layer 4 tests ===\n")
    tts = TTSEngine(provider="kokoro")

    # Test 1: single sentence
    print("Test 1: single sentence")
    tts.speak("Hello! I am your AI interviewer. Welcome to today's mock interview.")
    time.sleep(0.5)

    # Test 2: sentence buffer splitting
    print("\nTest 2: sentence splitting")
    test_text = "Tell me about yourself. What projects have you built? What is your strongest technical skill?"
    sentences = split_into_sentences(test_text)
    print(f"Split into {len(sentences)} sentences:")
    for i, s in enumerate(sentences):
        print(f"  {i+1}. {s}")

    # Test 3: simulate streaming from LLM
    print("\nTest 3: simulated LLM stream")
    def fake_llm_stream():
        full = "Great answer! You clearly understand recursion well. Now let me ask you about time complexity. What does O of n log n mean? ##ADVANCE##"
        for word in full.split(" "):
            yield word + " "
            time.sleep(0.05)   # simulate LLM token speed

    full = tts.stream_from_llm(fake_llm_stream())
    print(f"\nFull response received: '{full}'")
