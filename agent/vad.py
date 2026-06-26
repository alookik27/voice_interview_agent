"""
agent/vad.py
Voice Activity Detection using Silero VAD.
Listens to mic, returns audio bytes when user stops speaking.
"""

import sys
import os
# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import sounddevice as sd
import torch
from config.settings import SETTINGS


class SileroVAD:
    """
    Wraps the Silero VAD model.
    Usage:
        vad = SileroVAD()
        audio_bytes = vad.listen()   # blocks until user speaks and stops
    """

    def __init__(self):
        self.sample_rate = SETTINGS["sample_rate"]
        self.chunk_ms = SETTINGS["chunk_duration_ms"]
        self.silence_ms = SETTINGS["silence_threshold_ms"]

        # samples per chunk = (sample_rate / 1000) * chunk_ms
        # Silero VAD requires at least 512 samples per chunk at 16kHz
        self.chunk_samples = max(512, int(self.sample_rate / 1000 * self.chunk_ms))

        # how many consecutive silent chunks = silence threshold
        self.silence_chunks_needed = int(self.silence_ms / self.chunk_ms)

        print("[VAD] Loading Silero VAD model...")
        self.model, self.utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        self.get_speech_timestamps = self.utils[0]
        print("[VAD] Model loaded.")

    def _is_speech(self, audio_chunk: np.ndarray) -> bool:
        """
        Returns True if the 30ms audio chunk contains speech.
        audio_chunk must be float32, shape (chunk_samples,), values in [-1, 1]
        """
        tensor = torch.from_numpy(audio_chunk).float()
        confidence = self.model(tensor, self.sample_rate).item()
        return confidence > 0.4   # Slightly lower threshold (0.4) for better microphone sensitivity

    def listen(self, stop_event=None) -> bytes:
        """
        Blocks until:
        1. User starts speaking
        2. User stops speaking (silence_threshold_ms of silence)
        Returns raw audio as bytes (int16 PCM).
        """
        # Reset Silero VAD stateful memory so previous runs don't corrupt turn classification
        try:
            self.model.reset_states()
        except Exception as e:
            print(f"[VAD] Warning: unable to reset states: {e}")

        print("[VAD] Listening... (speak now)")

        audio_buffer = []         # stores all chunks while user is speaking
        silent_chunks = 0         # counts consecutive silent chunks
        speech_started = False    # has user started speaking yet

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
        ) as stream:
            while True:
                if stop_event and stop_event.is_set():
                    print("[VAD] Interrupted by stop event.")
                    return b""

                chunk, _ = stream.read(self.chunk_samples)
                chunk = chunk.flatten()   # shape: (chunk_samples,)

                speech = self._is_speech(chunk)

                if speech:
                    if not speech_started:
                        print("[VAD] Speech detected...")
                        speech_started = True
                    audio_buffer.append(chunk)
                    silent_chunks = 0

                elif speech_started:
                    # user was speaking but now silent
                    audio_buffer.append(chunk)   # include trailing silence
                    silent_chunks += 1

                    if silent_chunks >= self.silence_chunks_needed:
                        print("[VAD] Silence detected. Done listening.")
                        break

        if not audio_buffer:
            return b""
        # convert float32 numpy array to int16 bytes
        full_audio = np.concatenate(audio_buffer)
        full_audio_int16 = (full_audio * 32767).astype(np.int16)
        return full_audio_int16.tobytes()


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    vad = SileroVAD()
    print("\nTest: speak something, then stay silent for 0.8 seconds.")
    audio = vad.listen()
    duration = len(audio) / 2 / SETTINGS["sample_rate"]  # /2 because int16 = 2 bytes
    print(f"Captured {duration:.2f} seconds of audio ({len(audio)} bytes)")
