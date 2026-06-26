"""
agent/stt.py
Speech-to-text using Moonshine (local, no API key needed).
Takes audio bytes from VAD, returns transcript string.
"""

import sys
import os
# Ensure project root is on sys.path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import io
import soundfile as sf
from config.settings import SETTINGS


class MoonshineSTT:
    """
    Wraps Moonshine ONNX model for fast local transcription.
    Usage:
        stt = MoonshineSTT()
        text = stt.transcribe(audio_bytes)
    """

    def __init__(self):
        model_name = SETTINGS["moonshine_model"]
        print(f"[STT] Loading Moonshine model: {model_name}")

        try:
            from moonshine_onnx import MoonshineOnnxModel
            from moonshine_onnx.transcribe import load_tokenizer
            self.model = MoonshineOnnxModel(model_name=model_name)
            self.tokenizer = load_tokenizer()
            print("[STT] Moonshine model loaded.")
        except ImportError:
            raise ImportError(
                "moonshine-onnx not installed. Run: pip install useful-moonshine-onnx"
            )

        self.sample_rate = SETTINGS["sample_rate"]

    def _generate(self, audio_float32: np.ndarray) -> list:
        """
        Custom generate loop that:
        1. Uses correct KV cache shape (batch, heads, seq, dim)
        2. Suppresses EOS at step 0 (merged ONNX model quirk)
        Returns list of token IDs.
        """
        m = self.model
        enc_out = m.encoder.run(None, dict(input_values=audio_float32[np.newaxis, :]))
        last_hidden_state = enc_out[0]

        # Correct shape: (batch=1, heads, seq=0, head_dim)
        past_key_values = {
            f"past_key_values.{i}.{a}.{b}": np.zeros(
                (1, m.num_key_value_heads, 0, m.head_dim), dtype=np.float32
            )
            for i in range(m.num_layers)
            for a in ("decoder", "encoder")
            for b in ("key", "value")
        }

        tokens = [m.decoder_start_token_id]
        input_ids = [tokens]

        for step in range(192):
            use_cache = step > 0
            decoder_inputs = dict(
                input_ids=input_ids,
                encoder_hidden_states=last_hidden_state,
                use_cache_branch=[use_cache],
                **past_key_values,
            )
            logits, *present_kvs = m.decoder.run(None, decoder_inputs)
            logit_row = logits[0, -1].copy()

            # Suppress EOS at step 0 — merged model quirk: EOS has
            # abnormally high logit (~14) before any real tokens are emitted
            if step == 0:
                logit_row[m.eos_token_id] = -1e9

            next_tok = int(logit_row.argmax())
            tokens.append(next_tok)
            if next_tok == m.eos_token_id:
                break

            input_ids = [[next_tok]]
            for k, v in zip(past_key_values.keys(), present_kvs):
                if not use_cache or "decoder" in k:
                    past_key_values[k] = v

        return tokens

    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribes raw int16 PCM audio bytes to text.
        Returns empty string if transcription fails.
        """
        if not audio_bytes:
            return ""

        try:
            # convert int16 bytes → float32 numpy array
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32767.0

            # Moonshine requires audio between 0.1s and 64s
            num_seconds = len(audio_float32) / self.sample_rate
            if num_seconds < 0.1:
                print(f"[STT] Audio too short ({num_seconds:.2f}s), skipping.")
                return ""

            tokens = self._generate(audio_float32)

            # decode token IDs → text using the bundled tokenizer
            results = self.tokenizer.decode_batch([tokens])
            return results[0].strip() if results else ""

        except Exception as e:
            print(f"[STT] Transcription error: {e}")
            return ""


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from agent.vad import SileroVAD

    vad = SileroVAD()
    stt = MoonshineSTT()

    print("\nTest: speak a sentence, then wait for silence.")
    audio_bytes = vad.listen()

    print("[STT] Transcribing...")
    text = stt.transcribe(audio_bytes)

    print(f"\n── Transcript ──────────────────")
    print(f'"{text}"')
    print(f"────────────────────────────────")
