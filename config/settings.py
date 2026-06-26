SETTINGS = {
    "language": "en",               # en, hi, de
    "stt_provider": "moonshine",    # only moonshine for now
    "sample_rate": 16000,           # Hz — do not change
    "chunk_duration_ms": 32,        # VAD reads audio in 32ms chunks (512 samples @ 16kHz — Silero minimum)
    "silence_threshold_ms": 500,    # ms of silence before VAD fires
    "moonshine_model": "moonshine/tiny",  # tiny=~30MB, base=~100MB
}
