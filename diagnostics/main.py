import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from dotenv import load_dotenv

from agent.vad import SileroVAD
from agent.stt import MoonshineSTT
from agent.retriever import QARetriever
from agent.interviewer import Interviewer
from agent.evaluator import Evaluator
from agent.tts import TTSEngine

load_dotenv()

def run_interview():
    print("=== Starting Voice Interview Agent ===")
    
    # Initialize all layers
    print("\n[Init] Loading Layer 1: VAD & STT...")
    vad = SileroVAD()
    stt = MoonshineSTT()
    
    print("[Init] Loading Layer 2: Retriever...")
    retriever = QARetriever()
    
    print("[Init] Loading Layer 3: Interviewer & Evaluator...")
    interviewer = Interviewer(retriever)
    evaluator = Evaluator()
    
    print("[Init] Loading Layer 4: TTS (Kokoro — fast CPU inference)...")
    tts = TTSEngine(provider="kokoro")  # Kokoro: ~0.3s/sentence on CPU.
    
    print("\n=== All Layers Initialized ===")
    
    # 1. Start the interview
    opening = interviewer.start()
    print(f"\n[Interviewer]: {opening}")
    tts.speak(opening)

    # 2. Main interview loop
    while not interviewer.is_done:
        print("\n[VAD] Listening... (Start speaking, I'll stop when you finish)")
        audio_bytes = vad.listen()
        
        print("[STT] Transcribing...")
        transcript = stt.transcribe(audio_bytes)
        
        if not transcript or not transcript.strip():
            print("[STT] No speech detected, listening again...")
            continue
            
        print(f"\n[You]: {transcript}")
        
        print("\n[Interviewer] Thinking...")
        # Stream the LLM response directly to TTS
        llm_stream = interviewer.chat_stream(transcript)
        full_response = tts.stream_from_llm(llm_stream)
        
        print(f"[Interviewer full text]: {full_response}")

    # 3. Post-interview evaluation
    print("\n=== Interview Ended ===")
    print("Generating your feedback report...")
    
    feedback = evaluator.generate(
        interviewer.conversation_history,
        retriever.get_all_asked()
    )
    
    print("\n=== Written Feedback ===")
    print(json.dumps(feedback, indent=2))
    
    spoken_summary = evaluator.get_spoken_summary(feedback)
    print(f"\n[Spoken Summary]: {spoken_summary}")
    tts.speak(spoken_summary)

if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Please export GEMINI_API_KEY before running!")
        exit(1)
        
    run_interview()
