"""
app.py
FastAPI Backend — wires all 5 layers together.
Serves a modern HTML/CSS/JS frontend and synchronizes state via WebSockets.
Run with: python -m uvicorn app:app --port 8000
"""

import sys
import os
import time
import json
import asyncio
import threading
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.vad import SileroVAD
from agent.stt import MoonshineSTT
from agent.retriever import QARetriever
from agent.interviewer import Interviewer
from agent.evaluator import Evaluator
from agent.tts import TTSEngine, clean_for_speech
from config.settings import SETTINGS

app = FastAPI()

# Mount static folder
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def get_index():
    return FileResponse("static/index.html")

# Global caches to avoid slow model reload latencies
global_vad = None
global_stt_model = None
global_stt_lang = None
global_stt = None
global_tts_provider = None
global_tts_lang = None
global_tts = None

init_lock = threading.Lock()

def get_vad():
    global global_vad
    with init_lock:
        if global_vad is None:
            global_vad = SileroVAD()
        return global_vad

def get_stt(model_name: str, lang: str):
    global global_stt, global_stt_model, global_stt_lang
    with init_lock:
        if global_stt is None or global_stt_model != model_name or global_stt_lang != lang:
            SETTINGS["moonshine_model"] = model_name
            SETTINGS["language"] = lang
            global_stt = MoonshineSTT()
            global_stt_model = model_name
            global_stt_lang = lang
        return global_stt

def get_tts(provider: str, lang: str):
    global global_tts, global_tts_provider, global_tts_lang
    with init_lock:
        if global_tts is None or global_tts_provider != provider or global_tts_lang != lang:
            SETTINGS["language"] = lang
            global_tts = TTSEngine(provider=provider)
            global_tts_provider = provider
            global_tts_lang = lang
        return global_tts

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    
    stop_event = threading.Event()
    speak_trigger_event = threading.Event()
    
    retriever = None
    interviewer = None
    evaluator = None
    vad = None
    stt = None
    tts = None
    conversation_mode = "Auto (Hands-free)"
    
    def send_to_client(payload: dict):
        if not stop_event.is_set():
            asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)
            
    def run_interview_loop():
        nonlocal tts, interviewer, vad, stt, retriever, evaluator
        try:
            # 1. Opening turn
            send_to_client({"type": "status", "status": "speaking"})
            opening = interviewer.start()
            # Clean control tokens before sending to UI
            clean_opening = clean_for_speech(opening)
            send_to_client({"type": "chat_update", "role": "assistant", "content": clean_opening})
            
            # Speak opening
            tts.speak(clean_opening)
            
            # 2. Main loop
            while not interviewer.is_done and not stop_event.is_set():
                send_to_client({
                    "type": "progress",
                    "current": retriever.current_index,
                    "total": retriever.total()
                })
                
                if conversation_mode == "Manual (Push-to-talk)":
                    send_to_client({"type": "status", "status": "awaiting_speech"})
                    speak_trigger_event.clear()
                    while not speak_trigger_event.is_set() and not stop_event.is_set():
                        time.sleep(0.05)
                    if stop_event.is_set():
                        break
                
                # VAD Listening
                send_to_client({"type": "status", "status": "listening"})
                audio_bytes = vad.listen(stop_event=stop_event)
                
                if stop_event.is_set() or not audio_bytes:
                    break
                    
                # STT Transcription
                send_to_client({"type": "status", "status": "thinking", "subtext": "Transcribing..."})
                transcript = stt.transcribe(audio_bytes)
                
                if stop_event.is_set():
                    break
                if not transcript or not transcript.strip():
                    continue
                    
                send_to_client({"type": "chat_update", "role": "user", "content": transcript})
                
                # LLM & TTS
                send_to_client({"type": "status", "status": "speaking"})
                llm_stream = interviewer.chat_stream(transcript)
                
                # Sync text to audio: fire callback just before each sentence plays
                def send_on_playback(sentence):
                    """Called from playback thread right before sd.play() — text appears when voice starts."""
                    send_to_client({"type": "chat_chunk", "text": sentence})
                    
                full_response = tts.stream_from_llm(
                    llm_stream,
                    on_sentence_callback=None,              # no early text push
                    on_playback_start_callback=send_on_playback  # text synced to audio
                )
                
                if stop_event.is_set():
                    break
                
            # 3. Post-interview feedback report
            if interviewer.is_done and not stop_event.is_set():
                send_to_client({"type": "status", "status": "thinking", "subtext": "Generating feedback report..."})
                feedback = evaluator.generate(
                    interviewer.conversation_history,
                    retriever.get_all_asked()
                )
                send_to_client({"type": "feedback", "feedback": feedback})
                
                # Spoken summary
                spoken_summary = evaluator.get_spoken_summary(feedback)
                send_to_client({"type": "chat_update", "role": "assistant", "content": spoken_summary})
                send_to_client({"type": "status", "status": "speaking"})
                tts.speak(spoken_summary)
                
        except Exception as e:
            print(f"[WS Thread] Error: {e}")
            send_to_client({"type": "error", "message": str(e)})
        finally:
            send_to_client({"type": "status", "status": "idle"})
            
    # WebSocket Receive Loop
    try:
        # Step A: Wait for start message
        data = await websocket.receive_text()
        msg = json.loads(data)
        if msg.get("type") == "start":
            lang = msg.get("language", "en")
            tts_provider = msg.get("tts_provider", "kokoro")
            stt_model = msg.get("stt_model", "moonshine/tiny")
            conversation_mode = msg.get("conversation_mode", "Auto (Hands-free)")
            
            # Send status update
            await websocket.send_json({"type": "status", "status": "initializing", "subtext": "Loading models..."})
            
            # Update settings
            SETTINGS["language"] = lang
            
            # Load cached model instances
            # Doing this in executor to avoid blocking main event loop
            vad = await asyncio.get_running_loop().run_in_executor(None, get_vad)
            stt = await asyncio.get_running_loop().run_in_executor(None, get_stt, stt_model, lang)
            tts = await asyncio.get_running_loop().run_in_executor(None, get_tts, tts_provider, lang)
            
            retriever = QARetriever()
            interviewer = Interviewer(retriever)
            evaluator = Evaluator()
            
            # Start background runner thread
            thread = threading.Thread(target=run_interview_loop, daemon=True)
            thread.start()
            
            # Step B: Keep receiving messages (like interrupt)
            while True:
                data = await websocket.receive_text()
                action = json.loads(data)
                if action.get("type") == "interrupt":
                    print("[WS] Interrupt request received from client.")
                    if tts:
                        tts.stop()
                elif action.get("type") == "speak":
                    print("[WS] Speak trigger received (Manual Mode).")
                    speak_trigger_event.set()
                    
    except WebSocketDisconnect:
        print("[WS] Disconnected by client.")
    except Exception as e:
        print(f"[WS] Server error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except:
            pass
    finally:
        # Cleanup
        stop_event.set()
        speak_trigger_event.set() # wake up if waiting
        if tts:
            tts.stop()

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI app server...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
