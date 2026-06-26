# Voice Interview Agent (Intervue)

A real-time, voice-based mock interview practice agent. Speak to it naturally, and it conducts a realistic coding/system design interview — asking questions, probing shallow answers with follow-ups, and generating structured feedback reports at the end.

---

## Architecture & Stack

| Layer | Component | Technology | Description |
| :--- | :--- | :--- | :--- |
| **Layer 1** | Voice Input / STT | **Silero VAD** + **Moonshine STT** | Detects speech locally and transcribes it on-the-fly (Fast/Tiny and Accurate/Base modes). |
| **Layer 2** | Context Grounding | **QARetriever** | Tracks progress and injects expected answers/keywords dynamically. |
| **Layer 3** | LLM Brain | **Gemini 3.1 Flash Lite** | Processes answers, handles follow-ups, and determines when to advance. Falls back to Gemini 2.5/2.0 Flash automatically. |
| **Layer 4** | Voice Output | **Kokoro ONNX** | Performs local text-to-speech with sentence-level streaming, word normalization, and audio-text sync. |
| **Layer 5** | Web Server & UI | **FastAPI + WebSockets** | Vanilla HTML/CSS/JS frontend communicating with the Python backend over real-time WebSockets. |

---

## Project Structure

```text
├── app.py                 # FastAPI server & WebSocket entry point
├── static/                # Frontend assets
│   ├── index.html         # User interface structure
│   ├── app.js             # WebSockets client, state management & visualization
│   └── style.css          # Styling & animations (glassmorphism/dark mode)
├── agent/                 # Core AI & processing layers
│   ├── interviewer.py     # LLM state machine & interview coordinator
│   ├── evaluator.py       # Post-interview evaluation using Gemini
│   ├── retriever.py       # Question manager & context injector
│   ├── stt.py             # Local STT engine (Moonshine)
│   ├── tts.py             # Local TTS engine (Kokoro)
│   └── vad.py             # Local VAD engine (Silero)
├── config/                # Application configurations
│   ├── questions.json     # Interview question database (easy to edit!)
│   ├── questions.py       # Python loader for the JSON questions
│   └── settings.py        # Language & model presets
├── diagnostics/           # Diagnostics & legacy CLI tools
│   ├── main.py            # Legacy terminal/CLI interview loop
│   ├── diagnose_vad.py    # Local microphone / VAD tester
│   └── debug_kv.py        # Gemini KV debugging script
└── requirements.txt       # Python dependencies
```

---

## Setup & Run

### 1. Install Dependencies
Ensure you have Python 3.10+ installed. Install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Download Kokoro ONNX Model
Download the models and place them in the project root folder:
*   [kokoro-v0_19.onnx](https://github.com/thewh1teagle/kokoro-onnx/releases/download/v0.2.0/kokoro-v0_19.onnx)
*   [voices.bin](https://github.com/thewh1teagle/kokoro-onnx/releases/download/v0.2.0/voices.bin)

### 3. Configure API Key
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the Server
Start the FastAPI server:
```bash
python -m uvicorn app:app --port 8000 --reload
```
Open your browser and navigate to **[http://localhost:8000](http://localhost:8000)** to begin your interview.

---

## Customization

### 1. Custom Questions
Edit [config/questions.json](file:///Users/alookikgupta/ai%20voice%20agent/voice_interview_agent/config/questions.json) to add, modify, or delete questions. Each question supports:
*   `ideal_answer`: Key points the evaluator checks.
*   `keywords`: Specific technical terms checked during evaluation.
*   `follow_up`: Probing question triggered if the initial answer is weak.

### 2. Settings & Presets
Edit [config/settings.py](file:///Users/alookikgupta/ai%20voice%20agent/voice_interview_agent/config/settings.py) to adjust default speech rates, languages, and transcription modes.
