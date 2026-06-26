import os
import sys
import numpy as np
import sounddevice as sd
import torch
import time

def run_diagnostics():
    print("=== DROIDAL VAD Diagnostics ===")
    
    # 1. Device Info
    input_device_id = sd.default.device[0]
    if input_device_id == -1:
        print("ERROR: No default input audio device found!")
        print("Please check your macOS System Settings -> Sound -> Input.")
        return
        
    device_info = sd.query_devices(input_device_id)
    print(f"Default Input Device : [{input_device_id}] {device_info['name']}")
    print(f"Supported Channels    : {device_info['max_input_channels']}")
    print(f"Default Sample Rate   : {device_info['default_samplerate']} Hz")
    
    # 2. Load Silero VAD
    print("\nLoading Silero VAD model...")
    try:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        print("Silero VAD model loaded successfully.")
    except Exception as e:
        print(f"ERROR loading VAD model: {e}")
        return

    # 3. Test Audio Streaming & VAD
    sample_rate = 16000
    chunk_samples = 512
    
    print("\n--- Starting Microphone Capture Test ---")
    print("Speak into your microphone now (running for 5 seconds)...")
    print("-" * 65)
    print(f"{'Frame':<8} | {'Volume (RMS)':<15} | {'VAD Confidence':<15} | {'Visual Meter'}")
    print("-" * 65)
    
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=chunk_samples,
        ) as stream:
            for i in range(150):  # ~5 seconds of capture
                chunk, _ = stream.read(chunk_samples)
                chunk = chunk.flatten()
                
                # Calculate Volume RMS
                rms = np.sqrt(np.mean(chunk**2))
                
                # Calculate VAD Confidence
                tensor = torch.from_numpy(chunk).float()
                confidence = model(tensor, sample_rate).item()
                
                # Visual Meter
                meter_len = min(30, int(rms * 150))
                meter = "█" * meter_len
                
                print(f"{i:03d}      | {rms:.5f}       | {confidence:.5f}       | {meter}")
                time.sleep(0.01)
                
    except Exception as e:
        print(f"\nERROR during audio capture: {e}")
        print("\nPossible Causes:")
        print("1. macOS Microphone permission missing for this Terminal instance.")
        print("   Go to System Settings -> Privacy & Security -> Microphone, and ensure your terminal application is enabled.")
        print("2. The microphone is being blocked by another application.")
        print("3. PortAudio device configuration issue.")
        return
        
    print("-" * 65)
    print("Capture test complete.")
    print("If Volume RMS was close to 0.00000 throughout, your microphone is muted or selected incorrectly.")
    print("If VAD Confidence didn't exceed 0.5 when you spoke, try increasing your input volume or speaking closer to the mic.")

if __name__ == "__main__":
    run_diagnostics()
