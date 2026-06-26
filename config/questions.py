"""
config/questions.py
Exposes the interview Q&A database.
Loads questions dynamically from questions.json to make editing easier.
"""

import os
import json

# Determine the directory of this file to resolve the JSON path relative to it
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(CURRENT_DIR, "questions.json")

try:
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        QUESTIONS = json.load(f)
except Exception as e:
    print(f"[config.questions] Warning: Failed to load questions.json, falling back to empty list: {e}")
    QUESTIONS = []
