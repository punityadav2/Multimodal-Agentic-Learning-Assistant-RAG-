import whisper
import os

# Load model once globally if desired, or per call. 
# Loading 'base' model for speed in this implementation.
model = whisper.load_model("base")

def transcribe_audio(file_path: str) -> str:
    """
    Transcribes the given audio file using OpenAI's Whisper model.
    """
    try:
        result = model.transcribe(file_path)
        return result["text"].strip()
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        return ""
