import traceback
from utils.stt import model

print("Whisper model loaded!")
try:
    # Attempting to transcribe something that doesn't exist to see if it even reaches ffmpeg execution
    # or failing that, what the exact error is.
    model.transcribe("non_existent_file.webm")
except Exception as e:
    print("Caught exception:")
    traceback.print_exc()
