from gtts import gTTS
import io

def generate_tts_bytes(text: str) -> io.BytesIO:
    """
    Converts text to speech using gTTS and returns an in-memory BytesIO object.
    This avoids saving the audio to the disk.
    """
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp
    except Exception as e:
        print(f"Error generating TTS: {e}")
        return None
