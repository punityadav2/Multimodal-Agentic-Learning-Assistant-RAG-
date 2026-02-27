import os
from flask import Flask, request, jsonify, render_template, url_for
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import shutil
import sys
import base64

# Injecting winget ffmpeg path reliably into the environment 
# so whisper can access ffmpeg.exe
ffmpeg_path = r"C:\Users\punit\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-essentials_build\bin"
if ffmpeg_path not in os.environ.get("PATH", ""):
    os.environ["PATH"] += os.pathsep + ffmpeg_path

# Import utilities and pipelines
from utils.stt import transcribe_audio
from utils.tts import generate_tts_bytes
from rag.ingest import load_and_split_pdf
from rag.vector_store import get_vector_store
from rag.retriever import retrieve_context
from agent.router import classify_intent, generate_answer

load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16 MB max

# Clear uploads and FAISS index on startup for a transient session experience
if os.path.exists(app.config['UPLOAD_FOLDER']):
    shutil.rmtree(app.config['UPLOAD_FOLDER'])
if os.path.exists('faiss_index'):
    shutil.rmtree('faiss_index')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/audio', exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Ingest and Index PDF
        try:
            chunks = load_and_split_pdf(filepath)
            get_vector_store(chunks=chunks)
            return jsonify({'message': f'Successfully indexed {filename}'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file type. Only PDF allowed.'}), 400

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.json
    query = data.get('query', '')
    history = data.get('history', [])
    
    if not query:
        return jsonify({'error': 'No query provided'}), 400
        
    # Agent Router
    intent = classify_intent(query, history=history)
    
    # Retrieve context
    context = retrieve_context(query)
    
    # Generate Answer passing history
    answer = generate_answer(query, context, intent, history=history)
    
    # Generate Audio (TTS) directly into memory
    audio_fp = generate_tts_bytes(answer)
    audio_url = None
    if audio_fp:
        audio_b64 = base64.b64encode(audio_fp.read()).decode('utf-8')
        audio_url = f"data:audio/mp3;base64,{audio_b64}"
    
    return jsonify({
        'intent': intent,
        'answer': answer,
        'audio_url': audio_url
    })

@app.route('/voice', methods=['POST'])
def voice_input():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
        
    audio_file = request.files['audio']
    filename = secure_filename(audio_file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    audio_file.save(filepath)
    
    # Transcribe
    transcription = transcribe_audio(filepath)
    
    if not transcription:
        return jsonify({'error': 'Could not transcribe audio'}), 500
        
    # Clean up temp file
    if os.path.exists(filepath):
        os.remove(filepath)
        
    return jsonify({'transcription': transcription})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
