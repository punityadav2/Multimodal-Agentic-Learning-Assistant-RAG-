# 🧠 Multimodal Agentic Learning Assistant

A powerful, multimodal AI Learning Assistant built with Python, Flask, Groq (LLaMA 3), and LangChain. 
This application allows users to upload PDF documents, ask questions about them, take auto-generated quizzes, and converse naturally using both text and voice.

## ✨ Features

- **Document Ingestion (RAG)**: Upload any PDF. The app extracts the text, splits it into chunks, and embeds it locally using HuggingFace `all-MiniLM-L6-v2` into a FAISS vector database.
- **Smart Intent Routing**: A Groq-powered logical agent router detects what you're trying to do. It seamlessly switches between:
    - `Explain`: Answering questions based on PDF context.
    - `Summarize`: Condensing the uploaded notes.
    - `Quiz`: Generating quick 2-3 question quizzes to test your knowledge.
    - `Chat`: Casual conversation outside of the document context.
- **Microphone Support (STT)**: Speak your questions directly using your browser's microphone. The audio is transcribed locally using OpenAI's **Whisper** model.
- **Audio Responses (TTS)**: The AI's responses are synthesized into an audio stream using **gTTS** and played back dynamically in your browser.
- **Conversational Memory**: The assistant remembers the context of the current session discussion.
- **Ephemeral Storage**: All uploaded PDFs and vector indices are stored entirely in local memory/temporary storage and are automatically cleaned up when the server restarts.

## 🛠️ Technology Stack

* **Backend**: Flask
* **LLM**: Groq API (`llama-3.1-8b-instant`)
* **Vector Store**: FAISS (CPU)
* **Embeddings**: `sentence-transformers` via LangChain HuggingFace
* **Voice Transcription (STT)**: OpenAI `whisper`
* **Voice Generation (TTS)**: `gTTS` (Google Text-to-Speech)
* **Frontend**: Vanilla HTML / JS / CSS

## 📋 Prerequisites

- **Python 3.10+**
- **FFmpeg**: Required locally for Whisper to decode audio files from the browser. 
  - *Windows*: You can install this using winget: `winget install "FFmpeg"`
  - *macOS*: `brew install ffmpeg`
  - *Linux*: `sudo apt install ffmpeg`
- **Groq API Key**: You must have a valid API key from [Groq](https://console.groq.com/).

## 🚀 Setup Instructions

1. **Clone the repository** (or navigate to the project folder).
2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   # Activate it:
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory and add your secret API key:
   ```env
   GROQ_API_KEY="your_groq_api_key_here"
   ```

## 🎮 How to Run

1. Start the Flask application by running:
   ```bash
   python app.py
   ```
2. Open your web browser and navigate to `http://127.0.0.1:5000`.
3. Upload a PDF using the top panel.
4. Type a question or use the 🎤 **Speak** button to record your voice.
5. Watch the chat history populate with your answers and voice playback!

## 📁 Project Structure

```text
├── app.py                  # Main Flask Server
├── requirements.txt        # Python Dependencies
├── .env                    # Environment keys
├── agent/
│   └── router.py           # LLM intent classification and response logic
├── rag/
│   ├── ingest.py           # PDF Text loader & splitter
│   ├── retriever.py        # FAISS context retriever
│   └── vector_store.py     # Embedder & FAISS database builder
├── templates/
│   └── index.html          # Frontend UI
└── utils/
    ├── stt.py              # Whisper Text-to-Speech logic
    └── tts.py              # gTTS Speech-to-Text memory stream
```
