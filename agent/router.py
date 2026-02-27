import os
from groq import Groq
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def classify_intent(query: str, history: List[Dict] = None) -> str:
    """
    Agent determines the intent of the user.
    """
    history_str = ""
    if history:
        history_str = "Recent Conversation History:\n"
        for msg in history[-3:]: # only look at last 3 for intent context
            history_str += f"{msg['role']}: {msg['content']}\n"
            
    prompt = f"""
    Classify user intent into one of the following exact words:
    1. explain   (for asking about topics from notes/docs)
    2. summarize (for summarizing notes)
    3. quiz      (for creating a quiz)
    4. chat      (for general greetings like "hello", "hi", "how are you", or off-topic conversational text)

    Output ONLY the word 'explain', 'summarize', 'quiz', or 'chat'. Nothing else.
    
    {history_str}
    User query: {query}
    """
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=10
        )
        intent = completion.choices[0].message.content.strip().lower()
        
        if intent not in ["explain", "summarize", "quiz", "chat"]:
            return "explain"
        return intent
    except Exception as e:
        print(f"Error classifying intent: {e}")
        return "explain"

def generate_answer(query: str, context: str, intent: str, history: List[Dict] = None) -> str:
    """
    Generates an answer based on the intent and provided context using Groq.
    Incorporates conversational history.
    """
    if intent == "summarize":
        system_msg = "You are a helpful AI tutor. Summarize the requested information using only the provided context."
    elif intent == "quiz":
        system_msg = "You are a helpful AI tutor. Create a short quiz (2-3 questions) about the core concepts in the provided context based on the user's query."
    elif intent == "chat":
        system_msg = "You are a friendly AI learning assistant. Respond conversationally to the user's greeting or general message. Do not use the context if not relevant."
    else:
        system_msg = "You are a helpful AI tutor. Explain the topic clearly using only the provided context. If answer not found, say 'Not available in notes.' Keep context flowing naturally."
        
    messages = [{"role": "system", "content": system_msg}]
    
    # Append History
    if history:
        for msg in history:
            # map frontend roles to groq roles
            role = "assistant" if msg['role'] == "ai" else "user"
            messages.append({"role": role, "content": msg['content']})
            
    # Final User Prompt
    prompt = f"""
    Context:
    {context}
    
    Question / Request:
    {query}
    """
    messages.append({"role": "user", "content": prompt})
    
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.5,
            max_tokens=1024
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error generating answer: {e}")
        return "I encountered an error trying to generate a response."
