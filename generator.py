"""
generator.py — Answer Generation with the Official Google GenAI SDK (Gemini).

This module handles the "AG" (Augmented Generation) step of RAG:
1. Load GEMINI_API_KEY securely from the .env file (never hardcode keys!).
2. Build a system prompt for either:
   - Strict Mode: answer ONLY from the retrieved chunks, or say
     "I don't know based on the documents."
   - Explain Mode: answer using the retrieved chunks with citations, and add
     beginner-friendly explanations clearly labeled as extra context.
3. Include recent conversation history so follow-up questions work smoothly.
4. Send the prompt to Gemini Flash via the official `google-genai` SDK.
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever import format_context

# Load environment variables from .env into os.environ.
load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
STRICT_NOT_FOUND_MESSAGE = "I don't know based on the documents."


def get_gemini_client() -> genai.Client:
    """
    Create and return an authenticated Google GenAI client using GEMINI_API_KEY
    from the environment (.env).
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing or not configured. "
            "Copy .env.example to .env and paste your Google AI Studio API key."
        )
    return genai.Client(api_key=api_key)


def build_system_prompt(mode: str) -> str:
    """
    Return the system instruction that controls how strictly Gemini relies
    on the retrieved document chunks.
    """
    if mode == "strict":
        return (
            "You are a strict document Q&A assistant.\n"
            "Rules you MUST follow:\n"
            "1. Answer ONLY using the facts present in the 'Retrieved Context' below.\n"
            "2. Do NOT use outside knowledge, assumptions, or guesses.\n"
            f"3. If the answer is not clearly supported by the context, respond EXACTLY with:\n"
            f'"{STRICT_NOT_FOUND_MESSAGE}"\n'
            "4. Cite every claim inline using the format: (Source: <file_name>, Page <page>).\n"
            "5. Keep the answer clear, accurate, and concise."
        )

    # Explain mode: still grounded in the PDFs, but allowed to teach/clarify.
    return (
        "You are a helpful, beginner-friendly study assistant.\n"
        "Rules you MUST follow:\n"
        "1. Base your primary answer on the 'Retrieved Context' below and cite facts "
        "inline using the format: (Source: <file_name>, Page <page>).\n"
        "2. Explain concepts in simple language suitable for a computer science student.\n"
        "3. If helpful background intuition or an analogy goes beyond what is written "
        "in the retrieved chunks, place it under a separate short heading titled "
        "'Extra Explanation (General Knowledge)' so the user always knows what came "
        "from the PDFs versus general knowledge.\n"
        "4. If the retrieved context contains nothing relevant to the question at all, "
        "state clearly that the uploaded documents do not cover the topic before offering "
        "a brief general explanation."
    )


def format_chat_history(chat_history: list[dict] | None, max_messages: int = 6) -> str:
    """
    Format the most recent chat messages into plain text so Gemini understands
    follow-up questions (conversation memory).
    """
    if not chat_history:
        return "No prior conversation."

    # Keep only the last `max_messages` turns to keep prompts short and focused.
    recent = chat_history[-max_messages:]
    lines: list[str] = []
    for msg in recent:
        role_label = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role_label}: {content}")

    return "\n".join(lines) if lines else "No prior conversation."


def generate_answer(
    query: str,
    chunks: list[dict],
    chat_history: list[dict] | None = None,
    mode: str = "strict",
    model_name: str | None = None,
) -> str:
    """
    Generate a grounded answer using Gemini Flash given the user question,
    retrieved chunks, recent chat history, and Strict/Explain mode.
    """
    normalized_mode = mode.lower().strip()
    if normalized_mode not in {"strict", "explain"}:
        normalized_mode = "strict"

    # Fast safeguard: if retrieval returned nothing in strict mode, don't even
    # risk an LLM hallucination — return the required fallback immediately.
    if not chunks and normalized_mode == "strict":
        return STRICT_NOT_FOUND_MESSAGE

    context_text = format_context(chunks)
    history_text = format_chat_history(chat_history)
    system_prompt = build_system_prompt(normalized_mode)

    user_prompt = (
        f"Conversation History:\n{history_text}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Current Question:\n{query}\n\n"
        "Answer:"
    )

    client = get_gemini_client()
    chosen_model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    # Use low temperature in strict mode to minimize creativity/hallucination.
    temperature = 0.1 if normalized_mode == "strict" else 0.4

    response = client.models.generate_content(
        model=chosen_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        ),
    )

    answer_text = (response.text or "").strip()
    return answer_text if answer_text else STRICT_NOT_FOUND_MESSAGE
