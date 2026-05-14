"""
Gemini API client for sentence autocomplete and grammar correction.

Provides context-aware sentence completion, grammar correction,
and intelligent word prediction using Google's Gemini API.
"""

import os
import asyncio
from typing import Optional

try:
    from google import genai
except ImportError:
    genai = None


class GeminiClient:
    """Client for Gemini API-based sentence completion and correction."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.client = None
        self._initialized = False
        self._cache: dict[str, list[str]] = {}
        self._context_buffer: list[str] = []
        self._model_name = "gemini-2.0-flash"

    def initialize(self) -> bool:
        """Initialize the Gemini client."""
        if not genai:
            print("Warning: google-genai not installed.")
            return False

        if not self.api_key:
            print("Warning: GEMINI_API_KEY not set. Using offline mode.")
            return False

        try:
            self.client = genai.Client(api_key=self.api_key)
            self._initialized = True
            return True
        except Exception as e:
            print(f"Failed to initialize Gemini: {e}")
            return False

    def _generate(self, prompt: str) -> str:
        """Synchronous wrapper for Gemini generation."""
        response = self.client.models.generate_content(
            model=self._model_name,
            contents=prompt,
        )
        return response.text

    async def complete_sentence(
        self, partial_text: str, num_suggestions: int = 5
    ) -> list[str]:
        """
        Generate sentence completions for partial text.

        Args:
            partial_text: Partially recognized text from lip reading
            num_suggestions: Number of suggestions to return

        Returns:
            List of completed sentence suggestions
        """
        if not partial_text.strip():
            return []

        cache_key = partial_text.strip().lower()
        if cache_key in self._cache:
            return self._cache[cache_key]

        if not self._initialized:
            return self._offline_complete(partial_text, num_suggestions)

        try:
            context = ""
            if self._context_buffer:
                context = f"Previous context: {'. '.join(self._context_buffer[-3:])}\n"

            prompt = f"""{context}A person is communicating through lip reading (silent speech).
They have said: "{partial_text}"

Generate exactly {num_suggestions} natural completions of what they might be trying to say.
Consider common conversational phrases and the context.
Return ONLY the completed sentences, one per line, without numbering or bullets.
Keep completions concise and natural."""

            response_text = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._generate(prompt)
            )

            suggestions = [
                line.strip()
                for line in response_text.strip().split("\n")
                if line.strip()
            ][:num_suggestions]

            self._cache[cache_key] = suggestions
            return suggestions

        except Exception as e:
            print(f"Gemini API error: {e}")
            return self._offline_complete(partial_text, num_suggestions)

    async def correct_grammar(self, text: str) -> str:
        """
        Correct grammar and spelling in recognized text.

        Args:
            text: Raw recognized text

        Returns:
            Corrected text
        """
        if not text.strip():
            return text

        if not self._initialized:
            return self._offline_correct(text)

        try:
            prompt = f"""Fix the grammar and spelling of this lip-reading output.
Only return the corrected text, nothing else.
Input: "{text}"
Corrected:"""

            response_text = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._generate(prompt)
            )
            return response_text.strip().strip('"')

        except Exception as e:
            print(f"Grammar correction error: {e}")
            return self._offline_correct(text)

    async def detect_intent(self, text: str) -> dict:
        """
        Detect the intent behind the recognized speech.

        Args:
            text: Recognized text

        Returns:
            Dictionary with intent, confidence, and category
        """
        if not self._initialized:
            return self._offline_intent(text)

        try:
            prompt = f"""Analyze the intent of this speech: "{text}"
Return a JSON with:
- "intent": brief description
- "category": one of [greeting, question, request, emergency, statement, farewell]
- "urgency": one of [low, medium, high]
Return ONLY valid JSON."""

            response_text = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._generate(prompt)
            )
            import json

            clean = response_text.strip()
            if clean.startswith("```"):
                clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(clean)
        except Exception:
            return self._offline_intent(text)

    def add_context(self, sentence: str) -> None:
        """Add a completed sentence to the context buffer."""
        if sentence.strip():
            self._context_buffer.append(sentence.strip())
            if len(self._context_buffer) > 10:
                self._context_buffer = self._context_buffer[-10:]

    def clear_cache(self) -> None:
        """Clear the suggestion cache."""
        self._cache.clear()

    def _offline_complete(self, partial_text: str, num_suggestions: int) -> list[str]:
        """Offline sentence completion using common patterns."""
        text = partial_text.strip().lower()
        suggestions = []

        common_completions = {
            "i need": [
                "I need water",
                "I need help",
                "I need water please",
                "I need to rest",
                "I need assistance",
            ],
            "i want": [
                "I want to go home",
                "I want water",
                "I want to eat",
                "I want to talk",
                "I want help",
            ],
            "can you": [
                "Can you help me?",
                "Can you come here?",
                "Can you hear me?",
                "Can you call someone?",
                "Can you understand?",
            ],
            "help": [
                "Help me please",
                "Help me, I need assistance",
                "Help, call a doctor",
                "Help me get up",
                "Help me communicate",
            ],
            "hello": [
                "Hello, how are you?",
                "Hello, I need help",
                "Hello, can you hear me?",
                "Hello, nice to meet you",
                "Hello, I want to talk",
            ],
            "thank": [
                "Thank you very much",
                "Thank you for your help",
                "Thank you, I appreciate it",
                "Thanks a lot",
                "Thank you so much",
            ],
            "please": [
                "Please help me",
                "Please come here",
                "Please call for help",
                "Please listen to me",
                "Please wait",
            ],
            "where": [
                "Where is the bathroom?",
                "Where am I?",
                "Where is the exit?",
                "Where can I get help?",
                "Where are you going?",
            ],
            "what": [
                "What time is it?",
                "What is happening?",
                "What do you need?",
                "What should I do?",
                "What is your name?",
            ],
            "how": [
                "How are you?",
                "How can I help?",
                "How do I get there?",
                "How long will it take?",
                "How do you feel?",
            ],
        }

        for key, completions in common_completions.items():
            if text.startswith(key) or key.startswith(text):
                suggestions.extend(completions)
                break

        if not suggestions:
            suggestions = [
                f"{partial_text} ...",
                f"{partial_text} please",
                f"{partial_text}, can you help?",
                f"{partial_text}, thank you",
                f"{partial_text}, I need assistance",
            ]

        return suggestions[:num_suggestions]

    def _offline_correct(self, text: str) -> str:
        """Basic offline grammar correction."""
        corrections = {
            "helo": "hello",
            "hw": "how",
            "r": "are",
            "u": "you",
            "plz": "please",
            "thx": "thanks",
            "pls": "please",
            "hlp": "help",
            "wtr": "water",
            "nd": "need",
        }

        words = text.split()
        corrected = []
        for word in words:
            lower_word = word.lower()
            if lower_word in corrections:
                corrected.append(corrections[lower_word])
            else:
                corrected.append(word)

        result = " ".join(corrected)
        if result:
            result = result[0].upper() + result[1:]
        return result

    def _offline_intent(self, text: str) -> dict:
        """Basic offline intent detection."""
        text_lower = text.lower()

        emergency_words = ["help", "emergency", "doctor", "pain", "urgent", "call"]
        question_words = ["what", "where", "when", "how", "why", "who", "can", "do"]
        greeting_words = ["hello", "hi", "hey", "good morning", "good evening"]
        farewell_words = ["bye", "goodbye", "see you", "take care"]
        request_words = ["please", "need", "want", "give", "get"]

        if any(word in text_lower for word in emergency_words):
            return {"intent": "emergency request", "category": "emergency", "urgency": "high"}
        elif any(text_lower.startswith(word) for word in question_words):
            return {"intent": "asking question", "category": "question", "urgency": "low"}
        elif any(word in text_lower for word in greeting_words):
            return {"intent": "greeting", "category": "greeting", "urgency": "low"}
        elif any(word in text_lower for word in farewell_words):
            return {"intent": "farewell", "category": "farewell", "urgency": "low"}
        elif any(word in text_lower for word in request_words):
            return {"intent": "making request", "category": "request", "urgency": "medium"}
        else:
            return {"intent": "general statement", "category": "statement", "urgency": "low"}
