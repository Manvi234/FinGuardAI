import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class LLMService:
    """
    Service for interacting with the Groq API.
    """
    def __init__(self, model_id="llama-3.1-8b-instant"):
        """
        Initializes the Groq client.
        """
        try:
            self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
            self.model_id = model_id
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Groq client: {e}. Please ensure GROQ_API_KEY is set in your .env file.")

    def _query_groq(self, messages, max_new_tokens):
        """Helper function to query the Groq API."""
        chat_completion = self.client.chat.completions.create(
            messages=messages,
            model=self.model_id,
            temperature=0.5,
            max_tokens=max_new_tokens,
            top_p=1,
            stop=None,
        )
        return chat_completion.choices[0].message.content.strip()

    def generate_detection_prediction(self, transaction_data: str) -> str:
        """
        Generates a fraud detection prediction using the Groq API.
        Returns "1" for fraudulent, "0" for not fraudulent.
        """
        messages = [
            {"role": "system", "content": "You are a highly specialized fraud detection model. Your only task is to classify a transaction. Respond with only the digit '1' for fraudulent or '0' for not fraudulent. Do not provide any other text, symbols, or explanation."},
            {"role": "user", "content": f"Classify the following transaction data: {transaction_data}"},
        ]
        
        # Robust parsing to find the first digit in the response
        generated_text = self._query_groq(messages, max_new_tokens=2)
        for char in generated_text:
            if char in ['0', '1']:
                return char
        
        # Fallback if no digit is found
        return "0"
    
    def generate_narrative_explanation(self, transaction_data: str, rag_context: str, detection_result: str) -> str:
        """
        Generates a narrative explanation using the Groq API.
        """
        messages = [
            {"role": "system", "content": "You are a senior financial fraud analyst. Your task is to write a brief, clear narrative explaining a fraud detection result for another analyst to review. Use the provided data and context."},
            {"role": "user", "content": (
                "Please generate an explanation for the following case:\n"
                f"## Transaction Data:\n{transaction_data}\n\n"
                f"## Detection Result:\n{detection_result}\n\n"
                f"## Context from Knowledge Base:\n{rag_context}"
            )},
        ]
        return self._query_groq(messages, max_new_tokens=256)
