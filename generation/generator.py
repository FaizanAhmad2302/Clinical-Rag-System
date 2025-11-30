from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch


class ClinicalGenerator:
    def __init__(self, model_name="google/flan-t5-large", max_new_tokens=120):
        print("🧠 Loading FLAN-T5-Large model...")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.max_new_tokens = max_new_tokens

    def _clean_text(self, text: str) -> str:
        """
        Light cleaning of the flattened JSON text:
        remove noisy symbols and normalize whitespace.
        """
        replacements = {
            "$": " ",
            "_": " ",
            "{": " ",
            "}": " ",
            "[": " ",
            "]": " ",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
        return " ".join(text.split())

    def build_prompt(self, query, retrieved_docs):
        """
        Build a simple, robust prompt that:
        - Uses short cleaned snippets from the retrieved docs.
        - Does NOT force the model to say 'The evidence is insufficient'.
        """

        snippets = []
        for i, doc in enumerate(retrieved_docs):
            # Take first 350 characters of each doc (enough to hold key info)
            raw = doc["text"][:350]
            cleaned = self._clean_text(raw)
            snippets.append(f"[Doc {i+1}] {cleaned}")

        context = "\n\n".join(snippets)

        prompt = f"""
You are a clinical decision support assistant.

You are given context from real patient cases and diagnostic reasoning
trees. Based ONLY on this context, answer the clinical question.

Context:
{context}

Question:
{query}

Answer:
Provide a short, clinically accurate answer (1–3 sentences),
and, if possible, briefly explain the reasoning.
"""
        return prompt.strip()

    def generate(self, query, retrieved_docs):
        prompt = self.build_prompt(query, retrieved_docs)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,  # T5 input limit
        )

        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,   # deterministic, stable for assignment
        )

        response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return response
