"""
Chapter 20 - LLM Structured Output (JSON)
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Extract structured JSON data from messy text using GPT-4.
This is one of the most useful LLM patterns in production.

Requirements: pip install openai
"""

import openai
import json

client = openai.OpenAI(api_key="your-api-key")


def extract_product_info(review_text: str) -> dict:
    """
    Extract structured product info from an unstructured review.
    Returns a dictionary with standardized fields.
    """
    prompt = f"""Extract product information from this review.
Respond ONLY with valid JSON. No preamble, no markdown, no explanation.

JSON Schema:
{{
  "product_name": "string",
  "rating": integer (1-5),
  "pros": ["list", "of", "positive", "aspects"],
  "cons": ["list", "of", "negative", "aspects"],
  "would_recommend": boolean,
  "summary": "one sentence summary"
}}

Review: {review_text}

JSON:"""

    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,   # Low temperature = consistent formatting
        max_tokens=500
    )

    raw = response.choices[0].message.content.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON", "raw": raw}


# Test it
review = (
    "This laptop is incredibly fast, the screen is gorgeous and colors pop. "
    "Battery lasts 12 hours which is amazing. However, the keyboard is a bit "
    "shallow for my taste and it gets warm during heavy tasks. Overall, 4 stars."
)

result = extract_product_info(review)
print(json.dumps(result, indent=2))
