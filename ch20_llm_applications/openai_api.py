"""
Chapter 20 - Using the OpenAI GPT API
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Make your first call to GPT-4.
Get your API key from: https://platform.openai.com/api-keys

Requirements: pip install openai
"""

from openai import OpenAI

# Replace with your actual API key
# Or set the environment variable: export OPENAI_API_KEY=your-key
client = OpenAI(api_key="your-api-key")

response = client.chat.completions.create(
    model="gpt-4-turbo",
    messages=[
        {"role": "system", "content": "You are a helpful ML tutor."},
        {"role": "user",   "content": "Explain gradient descent in simple terms."}
    ],
    max_tokens=500,
    temperature=0.7   # 0 = deterministic, 1 = creative, 2 = very random
)

print(response.choices[0].message.content)
print(f"\nTokens used: {response.usage.total_tokens}")
