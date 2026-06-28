"""
Chapter 20 - Using the Anthropic Claude API
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Make your first call to Claude (Anthropic's AI model).
Get your API key from: https://console.anthropic.com

Requirements: pip install anthropic
"""

import anthropic

# Replace with your actual API key
# Or set the environment variable: export ANTHROPIC_API_KEY=your-key
client = anthropic.Anthropic(api_key="your-api-key")

message = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=500,
    messages=[
        {"role": "user", "content": "Explain the transformer architecture simply."}
    ]
)

print(message.content[0].text)
print(f"\nInput tokens:  {message.usage.input_tokens}")
print(f"Output tokens: {message.usage.output_tokens}")
