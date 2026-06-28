"""
Chapter 18 - BERT Tokenizer Deep Dive
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Learn how BERT splits words into tokens.
It uses WordPiece tokenization: rare words get split into pieces.

Requirements: pip install transformers
"""

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

# Basic tokenization
text   = "The transformer architecture revolutionized NLP."
tokens = tokenizer.tokenize(text)
print("Original text:")
print(f"  {text}")
print("\nTokens:")
print(f"  {tokens}")
print("\nNote how 'revolutionized' is split into 'revolution' + '##ized'")
print("The ## means this piece continues from the previous token")

# Token IDs
ids = tokenizer.encode(text, add_special_tokens=True)
print(f"\nToken IDs: {ids}")
print("101 = [CLS] (start), 102 = [SEP] (end)")

# Decode back to text
decoded = tokenizer.decode(ids)
print(f"\nDecoded: {decoded}")

# Batch processing with padding
print("\n--- Batch Processing ---")
sentences = [
    "Short sentence.",
    "This is a much longer sentence with more words in it.",
    "Medium length sentence here."
]

encoded = tokenizer(
    sentences,
    padding=True,       # Pad short sentences to match the longest
    truncation=True,    # Cut sentences that are too long
    max_length=512,
    return_tensors='pt'
)

print(f"Input IDs shape: {encoded['input_ids'].shape}")
print("(3 sentences, all padded to same length)\n")

print("Attention mask (1=real token, 0=padding):")
for i, (sent, mask) in enumerate(zip(sentences, encoded['attention_mask'])):
    real_tokens = mask.sum().item()
    print(f"  Sentence {i+1}: {real_tokens} real tokens | {sent[:40]}...")
