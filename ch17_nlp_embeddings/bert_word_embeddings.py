"""
Chapter 17 - BERT Word Embeddings
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

BERT turns words into numbers (vectors).
The same word gets different numbers depending on context.
"bank" in "river bank" is different from "bank" in "bank account".

Requirements: pip install transformers torch
"""

from transformers import AutoTokenizer, AutoModel
import torch

# Load BERT (downloads on first run, about 440 MB)
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model     = AutoModel.from_pretrained('bert-base-uncased')
model.eval()

print("BERT loaded successfully\n")

# Get embeddings for a sentence
sentence = "The bank near the river was flooded"
inputs   = tokenizer(sentence, return_tensors='pt')

with torch.no_grad():
    outputs = model(**inputs)

# Each token gets a 768-dimensional vector
embeddings = outputs.last_hidden_state[0]
tokens     = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

print(f"Sentence: {sentence}")
print(f"Tokens: {tokens}")
print(f"\nEach token -> {embeddings.shape[1]}-dimensional vector")

# Show the first 5 values for each token
print("\nFirst 5 dimensions of each token's embedding:")
for i, (tok, emb) in enumerate(zip(tokens, embeddings)):
    print(f"  {tok:15s}: {emb[:5].numpy().round(3)}")

# The cool thing: run the same word in two different contexts
# and compare how different the embeddings are
sentences = [
    "I went to the bank to deposit money",
    "We sat on the bank of the river"
]

embeddings_list = []
for sent in sentences:
    inputs = tokenizer(sent, return_tensors='pt')
    with torch.no_grad():
        out = model(**inputs)
    toks = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    # Find "bank" token
    bank_idx = [i for i, t in enumerate(toks) if t == 'bank'][0]
    embeddings_list.append(out.last_hidden_state[0][bank_idx])

# Cosine similarity between the two "bank" embeddings
cos = torch.nn.CosineSimilarity(dim=0)
similarity = cos(embeddings_list[0], embeddings_list[1]).item()
print(f"\nCosine similarity between the two 'bank' embeddings: {similarity:.3f}")
print("(1.0 = identical, 0.0 = completely different)")
print("BERT gives different embeddings for the same word in different contexts!")
