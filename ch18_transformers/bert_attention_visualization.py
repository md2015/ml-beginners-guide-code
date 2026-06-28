"""
Chapter 18 - BERT Attention Visualization
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

See what BERT "pays attention to" when reading a sentence.
We visualize which words each word focuses on.

Requirements: pip install transformers torch matplotlib
"""

from transformers import AutoTokenizer, AutoModel
import torch
import matplotlib.pyplot as plt
import numpy as np

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model     = AutoModel.from_pretrained("bert-base-uncased", output_attentions=True)
model.eval()

# Sentence with an ambiguous pronoun
sentence = "The trophy didn't fit in the suitcase because it was too large."
inputs   = tokenizer(sentence, return_tensors="pt")
tokens   = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

with torch.no_grad():
    outputs = model(**inputs)

# outputs.attentions has 12 layers, each with 12 attention heads
# Shape of each: [1, 12, seq_len, seq_len]
attentions = outputs.attentions

# Look at the last layer (most semantic), first head
layer        = 11
head         = 0
attn_weights = attentions[layer][0, head].numpy()

# Find the position of "it" in the token list
it_positions = [i for i, t in enumerate(tokens) if t == 'it']
if not it_positions:
    print("Token 'it' not found")
else:
    it_pos = it_positions[0]

    # Plot attention FROM "it" TO all other tokens
    plt.figure(figsize=(12, 5))
    bars = plt.bar(range(len(tokens)), attn_weights[it_pos], color='steelblue')

    # Highlight the word "trophy" in a different color
    for i, tok in enumerate(tokens):
        if tok in ['trophy', 'suitcase']:
            bars[i].set_color('orange')

    plt.xticks(range(len(tokens)), tokens, rotation=45, ha='right')
    plt.title(f"Attention from 'it' to all tokens\n"
              f"(Layer {layer+1}, Head {head+1})\n"
              f"Orange = candidates for what 'it' refers to")
    plt.ylabel("Attention weight")
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=100)
    print("Saved attention_visualization.png")
    print("\nIf BERT understands the sentence, 'trophy' should have")
    print("higher attention than 'suitcase' — because the trophy is too large.")
