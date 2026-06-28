"""
Chapter 19 - Sentiment Analysis with BERT
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Two ways to do sentiment analysis with BERT:
  1. Zero-shot: use a pre-trained pipeline (2 lines, no training)
  2. Fine-tuning: train BERT on your own labeled data

Requirements: pip install transformers datasets torch
"""

from transformers import pipeline

# ── Option 1: Zero-shot (no training needed) ──────────────────────────────
print("Option 1: Zero-shot sentiment analysis")
classifier = pipeline("sentiment-analysis")

reviews = [
    "The food was absolutely incredible. I will definitely be back!",
    "Terrible experience. The service was rude and the food was cold.",
    "It was okay. Nothing special but not bad either.",
]

for review in reviews:
    result = classifier(review)[0]
    print(f"  {result['label']:8s} ({result['score']:.1%}) | {review[:50]}...")


# ── Option 2: Fine-tune BERT on your own data ─────────────────────────────
print("\nOption 2: Fine-tuning BERT on custom data")

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# Your labeled data
training_data = [
    {"text": "Terrible experience, never again.",  "label": 0},
    {"text": "Absolutely loved it, highly recommend!", "label": 1},
    {"text": "Complete waste of money.",            "label": 0},
    {"text": "Outstanding quality and service.",   "label": 1},
    {"text": "Very disappointed with the product.","label": 0},
    {"text": "Exceeded all my expectations!",      "label": 1},
    # In a real project you would have thousands of examples
]

dataset = Dataset.from_list(training_data)

model_name = "distilbert-base-uncased"   # Smaller and faster than full BERT
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model      = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2
)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding=True, max_length=128)

dataset = dataset.map(tokenize, batched=True)
split   = dataset.train_test_split(test_size=0.2)

training_args = TrainingArguments(
    output_dir="./sentiment_model",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    learning_rate=2e-5,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=split["train"],
    eval_dataset=split["test"],
)

print("Starting fine-tuning...")
trainer.train()
print("\nFine-tuning complete!")
print("Model saved to ./sentiment_model")
