# Machine Learning: The Complete Beginner's Guide — Code Repository

**Author:** Md Shafiqul Baten Sumon  
**Book:** [Machine Learning: The Complete Beginner's Guide](https://www.amazon.com) on Amazon KDP  

This repository contains all the code examples from the book, organized by chapter.
Every file runs on its own. No setup is required beyond installing the dependencies.

---

## Quick Start

```bash
# 1. Clone this repo
git clone https://github.com/YOUR_USERNAME/ml-beginners-guide-code.git
cd ml-beginners-guide-code

# 2. Create a virtual environment
python -m venv ml_env
source ml_env/bin/activate   # Mac or Linux
# ml_env\Scripts\activate    # Windows

# 3. Install everything
pip install -r requirements.txt

# 4. Run your first ML program
python ch01_quick_start/quick_start.py
```

Or open any file in [Google Colab](https://colab.research.google.com) — no installation needed.

---

## What Is In Each Folder

| Folder | What You Learn | Key File |
|--------|---------------|----------|
| `ch01_quick_start` | Your first ML program in 10 lines | `quick_start.py` |
| `ch02_environment` | How to set up Python for ML | `setup.sh` |
| `ch03_numpy_math` | Vectors and matrices with NumPy | `vectors_and_matrices.py` |
| `ch04_supervised` | Random Forest for loan prediction | `random_forest_classifier.py` |
| `ch05_unsupervised` | K-Means customer segmentation | `kmeans_customer_segments.py` |
| `ch06_neural_networks` | Build a neuron from scratch | `neuron_from_scratch.py` |
| `ch07_debugging` | Debug a training loop that is not working | `debug_training_loop.py` |
| `ch08_deep_learning` | Train a digit classifier (98% accuracy) | `mnist_digit_classifier.py` |
| `ch09_cnns` | Visualize CNN filters | `cnn_filter_visualization.py` |
| `ch10_training_tricks` | Weight initialization | `weight_initialization.py` |
| `ch11_mixed_precision` | 2x faster training with FP16 | `mixed_precision_training.py` |
| `ch12_production_loop` | Full production training loop | `production_training_loop.py` |
| `ch13_regularization` | Dropout to prevent overfitting | `dropout_demo.py` |
| `ch15_transfer_learning` | Fine-tune ResNet-50 on your own images | `transfer_learning_resnet.py` |
| `ch16_computer_vision` | Object detection with YOLOv8 | `yolo_object_detection.py` |
| `ch17_nlp_embeddings` | BERT contextual word embeddings | `bert_word_embeddings.py` |
| `ch18_transformers` | Tokenizer and attention visualization | `bert_tokenizer_demo.py` |
| `ch19_llms` | Sentiment analysis with BERT | `bert_sentiment_analysis.py` |
| `ch20_llm_applications` | OpenAI, Claude, RAG, JSON extraction | `openai_api.py` |
| `ch26_eda` | Full exploratory data analysis | `exploratory_data_analysis.py` |
| `ch27_cross_validation` | Cross-validation with multiple metrics | `cross_validation.py` |

---

## Requirements

Everything you need is in `requirements.txt`. The main libraries:

- **numpy** — vectors and matrices
- **pandas** — data loading and manipulation
- **scikit-learn** — classical ML algorithms
- **torch / torchvision** — deep learning with PyTorch
- **transformers / datasets** — BERT and other language models
- **matplotlib / seaborn** — charts and visualization
- **ultralytics** — YOLOv8 object detection
- **langchain** — RAG and LLM chains
- **openai** — OpenAI API client
- **anthropic** — Anthropic Claude API client

---

## How to Use This Code

**If you are a beginner:**  
Start with `ch01_quick_start/quick_start.py`. Run it and see what happens.
Then read the book chapter for that code, and move to the next one.

**If you already know some Python:**  
Jump to any chapter that interests you. Every file has comments explaining each step.

**If you want to try on your own data:**  
Most files have a note near the top saying what to replace.
For example, `ch04_supervised` says: replace `loan_data.csv` with your own CSV file.

---

## Running in Google Colab

You do not need to install anything to use Google Colab.

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click **File > Open notebook > GitHub**
3. Paste this repo URL
4. Open any notebook
5. Click **Run**

---

## Questions or Issues?

If something does not work, check that you have installed the requirements first:

```bash
pip install -r requirements.txt
```

If you are still stuck, open an issue on GitHub.

---

## About the Book

This code comes from the book **Machine Learning: The Complete Beginner's Guide** by Md Shafiqul Baten Sumon.

The book explains every concept in plain English before showing any code.
It is designed for people with no prior ML experience.

Available on Amazon Kindle and paperback.

---

*Happy learning. The best way to understand ML is to run the code.*
