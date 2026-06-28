#!/bin/bash
# Chapter 2 - Setting Up a Python ML Environment
# Book: Machine Learning: The Complete Beginner's Guide
# Author: Md Shafiqul Baten Sumon
#
# Run these commands in your terminal one by one.

# 1. Create an isolated environment
python -m venv ml_env
source ml_env/bin/activate    # Mac or Linux
# ml_env\Scripts\activate     # Windows (use this line instead)

# 2. Install core libraries
pip install numpy pandas matplotlib scikit-learn
pip install torch torchvision    # PyTorch for deep learning
pip install jupyter              # Interactive notebooks
pip install transformers datasets # HuggingFace for NLP

# 3. Start Jupyter notebook (opens in your browser)
jupyter notebook

# 4. Verify everything is installed
python -c "import sklearn; print('scikit-learn:', sklearn.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import transformers; print('Transformers:', transformers.__version__)"
