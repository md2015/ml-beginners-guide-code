"""
Chapter 12 - Production Training Loop
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

This is a real-world training loop you can use on actual projects.
It includes:
  - Mixed precision for 2x speedup
  - OneCycleLR learning rate scheduling
  - Early stopping to avoid overfitting
  - Automatic checkpointing (saves the best model)
  - Full logging

Requirements: pip install torch
"""

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
import os
import time


def train_model(model, train_loader, val_loader,
                epochs=50, lr=3e-4, patience=10,
                checkpoint_dir='checkpoints'):
    """
    Production-ready training loop.

    Args:
        model:          Your PyTorch model
        train_loader:   DataLoader for training data
        val_loader:     DataLoader for validation data
        epochs:         Maximum number of training epochs
        lr:             Peak learning rate for OneCycleLR
        patience:       Stop if no improvement after this many epochs
        checkpoint_dir: Folder to save the best model

    Returns:
        model:    Loaded with the best weights found during training
        history:  Dict of train_loss, val_loss, val_acc, lr per epoch
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Training on: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = OneCycleLR(optimizer, max_lr=lr,
                            steps_per_epoch=len(train_loader),
                            epochs=epochs)
    scaler = GradScaler()   # For mixed precision training

    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'lr': []}

    for epoch in range(epochs):
        # ── Training phase ──────────────────────────────────────────────
        model.train()
        train_losses = []
        t0 = time.time()

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast():   # Forward pass in FP16
                logits = model(X_batch)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_losses.append(loss.item())

        # ── Validation phase ─────────────────────────────────────────────
        model.eval()
        val_losses = []
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                with autocast():
                    logits = model(X_batch)
                    loss = criterion(logits, y_batch)
                val_losses.append(loss.item())
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        val_acc    = correct / total
        cur_lr     = scheduler.get_last_lr()[0]
        elapsed    = time.time() - t0

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(cur_lr)

        print(f"Epoch {epoch+1:03d}/{epochs} | "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"Acc: {val_acc:.1%} | LR: {cur_lr:.2e} | {elapsed:.0f}s")

        # ── Save best model ──────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, f'{checkpoint_dir}/best_model.pth')
            print(f"  Saved best model (val_loss={val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Reload best weights before returning
    checkpoint = torch.load(f'{checkpoint_dir}/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\nBest val_loss: {best_val_loss:.4f} at epoch {checkpoint['epoch']+1}")
    return model, history
