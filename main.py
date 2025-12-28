import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, log_loss, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import os
import numpy as np
import time
import gc
import matplotlib.pyplot as plt
import random

from model import DeepFM
from data_utils import preprocess_data, CTRDataset

# Configuration
BATCH_SIZE = 1024 
LEARNING_RATE = 0.001 
EPOCHS = 50 
EMBEDDING_SIZE = 16
HIDDEN_DIMS = [256, 128, 64]
DROPOUT = 0.5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_ROWS_TRAIN = 1000000

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EarlyStopping:
    def __init__(self, patience=7, delta=0.001): 
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_auc = 0

    def __call__(self, val_auc, model, path):
        score = val_auc
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_auc, model, path)
            self.best_auc = val_auc
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_auc, model, path)
            self.best_auc = val_auc
            self.counter = 0

    def save_checkpoint(self, val_auc, model, path):
        print(f'Validation AUC increased ({self.best_auc:.6f} --> {val_auc:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path)

def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for i, (X, y) in enumerate(loader):
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y.unsqueeze(1))
        loss.backward()
        
        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        
        if (i + 1) % 100 == 0:
            print(f"  Step {i+1}/{len(loader)} - Loss: {loss.item():.4f}")
            
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            output = model(X)
            output = torch.sigmoid(output)
            predictions.extend(output.cpu().numpy())
            targets.extend(y.cpu().numpy())
    
    preds = [p[0] for p in predictions]
    targets = [t for t in targets]
    
    try:
        auc = roc_auc_score(targets, preds)
    except:
        auc = 0.5
        
    ll = log_loss(targets, preds)
    
    # Calculate best F1 and Accuracy
    best_f1 = 0
    best_thresh = 0.5
    best_acc = 0
    
    # Simple search
    for thresh in np.arange(0.1, 0.9, 0.05):
        binary_preds = [1 if p > thresh else 0 for p in preds]
        f1 = f1_score(targets, binary_preds)
        acc = accuracy_score(targets, binary_preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_acc = acc
            
    # Also get default accuracy
    default_acc = accuracy_score(targets, [1 if p > 0.5 else 0 for p in preds])
    
    return auc, ll, best_f1, best_thresh, best_acc, default_acc

def plot_history(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(15, 10)) # Increased height for 2x2
    
    # Plot Loss
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_logloss'], 'r-', label='Val LogLoss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot AUC
    plt.subplot(2, 2, 2)
    plt.plot(epochs, history['val_auc'], 'g-', label='Val AUC')
    plt.title('Validation AUC')
    plt.xlabel('Epochs')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    
    # Plot F1
    plt.subplot(2, 2, 3)
    plt.plot(epochs, history['val_f1'], 'm-', label='Val F1')
    plt.title('Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid(True)

    # Plot Accuracy
    plt.subplot(2, 2, 4)
    plt.plot(epochs, history['val_acc'], 'c-', label='Val Accuracy (Best F1 Thresh)')
    plt.plot(epochs, history['val_default_acc'], 'k--', label='Val Accuracy (Thresh=0.5)')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("Training metrics plot saved to training_metrics.png")

def main():
    print("Starting execution...", flush=True)
    seed_everything(42)
    print("Random seed set to 42", flush=True)
    
    print(f"Using device: {DEVICE}", flush=True)
    print(f"Config: Embed={EMBEDDING_SIZE}, Hidden={HIDDEN_DIMS}, LR={LEARNING_RATE}, Rows={N_ROWS_TRAIN}", flush=True)
    
    train_path = r'f:\desktop\智能推荐系统\大作业\train.csv'
    test_path = r'f:\desktop\智能推荐系统\大作业\test.csv'
    
    if os.path.exists(train_path):
        print(f"Loading real data from {train_path}...", flush=True)
        try:
            train_df = pd.read_csv(train_path, dtype={'id': str}, nrows=N_ROWS_TRAIN)
            if os.path.exists(test_path):
                # Load full test set for Kaggle submission
                print(f"Loading full test data from {test_path}...", flush=True)
                test_df = pd.read_csv(test_path, dtype={'id': str}) 
            else:
                test_df = None
        except Exception as e:
            print(f"Error loading data: {e}")
            return
    else:
        print(f"Train file not found at {train_path}. Please check path.")
        return

    print(f"Train shape: {train_df.shape}")
    
    print("Preprocessing data...", flush=True)
    train_processed, test_processed, feat_sizes, features = preprocess_data(train_df, test_df, min_freq=10)
    
    del train_df, test_df
    gc.collect()
    
    print(f"Feature sizes (vocab): {feat_sizes}", flush=True)
    
    X = train_processed[features].values
    y = train_processed['click'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)
    
    train_dataset = CTRDataset(X_train, y_train)
    val_dataset = CTRDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("Initializing DeepFM model...", flush=True)
    model = DeepFM(feat_sizes, embedding_size=EMBEDDING_SIZE, hidden_dims=HIDDEN_DIMS, dropout=DROPOUT).to(DEVICE)
    
    # Use AdamW for better regularization
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # Scheduler: CosineAnnealingLR for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # Dynamic Class Weighting
    num_pos = np.sum(y_train)
    num_neg = len(y_train) - num_pos
    pos_weight_val = num_neg / num_pos
    print(f"Calculated pos_weight based on training data: {pos_weight_val:.4f}", flush=True)
    
    pos_weight = torch.tensor([pos_weight_val]).to(DEVICE) 
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Early Stopping with increased patience
    early_stopping = EarlyStopping(patience=7, delta=0.001)
    
    history = {
        'train_loss': [],
        'val_auc': [],
        'val_logloss': [],
        'val_f1': [],
        'val_acc': [],
        'val_default_acc': []
    }
    
    print("Starting training...", flush=True)
    for epoch in range(EPOCHS):
        loss = train(model, train_loader, optimizer, criterion, DEVICE)
        auc, ll, f1, best_thresh, best_acc, default_acc = evaluate(model, val_loader, DEVICE)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {loss:.4f} - Val AUC: {auc:.4f} - Val Acc: {best_acc:.4f} (Def: {default_acc:.4f}) - Val F1: {f1:.4f} (Thresh: {best_thresh:.2f})", flush=True)
        
        history['train_loss'].append(loss)
        history['val_auc'].append(auc)
        history['val_logloss'].append(ll)
        history['val_f1'].append(f1)
        history['val_acc'].append(best_acc)
        history['val_default_acc'].append(default_acc)
        
        scheduler.step()
        early_stopping(auc, model, 'best_model.pth')
        
        if early_stopping.early_stop:
            print("Early stopping")
            break
    
    print("Plotting metrics...", flush=True)
    plot_history(history)
            
    model.load_state_dict(torch.load('best_model.pth'))
        
    if test_processed is not None:
        print("Generating predictions for test set...", flush=True)
        X_test = test_processed[features].values
        test_dataset = CTRDataset(X_test)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        model.eval()
        predictions = []
        with torch.no_grad():
            for X in test_loader:
                X = X.to(DEVICE)
                output = model(X)
                output = torch.sigmoid(output)
                predictions.extend(output.cpu().numpy())
        
        preds = [p[0] for p in predictions]
        
        print("Reloading Test IDs for submission...")
        # Load full test IDs
        test_ids = pd.read_csv(test_path, usecols=['id'], dtype={'id': str})
        submission = pd.DataFrame({
            'id': test_ids['id'],
            'click': preds
        })
        
        submission.to_csv('submission.csv', index=False)
        print("Submission saved to submission.csv")

if __name__ == '__main__':
    main()
