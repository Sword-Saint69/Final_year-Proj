# BERT Fine-Tuning for Cyberbullying Detection
#
# This script fine-tunes a pretrained BERT model for
# 3-class cyberbullying classification.
#
# Classes:
#
# 0 → normal
# 1 → cyberbullying / harassment
# 2 → hate_speech

print("# BERT Fine-Tuning for Cyberbullying Detection")
print("")
print("This script fine-tunes a pretrained BERT model for 3-class cyberbullying classification.")
print("")
print("Classes:")
print("")
print("0 → normal")
print("1 → cyberbullying / harassment")
print("2 → hate_speech")

# Install required packages (uncomment if needed)
# import subprocess
# import sys
# subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "accelerate", "scikit-learn", "torch", "pandas"])

import torch
import numpy as np
from transformers import BertForSequenceClassification, BertTokenizer
from torch.utils.data import DataLoader, Dataset
from transformers import AdamW
from sklearn.metrics import f1_score, classification_report
import pandas as pd
import os

print("\n## Installing required packages...")
print("Note: Make sure transformers, accelerate, scikit-learn, torch, and pandas are installed.")
print("If not, run: pip install transformers accelerate scikit-learn torch pandas")

print("\n## Importing required libraries...")
print("Libraries imported successfully")

# Device Setup
print("\n## Device Setup")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load Train / Validation / Test Sets
print("\n## Load Train / Validation / Test Sets")

# Look for files in a dataset folder
# First check dataset folder, then parent directory, then current directory
dataset_folder = "dataset"
if os.path.exists(dataset_folder):
    print(f"Found dataset folder '{dataset_folder}'. Looking for files there.")
    train_path = os.path.join(dataset_folder, "train.csv")
    val_path = os.path.join(dataset_folder, "val.csv")
    test_path = os.path.join(dataset_folder, "test.csv")
elif os.path.exists("../train.csv"):
    print("Dataset files found in parent directory. Looking there.")
    train_path = "../train.csv"
    val_path = "../val.csv"
    test_path = "../test.csv"
else:
    print(f"Dataset folder '{dataset_folder}' does not exist. Looking in current directory.")
    train_path = "train.csv"
    val_path = "val.csv"
    test_path = "test.csv"

try:
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Train dataset shape: {train_df.shape}")
    print(f"Validation dataset shape: {val_df.shape}")
    print(f"Test dataset shape: {test_df.shape}")
    print(train_df.head())
except FileNotFoundError as e:
    print(f"File not found: {e}")
    print("Looking for files in current directory...")
    
    # Try loading from current directory
    try:
        train_df = pd.read_csv("train.csv")
        val_df = pd.read_csv("val.csv")
        test_df = pd.read_csv("test.csv")
        
        print(f"Train dataset shape: {train_df.shape}")
        print(f"Validation dataset shape: {val_df.shape}")
        print(f"Test dataset shape: {test_df.shape}")
        print(train_df.head())
    except FileNotFoundError as e2:
        print(f"Files not found in current directory either: {e2}")
        print("Please ensure train.csv, val.csv, and test.csv are available in the 'dataset' folder or current directory.")
        exit(1)

# Initialize BERT Tokenizer and Tokenize Texts
print("\n## Initialize BERT Tokenizer and Tokenize Texts")

# Initialize the tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
print("BERT tokenizer initialized successfully")

# Define tokenization function
def tokenize_texts(texts, max_length=128):
    return tokenizer(
        texts.tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

print("Tokenizing the texts...")
# Tokenize the texts
X_train = tokenize_texts(train_df["text"])
X_val = tokenize_texts(val_df["text"])
X_test = tokenize_texts(test_df["text"])

# Convert labels to tensors
y_train = torch.tensor(train_df["label"].values)
y_val = torch.tensor(val_df["label"].values)
y_test = torch.tensor(test_df["label"].values)

print("Texts tokenized successfully")

# Create PyTorch Dataset Class
print("\n## Create PyTorch Dataset Class")

class CyberbullyingDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)

# Build dataset objects
train_dataset = CyberbullyingDataset(X_train, y_train)
val_dataset = CyberbullyingDataset(X_val, y_val)
test_dataset = CyberbullyingDataset(X_test, y_test)

print(f"Dataset objects created successfully: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

# Load Pretrained BERT Model
print("\n## Load Pretrained BERT Model")

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3
)

model.to(device)
print("BERT model loaded and moved to device successfully")

# Create DataLoaders
print("\n## Create DataLoaders")

BATCH_SIZE = 16

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"DataLoaders created with batch size: {BATCH_SIZE}")

# Optimizer
print("\n## Optimizer")

optimizer = AdamW(model.parameters(), lr=2e-5)
print(f"Optimizer created with learning rate: {2e-5}")

# Training & Validation Loop
print("\n## Training & Validation Loop")

EPOCHS = 3

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    # -------- TRAIN --------
    model.train()
    train_loss = 0

    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()

        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)

        loss = outputs.loss
        train_loss += loss.item()

        loss.backward()
        optimizer.step()
        
        # Print progress every 100 batches
        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")

    avg_train_loss = train_loss / len(train_loader)
    print(f"Training Loss: {avg_train_loss:.4f}")

    # -------- VALIDATE --------
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)

            logits = outputs.logits
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())

    f1 = f1_score(labels, preds, average="macro")
    print(f"Validation F1 (macro): {f1:.4f}")

print("\n## Training completed!")
print("\n🧠 WHAT TO EXPECT (REALISTIC)")
print("Epoch 1: slow, noisy")
print("Epoch 2: big jump")
print("Epoch 3: stable")
print("Macro F1 > 0.75 is good")
print("Hate speech usually hardest class")

print("\n## Save Tokenized Data in a Folder")

# Create a folder to save tokenized data
tokenized_data_folder = "tokenized_data"
os.makedirs(tokenized_data_folder, exist_ok=True)

# Save tokenized data in the folder
torch.save(X_train, os.path.join(tokenized_data_folder, "X_train.pt"))
torch.save(X_val, os.path.join(tokenized_data_folder, "X_val.pt"))
torch.save(X_test, os.path.join(tokenized_data_folder, "X_test.pt"))

torch.save(y_train, os.path.join(tokenized_data_folder, "y_train.pt"))
torch.save(y_val, os.path.join(tokenized_data_folder, "y_val.pt"))
torch.save(y_test, os.path.join(tokenized_data_folder, "y_test.pt"))

print(f"Tokenized data saved in '{tokenized_data_folder}' folder as .pt files")

# Information about files created
print("\nFiles created:")
print(f"{tokenized_data_folder}/X_train.pt")
print(f"{tokenized_data_folder}/X_val.pt")
print(f"{tokenized_data_folder}/X_test.pt")
print(f"{tokenized_data_folder}/y_train.pt")
print(f"{tokenized_data_folder}/y_val.pt")
print(f"{tokenized_data_folder}/y_test.pt")

print("\n📘 LOAD TOKENIZED DATA LATER")
print(f"X_train = torch.load('{tokenized_data_folder}/X_train.pt')")
print(f"y_train = torch.load('{tokenized_data_folder}/y_train.pt')")
print(f"X_val = torch.load('{tokenized_data_folder}/X_val.pt')")
print(f"y_val = torch.load('{tokenized_data_folder}/y_val.pt')")
print(f"X_test = torch.load('{tokenized_data_folder}/X_test.pt')")
print(f"y_test = torch.load('{tokenized_data_folder}/y_test.pt')")