
import pandas as pd
import torch
from transformers import BertTokenizer
from torch.utils.data import Dataset
import os


print("# BERT Tokenization")
print("")
print("This script tokenizes the cyberbullying dataset using a pretrained BERT tokenizer.")
print("")
print("Output:")
print("- input_ids")
print("- attention_mask")

print("\n## Importing necessary libraries")
try:
    import pandas as pd
    import torch
    from transformers import BertTokenizer
    from torch.utils.data import Dataset
    print("Libraries imported successfully")
except ImportError as e:
    print(f"Import error: {e}")
    exit(1)

print("\n## Load Train / Validation / Test Sets")

dataset_folder = "dataset"
if not os.path.exists(dataset_folder):
    print(f"Dataset folder '{dataset_folder}' does not exist. Looking in current directory.")
    dataset_folder = ""

train_path = os.path.join(dataset_folder, "train.csv")
val_path = os.path.join(dataset_folder, "val.csv")
test_path = os.path.join(dataset_folder, "test.csv")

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


print("\n## Initialize BERT Tokenizer")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
print("BERT tokenizer initialized successfully")

print("\n## Tokenization Function")
print("Why max_length=128?")
print("")
print("Tweets & comments are short")
print("Faster training")
print("Lower memory")
print("No performance loss")

def tokenize_texts(texts, max_length=128):
    return tokenizer(
        texts.tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )


print("\n## Tokenize All Splits")
X_train = tokenize_texts(train_df["text"])
X_val   = tokenize_texts(val_df["text"])
X_test  = tokenize_texts(test_df["text"])

y_train = torch.tensor(train_df["label"].values)
y_val   = torch.tensor(val_df["label"].values)
y_test  = torch.tensor(test_df["label"].values)

print("Tokenization completed for all splits")

print("\n## Inspect Tokenized Output")
print("Expected:")
print("dict_keys(['input_ids', 'attention_mask'])")
print("(batch_size, 128)")

print(X_train.keys())
print(X_train["input_ids"].shape)
print(X_train["attention_mask"].shape)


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

print("PyTorch Dataset class created successfully")


print("\n## Build Dataset Objects")
train_dataset = CyberbullyingDataset(X_train, y_train)
val_dataset   = CyberbullyingDataset(X_val, y_val)
test_dataset  = CyberbullyingDataset(X_test, y_test)

print(len(train_dataset), len(val_dataset), len(test_dataset))
print("Dataset objects created successfully")