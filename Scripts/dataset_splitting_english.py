import pandas as pd
from sklearn.model_selection import train_test_split



print("# Train / Validation / Test Split")
print("")
print("This script splits the merged cyberbullying dataset into:")
print("- Train set")
print("- Validation set")
print("- Test set")
print("")
print("The split is stratified to preserve label distribution.")

print("\n## Load final dataset")
df = pd.read_csv("cyberbullying_final_dataset.csv")
print(df.head())

print("\n## Check label distribution")
label_dist = df["label"].value_counts(normalize=True)
print(label_dist)

print("\nThis tells you how imbalanced the data is (expected).")

print("\n## Split into train and temporary set (80 / 20)")
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print(f"Train set shape: {train_df.shape}, Temporary set shape: {temp_df.shape}")

print("\n## Split temporary set into validation and test (10 / 10)")
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["label"]
)

print(f"Validation set shape: {val_df.shape}, Test set shape: {test_df.shape}")

print("\n## Verify label distribution across splits")
print("Train set:")
train_label_dist = train_df["label"].value_counts(normalize=True)
print(train_label_dist)

print("\nValidation set:")
val_label_dist = val_df["label"].value_counts(normalize=True)
print(val_label_dist)

print("\nTest set:")
test_label_dist = test_df["label"].value_counts(normalize=True)
print(test_label_dist)

print("\nIf distributions are similar → you did it right.")

print("\n## Save split datasets")
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("Saved train.csv, val.csv, test.csv")

print("\n Output files (you must have these)")
print("train.csv")
print("val.csv")
print("test.csv")
print("\nEach contains:")
print("text,label")