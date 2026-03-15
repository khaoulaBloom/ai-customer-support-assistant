import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from torch.utils.data import TensorDataset, DataLoader

from model import TicketClassifier
from vocabulary import build_vocab, encode_text
from data_preprocessing import clean_text
from labeling import assign_label
from gensim.models import Word2Vec

print("Loading dataset...")

project_root = Path(__file__).resolve().parents[1]

df = pd.read_csv(project_root / "data/processed/clean_customer_messages.csv")
df = df.sample(20000)

print("Dataset size:", len(df))

df["clean_text"] = df["text"].apply(clean_text)

df["label"] = df["clean_text"].apply(assign_label)

encoder = LabelEncoder()

df["label_id"] = encoder.fit_transform(df["label"])

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

print("Building vocabulary...")

vocab = build_vocab(train_df["clean_text"], max_size=5000)

from gensim.models import Word2Vec
import numpy as np

print("Loading Word2Vec model...")

w2v_model = Word2Vec.load(str(project_root / "models" / "word2vec.model"))

embedding_dim = 100

print("Building embedding matrix...")

embedding_matrix = np.zeros((len(vocab) + 1, embedding_dim))

for word, idx in vocab.items():

    if word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float)

print("Encoding text...")

train_df["encoded"] = train_df["clean_text"].apply(
    lambda x: encode_text(x, vocab)
)

test_df["encoded"] = test_df["clean_text"].apply(
    lambda x: encode_text(x, vocab)
)

X_train = torch.tensor(train_df["encoded"].tolist())
y_train = torch.tensor(train_df["label_id"].tolist()).long()

X_test = torch.tensor(test_df["encoded"].tolist())
y_test = torch.tensor(test_df["label_id"].tolist()).long()

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

print("Initializing model...")

vocab_size = len(vocab) + 1
embed_dim = 100
num_classes = len(encoder.classes_)

model = TicketClassifier(
    vocab_size=len(vocab) + 1,
    embed_dim=embedding_dim,
    num_classes=num_classes,
    embedding_matrix=embedding_matrix
)


criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Starting training...")

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

print("Evaluating model...")

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        outputs = model(X_batch)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == y_batch).sum().item()

        total += y_batch.size(0)

accuracy = correct / total

print("Test Accuracy:", accuracy)

model_path = project_root / "models" / "ticket_classifier.pt"
model_path.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "classes": encoder.classes_.tolist(),
        "embedding_dim": embedding_dim,
    },
    model_path,
)

print("Saved model artifacts to:", model_path)
