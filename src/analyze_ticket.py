import torch
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import LabelEncoder
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

from model import TicketClassifier
from vocabulary import build_vocab, encode_text
from data_preprocessing import clean_text
from labeling import assign_label
from summarizer import summarize_ticket as generate_ticket_summary

try:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
except NameError:
    PROJECT_ROOT = Path.cwd()
    if not (PROJECT_ROOT / "data").exists() and (PROJECT_ROOT.parent / "data").exists():
        PROJECT_ROOT = PROJECT_ROOT.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_customer_messages.csv"
W2V_PATH = PROJECT_ROOT / "models" / "word2vec.model"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "ticket_classifier.pt"


print("Loading dataset...")
df = pd.read_csv(DATA_PATH).dropna(subset=["text"])

# Keep a manageable sample for similarity search during development
df = df.sample(min(10000, len(df)), random_state=42).copy()

df["clean_text"] = df["text"].apply(clean_text)
df["label"] = df["clean_text"].apply(assign_label)



print("Preparing label encoder and vocabulary...")
label_encoder = LabelEncoder()
label_encoder.fit(df["label"])

vocab = build_vocab(df["clean_text"], max_size=5000)



print("Loading Word2Vec model...")
w2v_model = Word2Vec.load(str(W2V_PATH))
checkpoint = torch.load(CLASSIFIER_PATH, map_location=torch.device("cpu"))
state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

if isinstance(checkpoint, dict) and "vocab" in checkpoint:
    vocab = checkpoint["vocab"]

if isinstance(checkpoint, dict) and "classes" in checkpoint:
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(checkpoint["classes"])

embedding_dim = checkpoint.get("embedding_dim", 100) if isinstance(checkpoint, dict) else 100

embedding_matrix = np.zeros((len(vocab) + 1, embedding_dim))

for word, idx in vocab.items():
    if word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float)



print("Loading classifier model...")
num_classes = len(label_encoder.classes_)

model = TicketClassifier(
    vocab_size=len(vocab) + 1,
    embed_dim=embedding_dim,
    num_classes=num_classes,
    embedding_matrix=embedding_matrix
)

model.load_state_dict(state_dict)
model.eval()



print("Loading summarization model...")


responses = {
    "billing": "We’re sorry about the payment issue. Please verify your billing information or contact support for assistance.",
    "account": "Please try resetting your password using the 'Forgot Password' option. If the issue continues, contact our support team.",
    "technical": "We’re sorry for the inconvenience. Please try restarting the app or reinstalling it. If the problem continues, contact support.",
    "refund": "We understand your concern. Our support team will review your refund request and get back to you shortly.",
    "subscription": "You can manage or update your subscription from your account settings. If you experience issues, our support team can help.",
    "general": "Thank you for reaching out. Our support team will review your request and assist you shortly."
}


def sentence_embedding(sentence: str) -> np.ndarray:
    words = clean_text(sentence).split()
    vectors = [w2v_model.wv[word] for word in words if word in w2v_model.wv]

    if not vectors:
        return np.zeros(w2v_model.vector_size)

    return np.mean(vectors, axis=0)


print("Building similarity index...")
df["embedding"] = df["text"].apply(sentence_embedding)
embeddings_matrix = np.vstack(df["embedding"].values)



def predict_category(text: str) -> str:
    cleaned = clean_text(text)
    heuristic_category = assign_label(cleaned)

    # Prefer deterministic keyword intent when it is specific.
    if heuristic_category != "general":
        return heuristic_category

    encoded = encode_text(cleaned, vocab)
    tensor = torch.tensor([encoded], dtype=torch.long)

    with torch.no_grad():
        output = model(tensor)
        predicted = torch.argmax(output, dim=1).item()

    return label_encoder.inverse_transform([predicted])[0]



def summarize_ticket(text: str) -> str:
    text = str(text).strip()

    if len(text.split()) < 8:
        return text

    return generate_ticket_summary(text)



def generate_response(category: str) -> str:
    return responses.get(category, responses["general"])



def find_similar_tickets(query: str, category: str, top_k: int = 3):
    query_vec = sentence_embedding(query)

    candidate_df = df[df["label"] == category]
    if candidate_df.empty:
        candidate_df = df

    candidate_embeddings = np.vstack(candidate_df["embedding"].values)
    similarities = cosine_similarity([query_vec], candidate_embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]

    return candidate_df.iloc[top_indices]["text"].tolist()



def analyze_ticket(text: str) -> dict:
    category = predict_category(text)
    summary = summarize_ticket(text)
    suggested_reply = generate_response(category)
    similar_tickets = find_similar_tickets(text, category, top_k=3)

    return {
        "category": category,
        "summary": summary,
        "suggested_reply": suggested_reply,
        "similar_tickets": similar_tickets
    }


if __name__ == "__main__":
    example = "My payment failed and money was deducted from my bank account. I need help urgently."

    result = analyze_ticket(example)

    print("\nCustomer message:")
    print(example)

    print("\nCategory:")
    print(result["category"])

    print("\nSummary:")
    print(result["summary"])

    print("\nSuggested reply:")
    print(result["suggested_reply"])

    print("\nSimilar tickets:")
    for ticket in result["similar_tickets"]:
        print("-", ticket)
