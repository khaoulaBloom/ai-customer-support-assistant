import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path


print("Loading dataset...")

project_root = Path.cwd()
if not (project_root / "data").exists() and (project_root.parent / "data").exists():
    project_root = project_root.parent

df = pd.read_csv(project_root / "data/processed/clean_customer_messages.csv")

df = df.sample(10000)


print("Loading Word2Vec model...")

w2v = Word2Vec.load(str(project_root / "models/word2vec.model"))


def sentence_embedding(sentence):

    words = sentence.lower().split()

    vectors = []

    for word in words:
        if word in w2v.wv:
            vectors.append(w2v.wv[word])

    if len(vectors) == 0:
        return np.zeros(w2v.vector_size)

    return np.mean(vectors, axis=0)


print("Building sentence embeddings...")

df["embedding"] = df["text"].apply(sentence_embedding)

embeddings_matrix = np.vstack(df["embedding"].values)


def find_similar_tickets(query, top_k=5):

    query_vec = sentence_embedding(query)

    similarities = cosine_similarity(
        [query_vec],
        embeddings_matrix
    )[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = df.iloc[top_indices]["text"]

    return results



query = "my payment failed and I was charged twice"

print("\nQuery:", query)

results = find_similar_tickets(query)

print("\nSimilar tickets:\n")

for r in results:
    print("-", r)
