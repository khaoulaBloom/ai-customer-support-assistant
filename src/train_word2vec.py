import pandas as pd
from gensim.models import Word2Vec


print("Loading dataset...")

df = pd.read_csv("data/processed/clean_customer_messages.csv")

df = df.sample(20000)


print("Preparing sentences...")

sentences = df["text"].apply(lambda x: x.lower().split()).tolist()


print("Training Word2Vec model...")

model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4
)


print("Saving model...")

model.save("models/word2vec.model")

print("Training complete.")