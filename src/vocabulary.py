from collections import Counter

def build_vocab(texts, max_size=10000):

    counter = Counter()

    for text in texts:
        counter.update(text.split())

    most_common = counter.most_common(max_size)

    vocab = {word: idx+1 for idx, (word, _) in enumerate(most_common)}

    vocab["<PAD>"] = 0

    return vocab

def encode_text(text, vocab, max_length=20):

    tokens = text.split()

    ids = [vocab.get(token, 0) for token in tokens]

    ids = ids[:max_length]

    ids += [0] * (max_length - len(ids))

    return ids