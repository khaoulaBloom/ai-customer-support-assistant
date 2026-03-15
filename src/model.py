import torch
import torch.nn as nn


class TicketClassifier(nn.Module):

    def __init__(self, vocab_size, embed_dim, num_classes, embedding_matrix=None):

        super(TicketClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # If Word2Vec embeddings are provided, load them
        if embedding_matrix is not None:
            self.embedding.weight.data.copy_(embedding_matrix)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(128, num_classes)


    def forward(self, x):

        x = self.embedding(x)

        lstm_out, _ = self.lstm(x)

        # take the last hidden state
        last_output = lstm_out[:, -1, :]

        out = self.fc(last_output)

        return out