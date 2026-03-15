from model import TicketClassifier
from vocabulary import encode_text
from data_preprocessing import clean_text
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "ticket_classifier.pt"

responses = {
    "billing": "We’re sorry about the payment issue. Please verify your billing information or contact support for assistance.",

    "account": "Please try resetting your password using the 'Forgot Password' option. If the issue continues, contact our support team.",

    "technical": "We’re sorry for the inconvenience. Please try restarting the app or reinstalling it. If the problem continues, contact support.",

    "refund": "We understand your concern. Our support team will review your refund request and get back to you shortly.",

    "subscription": "You can manage or update your subscription from your account settings. If you experience issues, our support team can help.",

    "general": "Thank you for reaching out. Our support team will review your request and assist you shortly."
}



def load_model_and_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python3 src/train_classifier.py"
        )

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    vocab = checkpoint["vocab"]
    class_names = checkpoint["classes"]
    embedding_dim = checkpoint.get("embedding_dim", 100)

    model = TicketClassifier(
        vocab_size=len(vocab) + 1,
        embed_dim=embedding_dim,
        num_classes=len(class_names),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab, class_names


def generate_response(text, model, vocab, class_names):

    cleaned = clean_text(text)

    encoded = encode_text(cleaned, vocab)

    tensor = torch.tensor([encoded])

    with torch.no_grad():

        output = model(tensor)

        predicted = torch.argmax(output, dim=1).item()

    category = class_names[predicted] if predicted < len(class_names) else "general"

    reply = responses.get(category, responses["general"])

    return category, reply


if __name__ == "__main__":

    example = "I cannot log into my account"

    print("Customer message:", example)

    model, vocab, class_names = load_model_and_artifacts()
    category, reply = generate_response(example, model, vocab, class_names)


    print("\nPredicted category:", category)
    print("\nSuggested reply:", reply)
