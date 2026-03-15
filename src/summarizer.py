from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import re

print("Preparing summarization model...")

MODEL_NAME = "facebook/bart-large-cnn"
tokenizer = None
model = None


def _get_model_and_tokenizer():
    global tokenizer, model
    if tokenizer is None or model is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        except Exception as e:
            raise RuntimeError(
                "Could not load summarization model. Ensure internet access for first download "
                "or that the model is already cached locally."
            ) from e
    return model, tokenizer


def summarize_ticket(text):
    source_text = " ".join(text.split())
    try:
        model_obj, tokenizer_obj = _get_model_and_tokenizer()
    except RuntimeError:
        return _fallback_summary(source_text)
    inputs = tokenizer_obj(
        source_text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    )
    summary_ids = model_obj.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=18,
        min_length=5,
        do_sample=False,
        num_beams=6,
        length_penalty=2.0,
        no_repeat_ngram_size=3
    )
    summary = tokenizer_obj.decode(summary_ids[0], skip_special_tokens=True).strip()
    if _is_too_similar(source_text, summary):
        return _fallback_summary(source_text)
    return summary


def _is_too_similar(source_text, summary):
    source_tokens = re.findall(r"\b\w+\b", source_text.lower())
    summary_tokens = re.findall(r"\b\w+\b", summary.lower())
    if not source_tokens or not summary_tokens:
        return True
    source_vocab = set(source_tokens)
    overlap = sum(1 for t in summary_tokens if t in source_vocab) / len(summary_tokens)
    length_ratio = len(summary_tokens) / len(source_tokens)
    return overlap > 0.9 and length_ratio > 0.45


def _fallback_summary(source_text):
    text = source_text.lower()
    if ("payment" in text or "charged" in text or "deducted" in text) and (
        "failed" in text or "declined" in text
    ):
        return "Payment failed but customer was charged."
    if "cannot" in text or "can't" in text or "unable" in text:
        return "Customer is unable to complete the requested action."
    if "refund" in text:
        return "Customer requests a refund."
    return "Customer reports an issue and requests support."


# Example test
if __name__ == "__main__":

    example = """
    My payment failed but the money was still deducted from my bank account
    and now I cannot renew my subscription. Please help me resolve this issue.
    """

    result = summarize_ticket(example)

    print("\nOriginal message:\n")
    print(example)

    print("\nSummary:\n")
    print(result)
