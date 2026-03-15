def assign_label(text):

    text = text.lower()

    if "payment" in text or "charged" in text or "billing" in text:
        return "billing"

    if "login" in text or "account" in text or "password" in text:
        return "account"

    if "error" in text or "bug" in text or "app" in text:
        return "technical"

    if "refund" in text or "return" in text:
        return "refund"

    if "subscription" in text or "renew" in text:
        return "subscription"

    return "general"