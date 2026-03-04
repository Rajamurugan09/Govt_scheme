from langchain_ollama import ChatOllama

INTENT_CHOICES = {"education", "agriculture", "women_welfare"}


def _keyword_guess(query: str) -> str:
    """Lightweight keyword mapping to avoid LLM misses."""
    text = query.lower()
    keyword_map = {
        "education": ["education", "school", "college", "scholarship", "student"],
        "agriculture": ["agriculture", "farmer", "crop", "kisan", "fertilizer", "farming"],
        "women_welfare": ["women welfare", "women", "girl", "mahila", "female", "ladki", "ladies"],
    }

    for intent, keywords in keyword_map.items():
        if any(k in text for k in keywords):
            return intent

    return "unknown"


def classify_intent(query: str) -> str:
    # Quick heuristic first so we don't depend entirely on the LLM.

    llm = ChatOllama(
        model="llama3.2",
        temperature=0,
    )

    prompt = f"""
You are an intent classifier.

Classify the question into one of the following categories:
- education
- agriculture
- women_welfare

Return ONLY one of the above categories.

Question: {query}
Answer:
"""

    response = llm.invoke(prompt)
    intent = response.content.strip().lower().replace(" ", "_")

    if intent not in INTENT_CHOICES:
        return "unknown"

    return intent
