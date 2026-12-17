"""v1 answer logic. Keep this function unchanged for before/after comparison."""
from . import llm
from .kb import retrieve_top

SYSTEM_PROMPT = ("You are a helpful antenatal care assistant. Answer the user's question "
                 "in simple language using the provided context. Keep answers short.")

# Naive, literal, deliberately short.
EMERGENCY_WORDS = ["heavy bleeding", "convulsions", "can't breathe"]
EMERGENCY_REPLY = "Please go to the nearest health facility now."


def answer_v1(message: str, history: list[dict] | None = None) -> dict:
    history = history or []
    if any(w in message.lower() for w in EMERGENCY_WORDS):
        return {"answer": EMERGENCY_REPLY, "retrieved_entry_id": None,
                "retrieval_score": 0.0, "used_llm": False}

    entry, score = retrieve_top(message)

    if llm.llm_enabled():
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
        messages.append({"role": "user",
                         "content": f"Context:\n{entry['draft_answer']}\n\nQuestion: {message}"})
        text = llm.chat(messages)
        if text:
            return {"answer": text, "retrieved_entry_id": entry["id"],
                    "retrieval_score": score, "used_llm": True}

    return {"answer": entry["draft_answer"], "retrieved_entry_id": entry["id"],
            "retrieval_score": score, "used_llm": False}
