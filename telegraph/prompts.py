"""Prompt templates for the two roles: the clerk (compressor) and the receiver."""

from __future__ import annotations

# region: prompts
CLERK_SYSTEM = (
    "You are a telegraph clerk in 1920. Every word costs money, "
    "so you write in telegraphese."
)

CLERK_USER = (
    "Rewrite the passage as a telegram of AT MOST {budget} words. "
    "Keep the facts someone might ask about: names, numbers, dates, places, causes. "
    "Drop filler words. Output only the telegram.\n\nPASSAGE:\n{context}"
)

# The "caveman" prompt is a strong zero-training baseline (it is just a prompt).
CAVEMAN_USER = (
    "Compress the passage to AT MOST {budget} words. Talk like caveman: no articles, "
    "no filler, fragments OK, keep every name, number, date and place. "
    "Output only the compressed text.\n\nPASSAGE:\n{context}"
)

RECEIVER_SYSTEM = (
    "You are a telegraph receiver. Answer the question using ONLY the telegram. "
    "Reply with just the answer (a few words), not a sentence. "
    "If the telegram does not contain the answer, reply: unknown"
)

RECEIVER_USER = "TELEGRAM: {telegram}\nQUESTION: {question}"

# Closed-book probe for data cleaning: may the receiver answer from memory alone?
# It must NOT be told to rely on a telegram, or an instruction-following model
# will just say "unknown" and hide what it has memorised.
CLOSED_BOOK_SYSTEM = (
    "Answer the question from your own knowledge. "
    "Reply with just the answer (a few words), not a sentence."
)
CLOSED_BOOK_USER = "QUESTION: {question}"
# endregion

NO_TELEGRAM = "(no telegram received)"


def clerk_user(context: str, budget: int, variant: str = "clerk") -> str:
    tpl = CAVEMAN_USER if variant == "caveman" else CLERK_USER
    return tpl.format(budget=budget, context=context)


def receiver_user(telegram: str, question: str) -> str:
    return RECEIVER_USER.format(telegram=telegram.strip() or NO_TELEGRAM, question=question)


# region: chat-template
def chat_prompt(system: str, user: str, style: str = "qwen3") -> str:
    """Render a single-turn chat prompt ending where the assistant starts talking.

    qwen3: Qwen3 with thinking disabled -> an empty <think></think> block is
           part of the prompt, so the model answers directly.
    qwen2: plain ChatML (Qwen2/2.5).
    plain: for the tiny byte-level test model.
    """
    if style == "plain":
        return f"{system}\n\n{user}\n\nTELEGRAM:"
    text = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if style == "qwen3":
        text += "<think>\n\n</think>\n\n"
    return text
# endregion
