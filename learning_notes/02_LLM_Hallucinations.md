# 02. LLM Hallucinations and Context-Grounded Generation

**Author:** Sai Siddharth N

## What is an LLM Hallucination?
An **LLM hallucination** occurs when a language model generates confident-sounding, fluent text that is factually incorrect, fabricated, or unsupported by any real source.

## Why Do LLMs Hallucinate?
- LLMs are trained to predict the next probable token, not to verify truth against a database.
- Their internal knowledge has a training cutoff date.
- Without external context, they may fill gaps with plausible-sounding guesses.

## How RAG Reduces Hallucinations
1. **External Evidence:** Relevant document excerpts are injected directly into the prompt.
2. **Low Temperature:** Using a low temperature (e.g., `0.2`) keeps generation focused and deterministic.
3. **Explicit Refusal Rules:** System instructions tell the model what to say when context is missing.

## Example System Instruction
```python
SYSTEM_INSTRUCTION = (
    "Answer ONLY using the provided retrieved document excerpts. "
    "If the answer is not in the excerpts, say: "
    "'I could not find the answer to that question in the uploaded documents.'"
)
```

## Key Takeaway
Never rely on an LLM's parametric memory for private, recent, or high-stakes facts—always ground the prompt in retrieved evidence and allow the model to say "I don't know."
