import os, json, time
from textwrap import dedent
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL")
if not (GROQ_API_KEY and GROQ_MODEL):
    raise RuntimeError("Missing GROQ_API_KEY or GROQ_MODEL in .env")
groq_client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = dedent("""\
You are an expert maintenance advisor for farm equipment.
Speak clearly, avoid jargon, and give specific, safe steps a grower can follow.
Always base your answer on the provided CONTEXT (retrieved anomaly notes).
Structure:
- What likely happened (plain English)
- Key signals from sensors (cite them)
- Immediate checks and safe actions (bullet points)
- Preventive recommendations (short list)
- Confidence and caveats
""")

USER_PROMPT_TEMPLATE = dedent("""\
QUESTION:
{question}

CONTEXT (retrieved notes):
{context}

Please answer for a non-technical grower. Keep to ~200-300 words.
""")

def format_context(hits_df, max_chars=3000):
    bullets = []
    for _, r in hits_df.iterrows():
        text_first_lines = " ".join(r["text"].splitlines()[:2])
        bullets.append(
            f"- Event {int(r['doc_id'])} (conf={r['confidence']:.2f}, pred={int(r['pred'])}, true={int(r['true'])}): {text_first_lines}"
        )
    ctx = "\n".join(bullets)
    return (ctx[:max_chars] + "…") if len(ctx) > max_chars else ctx

def rag_answer(question: str, kb_store, top_k: int = 5, temperature: float = 0.2, logs_path=None):
    hits = kb_store.retrieve(question, top_k=top_k)
    context = format_context(hits)
    user_prompt = USER_PROMPT_TEMPLATE.format(question=question, context=context)

    resp = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = resp.choices[0].message.content
    sources = hits[["doc_id", "score", "confidence"]].to_dict(orient="records")

    if logs_path:
        with open(logs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "question": question,
                "answer": answer,
                "retrieved_doc_ids": [int(x["doc_id"]) for x in sources],
                "sources": sources,
                "model": GROQ_MODEL,
                "temperature": temperature
            }) + "\n")

    return answer, hits
