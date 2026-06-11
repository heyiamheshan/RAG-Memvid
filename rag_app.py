import os
from memvid_sdk import create, use
from transformers import pipeline

# ── 1. Load docs ────────────────────────────────────────────────
chunks = []
for filename in os.listdir("docs"):
    if filename.endswith(".txt"):
        with open(f"docs/{filename}", "r") as f:
            text = f.read().strip()
        text = text.split("title:")[0].strip()
        chunks.append({"title": filename, "text": text})

print(f"Loaded {len(chunks)} chunks")

# ── 2. Build knowledge.mv2 ──────────────────────────────────────
mv = create("knowledge.mv2")
for i, chunk in enumerate(chunks):
    mv.put(
        title=chunk["title"],
        text=chunk["text"],
        label="local-doc"
    )
mv.commit()
print("knowledge.mv2 ready")

# ── 3. Open memory file ─────────────────────────────────────────
mv = use("basic", "knowledge.mv2", mode="open")

# ── 4. Load LLM ─────────────────────────────────────────────────
print("Loading LLM...")
llm = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
print("LLM ready!")

# ── 5. Retrieval function ───────────────────────────────────────
def retrieve_context(query: str, top_k: int = 3) -> str:
    results = mv.find(query, k=top_k)
    hits = results.get("hits", [])
    if not hits:
        return ""
    chunks = []
    for r in hits:
        title = r.get("title", "untitled")
        text = r.get("text", "").split("title:")[0].strip()
        chunks.append(f"[{title}]\n{text}")
    return "\n\n".join(chunks)

# ── 6. RAG query function ───────────────────────────────────────
def rag_query(question: str, keywords: str = None) -> str:
    search_term = keywords if keywords else question
    context = retrieve_context(search_term)

    print(f"  [context]: {context[:80] if context else 'NONE'}")

    if not context:
        return "Sorry, no relevant information found."

    prompt = f"""Answer the question using only the context below.

Context:
{context}

Question: {question}
Answer:"""

    response = llm(
        prompt,
        max_new_tokens=150,
        do_sample=False,
        return_full_text=False
    )
    return response[0]["generated_text"].strip()

# ── 7. Run test questions ───────────────────────────────────────
print("\n" + "="*50)
print("RAG APPLICATION READY")
print("="*50)

questions = [
    ("What happens when authentication fails?",  "authentication Bearer token"),
    ("What is Retrieval Augmented Generation?",  "Retrieval Augmented Generation"),
    ("How does Memvid store data?",              "memvid portable file"),
    ("What is a Collection?",                    "Collection searchable knowledge base"),
]

for question, keywords in questions:
    print(f"\nQ: {question}")
    answer = rag_query(question, keywords=keywords)
    print(f"A: {answer}")
    print("-" * 40)

print("\nAll done! RAG pipeline complete.")