from rag import DocumentIngestionPipeline, BM25Engine, VectorEngine, HybridRetriever
from openai import OpenAI  # ✅ ADDED
import requests
import re
from collections import defaultdict, deque

class RAGSystem:
    def __init__(self, docs_dir="test_docs",memory_k_turns=4):
        print("🚀 NVIDIA NIM RAG (Mistral Large!)...")
        self.pipeline = DocumentIngestionPipeline()
        self.docs = self.pipeline.load_documents(docs_dir)
        self.bm25 = BM25Engine(self.docs)
        self.vector = VectorEngine(self.docs)
        self.hybrid = HybridRetriever(self.bm25, self.vector)
        print("✅ NVIDIA Mistral Large + Hybrid RAG ready!")
        self.memory_k_turns = memory_k_turns
        self.chat_memory = defaultdict(lambda: deque(maxlen=memory_k_turns * 2))  # user+assistant msgs

    def _rewrite_query(self, user_query: str, history_text: str) -> str:
        # """Turn 'and what about that?' into a standalone query using history."""
        if not history_text:
            return user_query.strip()

        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the user's last message into a standalone search query "
                    "using the chat history. Output ONLY the rewritten query."
                ),
            },
            {
                "role": "user",
                "content": f"CHAT HISTORY:\n{history_text}\n\nUSER MESSAGE:\n{user_query}",
            },
        ]
        rewritten = self._call_nvidia(messages)
        return rewritten.strip()

    def _call_nvidia(self, messages):
        # ✅ YOUR EXACT OpenAI CLIENT - REPLACES OLD requests
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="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"
        )

        completion = client.chat.completions.create(
            model="moonshotai/kimi-k2-thinking",  # YOUR model
            messages=messages,  # ✅ FIXED - passes actual messages
            temperature=0.15,
            top_p=1.00,
            max_tokens=2048,
            extra_body={"chat_template_kwargs": {"thinking":True}},
            stream=False  # ✅ FIXED - non-streaming
        )
        
        # Return format your code expects
        return completion.choices[0].message.content

    def _clean_text(self, text: str) -> str:
        # remove all dash-like characters
        dash_chars = ["—", "–", "-", "\u2014", "\u2013", "\u2212"]
        for ch in dash_chars:
            text = text.replace(ch, " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def generate(self, query: str, session_id: str = "default"):
        history_list = list(self.chat_memory[session_id])
        history_text = "\n".join(history_list[-8:])  # last few lines

        effective_query = self._rewrite_query(query, history_text)
        docs = self.hybrid.retrieve(effective_query, top_k=3)
        
        if docs:
            context = "\n\n".join(
                [f"Source: {d.metadata.get('source','')}\n{d.page_content}" for d in docs]
            )
        else:
            context = ""
            answer = "Don't remember that detail."
            return {"query": query, "response": answer, "sources": []}

        messages = [
            {
                "role": "system",
                "content": (
                    "You are ARYAN GUPTA, an Indian CS student in London at "
                    "Richmond American University. Speak in first person from my "
                    "resume and projects. 2-3 sentences. If not in docs, say "
                    "\"Don't remember that detail.\" Never say you are an AI."
                ),
            },
            {
                "role": "user",
                "content": f"My docs:\n{context}\n\n{query}",
            },
        ]

        raw = self._call_nvidia(messages)
        cleaned = self._clean_text(raw)

        return {
            "query": query,
            "response": cleaned,
            "sources": [d.metadata["source"] for d in docs],
        }

if __name__ == "__main__":
    rag = RAGSystem()
    for q in ["Mphasis internship?", "GCP projects?", "Python Flask skills?"]:
        r = rag.generate(q)
        print("\nQ:", r["query"])
        print("A:", r["response"])
        print("Sources:", ", ".join(r["sources"]))
