from rag import DocumentIngestionPipeline, BM25Engine, VectorEngine, HybridRetriever
import requests
import re
from collections import defaultdict, deque


class RAGSystem:
    def __init__(self, docs_dir="test_docs", memory_k_turns=4):
        print("🚀 NVIDIA NIM RAG (Mistral Large!)...")
        self.pipeline = DocumentIngestionPipeline()
        self.docs = self.pipeline.load_documents(docs_dir)
        self.bm25 = BM25Engine(self.docs)
        self.vector = VectorEngine(self.docs)
        self.hybrid = HybridRetriever(self.bm25, self.vector)
        print("✅ NVIDIA Mistral Large + Hybrid RAG ready!")

        self.memory_k_turns = memory_k_turns
        self.chat_memory = defaultdict(lambda: deque(maxlen=memory_k_turns * 2))

        self.invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "mistralai/ministral-14b-instruct-2512"
        self.api_key = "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"

    def _rewrite_query(self, user_query: str, history_text: str) -> str:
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
        rewritten = self._call_nvidia(messages, stream=False)
        return rewritten.strip()

    def _call_nvidia(self, messages, stream=False):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 2048,
            "temperature": 0.15,
            "top_p": 1.00,
            "frequency_penalty": 0.00,
            "presence_penalty": 0.00,
            "stream": stream,
        }

        resp = requests.post(self.invoke_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()

        if stream:
            full_text = ""
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = line.decode("utf-8")
                full_text += chunk
            return full_text
        else:
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def _clean_text(self, text: str) -> str:
        dash_chars = ["—", "–", "-", "\u2014", "\u2013", "\u2212"]
        for ch in dash_chars:
            text = text.replace(ch, " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def generate(self, query: str, session_id: str = "default"):
        history_list = list(self.chat_memory[session_id])
        history_text = "\n".join(history_list[-8:])

        effective_query = self._rewrite_query(query, history_text)
        docs = self.hybrid.retrieve(effective_query, top_k=3)

        if not docs:
            answer = "Don't remember that detail."
            return {"query": query, "response": answer, "sources": []}

        context = "\n\n".join(
            f"Source: {d.metadata.get('source','')}\n{d.page_content}"
            for d in docs
        )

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

        raw = self._call_nvidia(messages, stream=False)
        cleaned = self._clean_text(raw)

        self.chat_memory[session_id].append(f"USER: {query}")
        self.chat_memory[session_id].append(f"ARYAN: {cleaned}")

        return {
            "query": query,
            "response": cleaned,
            "sources": [d.metadata.get("source", "") for d in docs],
        }


if __name__ == "__main__":
    rag = RAGSystem()
    for q in ["Mphasis internship?", "GCP projects?", "Python Flask skills?"]:
        r = rag.generate(q)
        print("\nQ:", r["query"])
        print("A:", r["response"])
        print("Sources:", ", ".join(r["sources"]))
