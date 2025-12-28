from pathlib import Path
from typing import List, Dict
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np
from collections import defaultdict
from functools import lru_cache
from docx import Document
import PyPDF2

# ✅ FIXED: Proper Document class
class SimpleDocument:
    def __init__(self, page_content: str, metadata: Dict):
        self.page_content = page_content
        self.metadata = metadata

class DocumentIngestionPipeline:
    def load_documents(self, docs_dir="test_docs") -> List[SimpleDocument]:
        documents = []
        docs_path = Path(docs_dir)
        
        # TXT files
        for txt_file in docs_path.glob("*.txt"):
            with open(txt_file, 'r', encoding='utf-8') as f:
                content = f.read()
            documents.append(SimpleDocument(content, {"source": txt_file.name}))
        
        # DOCX files ✅ FIXED
        for docx_file in docs_path.glob("*.docx"):
            doc = Document(docx_file)
            content = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            documents.append(SimpleDocument(content, {"source": docx_file.name}))
        
        # PDF files ✅ FIXED
        for pdf_file in docs_path.glob("*.pdf"):
            with open(pdf_file, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                content = ""
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        content += page_text + "\n"
            documents.append(SimpleDocument(content.strip(), {"source": pdf_file.name}))
        
        print(f"📚 Total: {len(documents)} docs loaded")
        return documents

# BM25Engine, VectorEngine, HybridRetriever stay SAME (your code perfect!)
class BM25Engine:
    def __init__(self, documents):
        self.documents = documents
        tokenized = [self._tokenize(d.page_content) for d in documents]
        self.bm25 = BM25Okapi(tokenized)
    
    def _tokenize(self, text: str) -> List[str]:
        return [w for w in re.sub(r'[^ \w]', ' ', text.lower()).split() if len(w) > 2]
    
    def search(self, query: str, k: int = 5) -> List[SimpleDocument]:
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.documents[i] for i in top_indices if scores[i] > 0]

class VectorEngine:
    def __init__(self, documents):
        self.documents = documents
        print("Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = self.model.encode([d.page_content for d in documents])
        self.embeddings = np.array(embeddings)
        print(f"✓ Vectorized {len(documents)} docs")
    
    def search(self, query: str, k: int = 2) -> List[SimpleDocument]:
        query_emb = self.model.encode([query])
        scores = np.dot(self.embeddings, query_emb.T).flatten()
        top_indices = np.argsort(scores)[-k:][::-1]
        return [self.documents[i] for i in top_indices if scores[i] > 0.1]

class HybridRetriever:
    def __init__(self, bm25_engine, vector_engine):
        self.bm25 = bm25_engine
        self.vector = vector_engine
    
    def detect_query_type(self, query: str) -> Dict[str, float]:
        keywords = {'gcp', 'flask', 'nginx', 'deploy', 'systemd', 'python', 'docker'}
        keyword_ratio = len(set(query.lower().split()) & keywords) / max(len(query.split()), 1)
        if keyword_ratio > 0.4:
            return {'bm25_weight': 0.7, 'vector_weight': 0.3}
        elif keyword_ratio < 0.2:
            return {'bm25_weight': 0.2, 'vector_weight': 0.8}
        return {'bm25_weight': 0.4, 'vector_weight': 0.6}
    
    @lru_cache(maxsize=128)
    def retrieve(self, query: str, top_k: int = 3) -> List[SimpleDocument]:
        print(f"🔍 Query: '{query}'")
        weights = self.detect_query_type(query)
        bm25_w, vector_w = weights['bm25_weight'], weights['vector_weight']
        print(f"   Weights: BM25={bm25_w:.1f} Vector={vector_w:.1f}")
        
        bm25_results = self.bm25.search(query, k=8)
        vector_results = self.vector.search(query, k=8)
        
        scores = defaultdict(float)
        doc_id = lambda doc: doc.metadata['source']
        
        for rank, doc in enumerate(bm25_results):
            scores[doc_id(doc)] += bm25_w / (60 + rank + 1)
        for rank, doc in enumerate(vector_results):
            scores[doc_id(doc)] += vector_w / (60 + rank + 1)
        
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        unique_results = []
        seen = set()
        for doc_id_, _ in sorted_docs[:top_k]:
            doc = next(d for d in self.bm25.documents if doc_id(d) == doc_id_)
            if doc_id_ not in seen:
                unique_results.append(doc)
                seen.add(doc_id_)
        
        print(f"   Found {len(unique_results)} unique docs")
        return unique_results
