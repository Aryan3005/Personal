from rag import DocumentIngestionPipeline

if __name__ == "__main__":
    pipeline = DocumentIngestionPipeline()
    docs = pipeline.load_documents("test_docs")
    print(f"\nLoaded {len(docs)} docs")
    if docs:
        print("First doc:", docs[0].page_content[:100])
        print("Source:", docs[0].metadata["source"])
