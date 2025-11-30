from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

query = "What does high troponin with chest pain indicate?"
answer, docs = pipeline.answer(query)

print("\n📌 FINAL ANSWER:\n", answer)
print("\n📄 USED DOCUMENT TEXT (first 400 chars):\n", docs[0]["text"][:400])
