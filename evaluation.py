from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

queries = [
    "What does high troponin with chest pain indicate?",
    "What does ST elevation usually mean?",
    "What condition can cause acute chest pain with diaphoresis?",
    "Does hyperlipidemia increase the risk of ACS?",
    "What does tachycardia suggest in cardiac events?",
]

for q in queries:
    print("\n==============================")
    print("QUERY:", q)
    print("==============================")

    answer, docs = pipeline.answer(q, top_k=1)

    print("\nANSWER:", answer)
    print("\nRETRIEVED (first 250 chars):\n", docs[0]["text"][:250])
    print("\n")
