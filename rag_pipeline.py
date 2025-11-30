from retrieval.dense_retriever import DenseRetriever
from generation.generator import ClinicalGenerator


class RAGPipeline:
    def __init__(self, model_name="google/flan-t5-large"):
        print("🚀 Initializing RAG Pipeline...")
        self.retriever = DenseRetriever()
        self.generator = ClinicalGenerator(model_name=model_name)

    def answer(self, query, top_k=1):
        print("\n🔎 Retrieving relevant documents...")
        docs = self.retriever.retrieve(query, top_k=top_k)

        print("\n🧠 Generating answer...")
        final_answer = self.generator.generate(query, docs)

        return final_answer, docs
