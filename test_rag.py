from retrieval.dense_retriever import DenseRetriever
from generation.generator import ClinicalGenerator


def test_query(query):
    print("\n=====================")
    print("QUERY:", query)
    print("=====================\n")

    ret = DenseRetriever()
    gen = ClinicalGenerator(model_name="google/flan-t5-large")

    docs = ret.retrieve(query, top_k=1)

    print("\nRETRIEVED TEXT:\n", docs[0]["text"][:500])

    answer = gen.generate(query, docs)

    print("\nMODEL ANSWER:\n")
    print(answer)
    print("\n-----------------------------------\n")


if __name__ == "__main__":
    test_query("What does high troponin with chest pain indicate?")
