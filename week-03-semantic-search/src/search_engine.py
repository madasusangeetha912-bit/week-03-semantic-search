import json
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import LocalEmbeddingModel


class SemanticSearchEngine:

    def __init__(self, data_path=None):
        project_root = Path(__file__).resolve().parent.parent

        if data_path is None:
            data_path = project_root / "data" / "workshops.json"

        with open(data_path, "r", encoding="utf-8") as file:
            self.workshops = json.load(file)

        self.documents = [
            workshop["title"] + " " +
            workshop["category"] + " " +
            workshop["description"]
            for workshop in self.workshops
        ]

        self.model = LocalEmbeddingModel()
        self.model.fit(self.documents)
        self.document_vectors = self.model.embed_documents(self.documents)

        self.model_metadata = {
            "provider": "local",
            "model": "TF-IDF with synonym expansion",
            "vector_dimensions": int(self.document_vectors.shape[1]),
            "document_count": len(self.documents),
            "distance_metric": "cosine_similarity"
        }

        self.save_index_metadata(project_root)

    def save_index_metadata(self, project_root):
        output_dir = project_root / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)

        metadata_path = output_dir / "index_metadata.json"

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(self.model_metadata, file, indent=4)

        print("Index metadata saved:", metadata_path)

    def search(self, query, top_k=3, threshold=0.20):
        query_vector = self.model.embed_query(query)

        scores = cosine_similarity(
            [query_vector], self.document_vectors
        )[0]

        ranked_indices = scores.argsort()[::-1][:top_k]
        results = []

        for index in ranked_indices:
            workshop = self.workshops[index]
            score = float(scores[index])

            results.append({
                "id": workshop["id"],
                "title": workshop["title"],
                "category": workshop["category"],
                "date": workshop["date"],
                "score": round(score, 4),
                "should_display": score >= threshold
            })

        return results


if __name__ == "__main__":
    engine = SemanticSearchEngine()

    print("Semantic Document Search Engine")
    print("Model metadata:", engine.model_metadata)

    query = "I want to learn how computers understand human language"
    print("\nSearch query:", query)

    for result in engine.search(query):
        print("\nTitle:", result["title"])
        print("Category:", result["category"])
        print("Date:", result["date"])
        print("Similarity score:", result["score"])
        print("Display result:", result["should_display"])
