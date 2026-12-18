from sklearn.feature_extraction.text import TfidfVectorizer

SYNONYMS = {
    "learn": ["study", "understand", "explore"],
    "study": ["learn", "understand"],
    "ai": ["artificial intelligence"],
    "computer": ["machine", "computers"],
    "security": ["cybersecurity", "protection", "safety"],
    "data": ["dataset", "information"],
    "programming": ["coding", "development"],
    "coding": ["programming", "development"],
    "language": ["text", "communication", "words"]
}

def expand_text(text):
    words = text.lower().split()
    expanded = list(words)
    for word in words:
        if word in SYNONYMS:
            expanded.extend(SYNONYMS[word])
    return " ".join(expanded)


class LocalEmbeddingModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
        self.is_fitted = False

    def fit(self, documents):
        documents = [expand_text(d) for d in documents]
        self.vectorizer.fit(documents)
        self.is_fitted = True
        return self

    def embed_documents(self, documents):
        if not self.is_fitted:
            raise ValueError("Fit the model first.")
        documents = [expand_text(d) for d in documents]
        return self.vectorizer.transform(documents).toarray()

    def embed_query(self, query):
        if not self.is_fitted:
            raise ValueError("Fit the model first.")
        return self.vectorizer.transform(
            [expand_text(query)]
        ).toarray()[0]


if __name__ == "__main__":
    docs = [
        "Learn Python programming and coding.",
        "Understand artificial intelligence and machines.",
        "Explore cybersecurity and online protection."
    ]

    model = LocalEmbeddingModel()
    model.fit(docs)
    vectors = model.embed_documents(docs)

    print("Embedding model initialized successfully!")
    print("Number of documents:", len(vectors))
    print("Vector dimensions:", vectors.shape[1])

    query_vector = model.embed_query(
        "Study how computers think intelligently"
    )
    print("Query vector dimensions:", len(query_vector))
