# Semantic Document Search Engine

## 1. Project Overview

The Semantic Document Search Engine is a Python-based project that searches workshop descriptions using text vectorization and cosine similarity.

It contains 8 fictional workshop records with titles, categories, dates, and descriptions.

The system converts text into numerical vectors using TF-IDF with simple synonym expansion. It compares a query vector with document vectors and ranks results based on cosine similarity.

## 2. Features

- Search across 8 workshop descriptions.
- Text vectorization using TF-IDF.
- Basic synonym expansion.
- Cosine similarity-based ranking.
- Similarity threshold of 0.20.
- Displays title, category, date, and similarity score.
- Suppresses results below the threshold.
- Evaluation using 4 test queries.
- Unit testing using pytest.

## 3. Project Structure

```text
week-03-semantic-search/
|
|-- data/
|   |-- workshops.json
|
|-- src/
|   |-- __init__.py
|   |-- embeddings.py
|   |-- search_engine.py
|   |-- similarity.py
|   |-- evaluate_search.py
|
|-- tests/
|   |-- test_search.py
|
|-- outputs/
|
|-- evaluation.csv
|-- README.md
|-- requirements.txt
```

## 4. Technologies Used

- Python 3.13
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- Pytest
- JSON and CSV

## 5. Installation

Install the required dependencies:

```bash
py -m pip install -r requirements.txt
```

## 6. Run the Search Engine

```bash
py -m src.search_engine
```

Example query:

"I want to learn how computers understand human language"

Top result:

- Title: Natural Language Processing Workshop
- Category: Artificial Intelligence
- Date: 2027-02-15
- Similarity Score: 0.6862
- Display Result: True

## 7. Run Evaluation

```bash
py -m src.evaluate_search
```

The evaluation results are saved in `evaluation.csv`.

### Evaluation Summary

| Test | Query | Outcome |
|---|---|---|
| 1 | I want to learn Python coding | Correct |
| 2 | How can machines learn from data and make predictions? | Ranking issue |
| 3 | How do computers understand human language? | Correct |
| 4 | How can I bake a chocolate cake? | Correctly suppressed |

Test 2 returned Data Science and Data Visualization as the top result instead of Machine Learning Hands-on Workshop. The Machine Learning workshop appeared in second position.

The unrelated query returned no displayed results.

## 8. Unit Testing

Run:

```bash
py -m pytest -v
```

Actual test result:

**6 passed, 1 warning**

All 6 project unit tests passed.

## 9. Cosine Similarity and Euclidean Distance

For query vector (1, 0):

- Vector A = (1, 1)
- Vector B = (0, 1)

Cosine similarity:

- Similarity between (1,0) and (1,1) = 0.7071
- Similarity between (1,0) and (0,1) = 0.0000

The additional distance experiment shows that cosine similarity and Euclidean distance can select different nearest points.

## 10. Lexical Search vs Semantic Search

Lexical search mainly depends on exact word overlap.

For example:
- Query: "How do computers understand human language?"
- Document: "Learn how computers process and understand human language."

A lexical method can work when words overlap. However, it may fail when a query uses different words with similar meanings.

Semantic search aims to identify meaning beyond exact keyword matching.

**Note:** This implementation is a TF-IDF baseline with manually defined synonym expansion. It is not a neural embedding model or a production-grade semantic search system.

## 11. Vector Database Record Design

A vector database record can contain:

- ID: Unique document identifier.
- Vector: Numerical representation of document text.
- Content: Searchable document text.
- Metadata: Title, category, date, and source.

The searchable text is converted into a vector. Metadata supports filtering, identification, and displaying document details.

## 12. OpenAI and Gemini Embedding Integration (Pseudocode)

### OpenAI

```python
# Pseudocode
model_name = "text-embedding-3-small"

document_vectors = openai_embed(
    model=model_name,
    input=document_texts
)

query_vector = openai_embed(
    model=model_name,
    input=[user_query]
)

index_metadata = {
    "provider": "OpenAI",
    "model": model_name
}
```

### Gemini

```python
# Pseudocode
model_name = "gemini-embedding-001"

document_vectors = gemini_embed(
    model=model_name,
    input=document_texts
)

query_vector = gemini_embed(
    model=model_name,
    input=[user_query]
)

index_metadata = {
    "provider": "Google Gemini",
    "model": model_name
}
```

These are illustrative pseudocode examples. They are not implemented API integrations in this project.

## 13. Limitations and Future Improvements

- Current implementation uses TF-IDF instead of neural embeddings.
- Synonym expansion is manually defined.
- One evaluation query has a ranking issue.
- OpenAI and Gemini integrations are shown as pseudocode only.
- Future work can include pretrained embedding models and a vector database such as FAISS or ChromaDB.

## 14. Conclusion

This project demonstrates document vectorization, similarity calculation, ranked retrieval, threshold-based result display, evaluation, and unit testing.

It provides a foundation for learning semantic search and future AI-powered retrieval systems.

## Index Metadata

The search engine automatically saves model configuration details
in `outputs/index_metadata.json`.

The metadata includes:
- Embedding provider
- Model name
- Vector dimensions
- Number of indexed documents
- Similarity metric

This helps identify which model configuration was used
to create the document index.

