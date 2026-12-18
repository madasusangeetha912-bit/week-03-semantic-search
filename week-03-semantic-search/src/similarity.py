import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def calculate_cosine_similarity(vector_a, vector_b):
    return float(
        cosine_similarity([vector_a], [vector_b])[0][0]
    )


def calculate_euclidean_distance(vector_a, vector_b):
    return float(np.linalg.norm(
        np.array(vector_a) - np.array(vector_b)
    ))


if __name__ == "__main__":

    # Assignment Question 6
    query = [1, 0]
    vector_a = [1, 1]
    vector_b = [0, 1]

    print("QUESTION 6: COSINE SIMILARITY")

    score_a = calculate_cosine_similarity(query, vector_a)
    score_b = calculate_cosine_similarity(query, vector_b)

    print("Similarity between (1,0) and (1,1):", round(score_a, 4))
    print("Similarity between (1,0) and (0,1):", round(score_b, 4))

    # Assignment Question 4
    print("\nQUESTION 4: COSINE VS EUCLIDEAN")

    query_vector = [1, 0]

    points = {
        "A": [10, 1],
        "B": [1, 2],
        "C": [0, 1]
    }

    for name, point in points.items():
        cosine = calculate_cosine_similarity(query_vector, point)
        distance = calculate_euclidean_distance(query_vector, point)

        print(
            f"Point {name}: {point}, "
            f"Cosine Similarity: {cosine:.4f}, "
            f"Euclidean Distance: {distance:.4f}"
        )
