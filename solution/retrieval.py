
import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_index(
    tickets_path="data/tickets/past_tickets.json",
    modules_dir="data/modules",
    index_path="data/ticket_index.pkl"
):
    documents = []

    # 1. Load historical tickets
    with open(tickets_path, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    for ticket in tickets:
        text = " ".join([
            ticket.get("subject", ""),
            ticket.get("description", ""),
            ticket.get("root_cause", ""),
            ticket.get("solution", ""),
            " ".join(ticket.get("error_codes", [])),
            " ".join(ticket.get("resolution_steps", []))
        ])

        documents.append({
            "id": ticket["ticket_id"],
            "source_type": "ticket",
            "module": ticket.get("module", "other"),
            "text": text,
            "content": ticket
        })

    # 2. Load ERP module notes
    modules_path = Path(modules_dir)

    for file_path in sorted(modules_path.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        module_name = file_path.stem

        documents.append({
            "id": f"MOD-{module_name.upper()}",
            "source_type": "module_note",
            "module": module_name,
            "text": text,
            "content": text
        })

    # 3. Convert documents into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        [doc["text"] for doc in documents]
    )

    # 4. Save the index
    index = {
        "documents": documents,
        "vectorizer": vectorizer,
        "matrix": matrix
    }

    Path(index_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(index_path, "wb") as file:
        pickle.dump(index, file)

    print(f"Indexed {len(documents)} knowledge sources.")
    print(f"Saved index to {index_path}")


def search_knowledge(
    query,
    index_path="data/ticket_index.pkl",
    top_k=3,
    module=None
):
    # Load existing index
    with open(index_path, "rb") as file:
        index = pickle.load(file)

    vectorizer = index["vectorizer"]
    documents = index["documents"]
    matrix = index["matrix"]

    # Convert incoming ticket into a vector
    query_vector = vectorizer.transform([query])

    # Calculate similarity
    similarities = cosine_similarity(
        query_vector, matrix
    ).flatten()

    # Rank results
    ranked_indices = similarities.argsort()[::-1]

    results = []

    for idx in ranked_indices:
        score = float(similarities[idx])

        # Ignore irrelevant results
        if score <= 0:
            continue

        document = documents[idx]

        # Prefer the selected module when available.
        # Do not discard other modules entirely.
        if module and document["module"] == module:
            score = min(1.0, score * 1.15)

        results.append({
            "id": document["id"],
            "source_type": document["source_type"],
            "module": document["module"],
            "score": round(score, 4),
            "content": document["content"]
        })

        if len(results) >= top_k:
            break

    return results
