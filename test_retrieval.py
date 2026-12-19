from solution.retrieval import (
    build_index,
    search_knowledge
)

# Build the index
build_index()

# Search for a sample ticket
results = search_knowledge(
    query="Unable to generate invoice due to accounting period error",
    module="finance",
    top_k=3
)

print("\nRetrieved sources:\n")

for result in results:
    print("Source:", result["id"])
    print("Type:", result["source_type"])
    print("Similarity:", result["score"])
    print("-" * 40)