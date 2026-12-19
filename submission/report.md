---
candidate_name: "Abhijeet Dewangan"
github_repo: "https://github.com/abxet/FIPL_assesment"
llm_models: ["Groq openai/gpt-oss-20b"]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "none"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "TF-IDF with cosine similarity, top 3, and 1.15 same-module boost"                 # one line, e.g. "BM25 + vector search, top 5"
storage: ["JSON files", "Pickle index"]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: []          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0  # must equal the value in metrics.json
p95_latency_seconds: 15.59397      # 95% of tickets complete within this many seconds
---

# Report

## 1. Summary

I built a system that take the ticket and searches weather it is a soluvable probllem or not. It compares the query with the prev data using a rag and if it does not find the solution it classify it as human effort needed. It is a AI powered support ticket assistant. The main aspect are retrival , ticket analysis and access control using rbac.

## 2. Architecture

```mermaid
flowchart LR
  A[New ticket] --> B[Validation] --> C[Ticket Analysis] --> D[IR] --> E[TF-IDF] --> F[Cosine simpliarity] --> G[Top 3 source] --> H[LLM] --> I[Classification] --> J[solution generation] --> K[RBAC] --> L[Prediction]
```

## 3. How it decides

       R1: yes ai can handle it by using comparing it with the preveously provided data that is preveous tickets. It compares them with the relevant source retrivals and decides whether it needs human escalation.
       R2: it checks weather the ticket is clear by checking whether the information is complete, ambiguous using LLM analysis.
       R4: if it does not find any thing relavant in the prev data it syas it needs developer. If it needs code level changes it requests human escalations.
       R5: the access is maintained using rbac code in python and user id verification. The pyhton code is responsible for autherisation.

## 4. Finding the right sources
     The right past ticket is find by using TfidVectorizer, Cosine similarity. 

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| TF-IDF retrieval| Bag of words | Because it gives importance of words that just count of the word |  |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.95|
| clarity_f1 | 0.3333|
| technical_routing_f1 | 1.0|
| citation_hit_rate | 0.8|
| avg_cost_usd_per_ticket | 0.0|


## 7. Limitations and next steps

     - Low clarity F1
     - Retrieval may return irrelevant sources
     - Limited historical dataset (60 tickets)

     Nxt Step:
     - Improve clarity detection
     - Improve retrieval relevance
     - Add more historical tickets
