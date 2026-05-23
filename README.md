# Ask-My-Docs: RAG-based Document Intelligence

A production-grade Retrieval-Augmented Generation (RAG) system designed for high-accuracy document querying and citation verification.

## 🚀 Technical Architecture
* **Hybrid Retrieval:** Combines BM25 (keyword-based) and FAISS (vector-based) search for optimal document matching.
* **Intelligent Ranking:** Implements **Reciprocal Rank Fusion (RRF)** combined with **Cross-Encoder Reranking** to ensure only the most relevant context is passed to the LLM.
* **Precision:** Enforcement of strict citation handling to ensure the AI's responses are verifiable against source documents.
* **Cyberpunk UI:** Custom, modern frontend interface for a sleek and responsive user experience.

## 🧪 Evaluation & Quality Assurance
* **Automated Pipeline:** Integrated **RAGAS evaluation pipeline** to monitor faithfulness, answer relevance, and context precision.
* **CI/CD Integration:** Evaluation pipeline is gated via **GitHub Actions**, ensuring performance regression testing with every commit.

## 🛠 Tech Stack
* **Backend:** FastAPI / Uvicorn
* **Retrieval:** FAISS / BM25
* **Frontend:** Custom HTML/JS with responsive CSS
* **Automation:** GitHub Actions, RAGAS

---
## 💡 Features
- **Accurate Context:** Minimizes hallucinations through cross-encoder reranking.
- **Traceable:** Source citations are mapped directly to user answers.
- **Scalable:** Evaluation-gated workflow allows for safe, iterative development.
