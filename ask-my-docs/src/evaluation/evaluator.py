"""
evaluator.py
------------
Evaluates the RAG pipeline using RAGAS metrics.

METRICS EXPLAINED (for your resume):
─────────────────────────────────────
  Faithfulness:        Are the claims in the answer supported by the
                       retrieved context? Detects hallucination.
                       Score: 0–1 (1 = fully grounded)

  Answer Relevancy:    Does the answer actually address the question?
                       Score: 0–1 (1 = perfectly relevant)

  Context Precision:   Of the chunks retrieved, how many were actually
                       useful for answering the question?
                       Score: 0–1 (1 = every chunk was useful)

  Citation Rate:       Custom metric — % of answers that contain at
                       least one [Source: ...] citation.

These metrics together form a "quality gate" in CI: if scores drop
below thresholds, the PR fails and the team is alerted.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List

from loguru import logger


def run_evaluation(pipeline, test_file: str) -> Dict[str, Any]:
    """
    Run RAGAS evaluation on a set of golden Q&A pairs.

    Args:
        pipeline:  Loaded RAGPipeline instance
        test_file: Path to JSON file with test queries

    Returns:
        Dict with metric scores and pass/fail status
    """
    # Load test queries
    test_path = Path(test_file)
    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")

    with open(test_path) as f:
        test_data = json.load(f)

    logger.info(f"Running evaluation on {len(test_data['queries'])} queries...")

    questions = []
    ground_truths = []
    answers = []
    contexts = []

    # Run pipeline on each test query
    for item in test_data["queries"]:
        question = item["question"]
        ground_truth = item.get("ground_truth", "")

        try:
            result = pipeline.query(question)
            answer = result["answer"]
            context_texts = [c["text"] for c in result["retrieved_chunks"]]
        except Exception as e:
            logger.error(f"Failed on query '{question}': {e}")
            answer = ""
            context_texts = []

        questions.append(question)
        ground_truths.append(ground_truth)
        answers.append(answer)
        contexts.append(context_texts)

    # Compute citation rate (custom metric, no LLM needed)
    citation_pattern = r"\[Source:\s*.+?,\s*chunk\s*\d+\]"
    citation_rate = sum(
        1 for a in answers if re.search(citation_pattern, a, re.IGNORECASE)
    ) / max(len(answers), 1)

    # Run RAGAS metrics
    ragas_scores = _run_ragas(questions, answers, contexts, ground_truths)

    # Add citation rate
    ragas_scores["citation_rate"] = round(citation_rate, 4)

    # Check against thresholds
    thresholds = {
        "faithfulness": float(os.getenv("EVAL_FAITHFULNESS_THRESHOLD", 0.85)),
        "answer_relevancy": float(os.getenv("EVAL_RELEVANCY_THRESHOLD", 0.80)),
        "context_precision": float(os.getenv("EVAL_CONTEXT_PRECISION_THRESHOLD", 0.75)),
        "citation_rate": float(os.getenv("EVAL_CITATION_RATE_THRESHOLD", 0.95)),
    }

    passed = {}
    all_passed = True
    for metric, threshold in thresholds.items():
        score = ragas_scores.get(metric, 0)
        metric_passed = score >= threshold
        passed[metric] = {
            "score": score,
            "threshold": threshold,
            "passed": metric_passed,
        }
        if not metric_passed:
            all_passed = False
            logger.warning(f"FAILED: {metric} = {score:.3f} < {threshold}")
        else:
            logger.info(f"PASSED: {metric} = {score:.3f} >= {threshold}")

    return {
        "overall_passed": all_passed,
        "num_queries": len(questions),
        "metrics": passed,
        "raw_scores": ragas_scores,
    }


def _run_ragas(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> Dict[str, float]:
    """Run RAGAS evaluation metrics."""
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

        results = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )

        return {
            "faithfulness": round(float(results["faithfulness"]), 4),
            "answer_relevancy": round(float(results["answer_relevancy"]), 4),
            "context_precision": round(float(results["context_precision"]), 4),
        }

    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        # Return zeros so CI fails gracefully with explanation
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "error": str(e),
        }
