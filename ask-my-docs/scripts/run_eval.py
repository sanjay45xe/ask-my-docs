"""
run_eval.py
-----------
CLI script to run the evaluation pipeline.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --test_file src/evaluation/test_queries.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from src.api.rag_pipeline import RAGPipeline
from src.evaluation.evaluator import run_evaluation


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation pipeline.")
    parser.add_argument(
        "--test_file",
        default="src/evaluation/test_queries.json",
        help="Path to test queries JSON file",
    )
    parser.add_argument(
        "--vector_dir",
        default=os.getenv("FAISS_INDEX_PATH", "data/faiss_index"),
    )
    parser.add_argument(
        "--bm25_path",
        default=os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Save results to JSON file (optional)",
    )
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("ASK MY DOCS — EVALUATION PIPELINE")
    logger.info("=" * 50)

    # Load pipeline
    logger.info("Loading RAG pipeline...")
    pipeline = RAGPipeline()
    pipeline.load(args.vector_dir, args.bm25_path)

    # Run evaluation
    results = run_evaluation(pipeline, args.test_file)

    # Print results
    logger.info("\n" + "=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    for metric, data in results["metrics"].items():
        status = "✅ PASS" if data["passed"] else "❌ FAIL"
        logger.info(
            f"{status} | {metric:25s} | score={data['score']:.3f} | threshold={data['threshold']}"
        )

    overall = "✅ ALL CHECKS PASSED" if results["overall_passed"] else "❌ SOME CHECKS FAILED"
    logger.info(f"\n{overall}")

    # Save results if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output}")

    # Exit with error code if failed (important for CI!)
    sys.exit(0 if results["overall_passed"] else 1)


if __name__ == "__main__":
    main()
