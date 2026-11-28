"""RecapAI: Turning Lectures into Notes and Quizzes.

A classical, self-implemented NLP pipeline (no LLMs):
    Input Handler -> Preprocessing -> TextRank Summarization
    -> Keyword & Entity Extraction (TF-IDF + POS) -> Quiz Generator -> Output
"""

from .pipeline import RecapAI, RecapResult

__all__ = ["RecapAI", "RecapResult"]
__version__ = "1.0.0"
