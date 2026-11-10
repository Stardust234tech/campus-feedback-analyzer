"""Module 3: Database Manager.

Goal:
    Persist structured feedback records to a relational DB (SQLite/MySQL)
    and vector embeddings to ChromaDB.
"""


def init_relational_db():
    """Initialize the relational database schema and return a connection."""
    raise NotImplementedError("Module 3 (init_relational_db) is not implemented yet.")


def store_feedback(text: str, language: str, ai_json: dict, embedding: list[float]) -> None:
    """Store analyzed feedback in both the relational DB and ChromaDB."""
    raise NotImplementedError("Module 3 (store_feedback) is not implemented yet.")
