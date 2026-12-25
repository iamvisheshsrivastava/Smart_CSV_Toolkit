import logging
import chromadb
from chromadb.utils import embedding_functions
import uuid

logger = logging.getLogger(__name__)

# Initialize Chroma persistent client
client = chromadb.PersistentClient(path="./vector_store")

# Default embedding function (can switch to OpenAI/HF later)
embedding_func = embedding_functions.DefaultEmbeddingFunction()

# Create or load collection
collection = client.get_or_create_collection(
    name="cleaning_suggestions",
    embedding_function=embedding_func
)

def add_suggestion(suggestion: str, metadata: dict):
    """
    Add a new cleaning suggestion to the vector DB.
    Each suggestion must have a unique metadata['id'].
    """
    # Ensure ID exists
    if "id" not in metadata:
        metadata["id"] = str(uuid.uuid4())

    collection.add(
        documents=[suggestion],
        metadatas=[metadata],
        ids=[metadata["id"]]
    )

def query_suggestions(query: str, session_id: str, n_results=3, include_seed=True):
    """
    Query similar past cleaning suggestions, scoped to the given session_id
    so one user's memory is never visible to another session.

    If include_seed is True, the shared "seed" example suggestions (which
    contain no user data) are also included as general tips.
    """
    if include_seed:
        where = {"session_id": {"$in": [session_id, "seed"]}}
    else:
        where = {"session_id": session_id}
    return collection.query(query_texts=[query], n_results=n_results, where=where)

# --- Seed dummy suggestions (only if DB is empty) ---
# This runs at import time (the first time app.py's `from vector_store.store
# import ...` executes), i.e. during a Streamlit script run - so an
# unhandled exception or network hang here blocks/breaks the whole app
# before any UI can render. `collection.add` invokes the embedding function,
# which - unless the model is already cached (see the Dockerfile's build-time
# warmup step) - downloads an ONNX model from S3 on first use. Seeding is a
# nice-to-have, not core functionality, so any failure here must never take
# the app down with it.
try:
    if collection.count() == 0:
        dummy_data = [
            ("Convert 'DOB' column to datetime", {"id": "seed1", "session_id": "seed", "instruction": "datetime"}),
            ("Drop columns with more than 50% missing values", {"id": "seed2", "session_id": "seed", "instruction": "drop_missing"}),
            ("Normalize numerical columns to 0-1 range", {"id": "seed3", "session_id": "seed", "instruction": "normalize"}),
            ("Trim whitespace in string columns", {"id": "seed4", "session_id": "seed", "instruction": "trim_whitespace"}),
        ]
        for text, meta in dummy_data:
            collection.add(documents=[text], metadatas=[meta], ids=[meta["id"]])
        print("✅ Seeded dummy suggestions into vector DB")
except Exception:
    logger.exception(
        "Failed to seed the vector DB with example suggestions (likely the "
        "embedding model couldn't be loaded/downloaded) - continuing without "
        "them; this does not affect CSV cleaning."
    )

def get_all_suggestions(session_id: str):
    """
    Return all stored suggestions and their metadata for the given
    session_id only, so one user's memory is never visible to another.
    """
    return collection.get(where={"session_id": session_id})

def count_suggestions(session_id: str):
    """
    Return total number of stored suggestions for the given session_id only.
    """
    return collection.get(where={"session_id": session_id}).get("ids", []).__len__()
