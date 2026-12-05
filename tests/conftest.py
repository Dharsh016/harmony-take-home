import os

# Tests never load the real model: they must run offline and give the same result everywhere.
os.environ["HARMONY_EMBEDDINGS"] = "off"
