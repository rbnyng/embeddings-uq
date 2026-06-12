"""Central configuration: paths, embedding registry, constants."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
RESULTS = REPO / "results"
FIGURES = REPO / "figures"

# Dynamic World land-cover classes (order matters: matches CSV columns).
DW_CLASSES = ["water", "trees", "grass", "flooded_vegetation", "crops",
              "shrub_and_scrub", "built", "bare", "snow_and_ice"]

# Frozen foundation embeddings: short name -> data subdirectory.
# AE/Te are pixel (Sentinel-derived) embeddings; Sa/Ge are location-only embeddings.
EMBEDDINGS = {"AE": "alphaearth_centre", "Te": "tessera_centre",
              "Sa": "satclip", "Ge": "geoclip"}
PIXEL_EMBEDDINGS = ["AE", "Te"]
LOCATION_EMBEDDINGS = ["Sa", "Ge"]

DEFAULT_SEEDS = list(range(10))


def embedding_csv(name: str, task: str) -> Path:
    """Path to an embedding CSV for a task. Handles the geoclip .zip transparently
    (pandas reads `.csv.zip` directly, so no manual unzip is ever needed)."""
    d = EMBEDDINGS[name]
    p = DATA / d / f"{task}_{d}.csv"
    return p if p.exists() else Path(str(p) + ".zip")
