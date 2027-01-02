"""Additional Swiss open data tiles reserved before the second study.

The original training, development and blind areas remain disjoint. Context
models can train only on TRAIN, MORE and EXPANSION. Reserve the last eight
tiles for the final check, without looking at them while selecting models.
"""

EXPANSION = (
    "2677-1249",
    "2678-1249",
    "2680-1249",
    "2681-1249",
    "2682-1245",
    "2683-1245",
    "2684-1248",
    "2684-1252",
)
RESERVE = (
    "2677-1251",
    "2678-1251",
    "2680-1247",
    "2680-1251",
    "2681-1246",
    "2682-1249",
    "2683-1244",
    "2685-1251",
)

# Contiguous viewer and cross-boundary extension. Never used to fit models.
EXTENT = ("2679-1247", "2684-1247", "2685-1247", "2684-1246", "2685-1246")

# A separate transfer panel chosen after the command and corridor experiments.
# These areas are excluded from fitting, all decoder selection and map priors
# supplied to the original 42 panels. They are optional at installation time.
FIELD = (
    "2681-1244",
    "2682-1244",
    "2684-1245",
    "2684-1244",
    "2683-1249",
    "2684-1251",
    "2686-1249",
    "2679-1251",
)
