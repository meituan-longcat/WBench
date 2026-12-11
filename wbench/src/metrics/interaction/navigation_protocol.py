"""Shared navigation vocabulary and versioned artifact directory (no ML dependencies)."""

METRIC_NAV_PROTOCOL = "rotation_reverse_evidence_v1"
NAV_ACTIONS = frozenset(
    (
        "W",
        "A",
        "S",
        "D",
        "left",
        "right",
        "up",
        "down",
        "W+A",
        "W+D",
        "S+D",
        "W+left",
        "W+right",
        "W+up",
        "W+down",
    )
)
