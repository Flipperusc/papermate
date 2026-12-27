"""Default worker capabilities, without loading deployment settings or storage."""

DEFAULT_WORKER_LANES: tuple[tuple[str, ...], ...] = (
    ("parse",),
    ("index",),
    ("translate", "card", "eval"),
)
JOB_TYPES = {kind for lane in DEFAULT_WORKER_LANES for kind in lane}
