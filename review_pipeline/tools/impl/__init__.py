"""
Tool implementations. Importing this package registers every tool as a side effect.

Imported lazily by ``registry._ensure_loaded()`` — never at package-import time, because
these modules import ``paper_prep`` / ``clients`` / ``config``, which import
``review_pipeline.tools``.
"""
from review_pipeline.tools.impl import (  # noqa: F401
    structure,
    quotes,
    inpaper,
    literature,
    soundness,
    benchmark,
    scoring,
    persistence,
)
