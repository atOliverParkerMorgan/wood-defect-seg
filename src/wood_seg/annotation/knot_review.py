"""Moved to `wood_seg.annotation.knot.review`. This name still imports, as the same module object."""
import sys

from wood_seg.annotation.knot import review as _moved

sys.modules[__name__] = _moved
