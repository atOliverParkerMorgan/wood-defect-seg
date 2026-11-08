"""Moved to `wood_seg.annotation.knot.render`. This name still imports, as the same module object."""
import sys

from wood_seg.annotation.knot import render as _moved

sys.modules[__name__] = _moved
