"""Backward-compatible forwarding shim; canonical implementation lives in h3_app.soundstage.geometry.depth."""

import sys
from h3_app.soundstage.geometry import depth

sys.modules[__name__] = depth
