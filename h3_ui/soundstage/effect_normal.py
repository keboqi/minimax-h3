"""Backward-compatible forwarding shim; canonical implementation lives in h3_app.soundstage.geometry.normal."""

import sys
from h3_app.soundstage.geometry import normal

sys.modules[__name__] = normal
