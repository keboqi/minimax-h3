"""Backward-compatible forwarding shim; canonical implementation lives in h3_app.soundstage.geometry.sidecars."""

import sys
from h3_app.soundstage.geometry import sidecars

sys.modules[__name__] = sidecars
