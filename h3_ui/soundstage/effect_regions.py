"""Backward-compatible forwarding shim; canonical implementation lives in h3_app.soundstage.geometry.regions."""

import sys
from h3_app.soundstage.geometry import regions

sys.modules[__name__] = regions
