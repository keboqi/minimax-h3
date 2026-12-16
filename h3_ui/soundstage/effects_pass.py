"""Backward-compatible forwarding shim; canonical implementation lives in h3_app.soundstage.geometry.inventory."""

import sys
from h3_app.soundstage.geometry import inventory

sys.modules[__name__] = inventory
