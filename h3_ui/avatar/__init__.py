"""Avatar workspace (`/avatar/`): shared 2D Virtual Hosts studio."""

from .page import AvatarPageServices, install_avatar_page
from .tab import FRAME, build_avatar_tab

__all__ = ["AvatarPageServices", "FRAME", "build_avatar_tab", "install_avatar_page"]
