"""Portable cross-server project export, import, and remote transfer package."""

from __future__ import annotations

from h3_app.soundstage.results import planning_audio
from h3_app.take_cleanup import (
    build_clear_takes_outcome,
    clear_local_project_history_takes,
    clear_local_projects_history_takes,
    format_clear_takes_message,
    parse_clear_takes_request,
)

from .archive import format_import_summary_headline
from .catalog import (
    delete_local_project,
    inspect_local_project_for_delta,
    list_local_projects,
    project_export_stamp,
    rename_local_project,
)
from .constants import (
    CONFLICT_MODES,
    KIND_LABELS,
    MAX_KNOWN_DIGESTS,
    PROJECT_KINDS,
    PROJECT_TRANSFER_LOCK,
    STORYBOARD_TAKES_MODES,
    TRANSFER_HEADER,
    TRANSFER_SCHEMA_VERSION,
    _ARCHIVE_FIRST_RANGE_BYTES,
    _PARALLEL_UPLOAD_MIN_BYTES,
    build_auth_headers,
    normalize_server_url,
    normalize_storyboard_takes,
    serialize_project_transfer,
)
from .remote import (
    _download_project_archive,
    _retry_sleep_seconds,
    _stream_archive_with_resume,
    fetch_remote_projects,
    import_remote_projects,
)
from .service import (
    build_project_export_plan,
    export_project_archive,
    export_project_delta_archive,
    import_project_archive,
)
from .thumbnails import resolve_project_thumbnail


def _soundstage_plan_audio(runtime, project_name):
    return planning_audio(project_name, runtime.output_dir)


__all__ = [
    "CONFLICT_MODES",
    "KIND_LABELS",
    "MAX_KNOWN_DIGESTS",
    "PROJECT_KINDS",
    "PROJECT_TRANSFER_LOCK",
    "STORYBOARD_TAKES_MODES",
    "TRANSFER_HEADER",
    "TRANSFER_SCHEMA_VERSION",
    "build_auth_headers",
    "build_clear_takes_outcome",
    "build_project_export_plan",
    "clear_local_project_history_takes",
    "clear_local_projects_history_takes",
    "delete_local_project",
    "export_project_archive",
    "export_project_delta_archive",
    "fetch_remote_projects",
    "format_clear_takes_message",
    "format_import_summary_headline",
    "import_project_archive",
    "import_remote_projects",
    "inspect_local_project_for_delta",
    "list_local_projects",
    "normalize_server_url",
    "normalize_storyboard_takes",
    "parse_clear_takes_request",
    "project_export_stamp",
    "rename_local_project",
    "resolve_project_thumbnail",
    "serialize_project_transfer",
]
