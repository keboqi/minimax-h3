"""Durable workspace metadata and named production projects.

SQLite is the authority for jobs, ownership, storyboards and asset annotations. The
media listing is a rebuildable index; rebuilding it never discards annotations.
All connections are short lived so backup and threaded Gradio callbacks agree.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager, closing
from starlette.requests import Request

SCHEMA_VERSION = 2
COOKIE = "h3_workspace_owner"
OWNER_TTL = 30 * 86400
_INDEX_ASSET_SQL = (
    "INSERT INTO assets VALUES (?, ?, ?, ?, 1, ?) "
    "ON CONFLICT(path) DO UPDATE SET modified=excluded.modified, "
    "available=1, metadata=excluded.metadata"
)


# Media rows record their family in _media.family; older rows only have it as
# the caption's first segment ("MiniMax H3 · name.mp4 · …").
_CAPTION_SQL = "json_extract(metadata, '$._media.caption')"
_FAMILY_SQL = (
    "COALESCE(json_extract(metadata, '$._media.family'), "
    f"substr({_CAPTION_SQL}, 1, instr({_CAPTION_SQL}, ' · ') - 1))"
)
# rtrim strips the file name back to the last separator, leaving the directory.
_NAME_SQL = "lower(substr(path, length(rtrim(path, replace(replace(path, '/', ''), '\\', ''))) + 1))"
_CATALOG_ORDER = {
    "newest": "modified DESC",
    "oldest": "modified ASC",
    "name": _NAME_SQL + " ASC, modified DESC",
}


class WorkspaceStore:
    def __init__(self, root, *, database=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = Path(database).resolve() if database is not None else self.root / "workspace.sqlite3"
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    "The workspace database requires a newer H3 version."
                )
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL,
                    request_key TEXT, digest TEXT, payload TEXT NOT NULL,
                    UNIQUE(owner, request_key));
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
                    modified REAL NOT NULL, available INTEGER NOT NULL, metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS annotations (
                    asset_id TEXT PRIMARY KEY, tags TEXT NOT NULL DEFAULT '[]',
                    favorite INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS media_catalog (
                    asset_id TEXT PRIMARY KEY REFERENCES assets(id));
                CREATE TABLE IF NOT EXISTS storyboards (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS soundstage_projects (
                    name TEXT PRIMARY KEY, payload TEXT NOT NULL, result TEXT, updated REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS soundstage_pages (
                    name TEXT PRIMARY KEY REFERENCES soundstage_projects(name) ON UPDATE CASCADE ON DELETE CASCADE,
                    site TEXT UNIQUE NOT NULL);
                CREATE TABLE IF NOT EXISTS run_queues (
                    kind TEXT NOT NULL, owner TEXT NOT NULL, updated REAL NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(kind, owner));
                CREATE INDEX IF NOT EXISTS storyboards_owner ON storyboards(owner, updated);
                CREATE INDEX IF NOT EXISTS assets_kind_available_modified ON assets(kind, available, modified DESC);
                CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, created);
            """
            )
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            try:
                db.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                pass
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES ('owner_secret', ?)",
                (secrets.token_hex(32),),
            )
            self.secret = (
                db.execute("SELECT value FROM settings WHERE key='owner_secret'")
                .fetchone()[0]
                .encode()
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=NORMAL")
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        """Read a global workspace setting stored in the ``settings`` table."""
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        """Persist a global workspace setting in the ``settings`` table."""
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))

    def delete_setting(self, key: str) -> None:
        """Remove a global workspace setting from the ``settings`` table."""
        with self.connect() as db:
            db.execute("DELETE FROM settings WHERE key=?", (key,))

    def save_run_queue(self, kind: str, owner: str, payload: dict) -> None:
        """Persist a page queue snapshot (Soundstage Batch or Storyboard Auto Render)."""
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO run_queues (kind, owner, updated, payload) VALUES (?, ?, ?, ?)",
                (str(kind), str(owner), time.time(), json.dumps(payload, ensure_ascii=False)),
            )

    def load_run_queues(self, kind: str) -> dict[str, dict]:
        """Load persisted page queue snapshots for ``kind``, keyed by owner."""
        with self.connect() as db:
            rows = db.execute("SELECT owner, payload FROM run_queues WHERE kind=?", (str(kind),)).fetchall()
        result: dict[str, dict] = {}
        for row in rows:
            try:
                data = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict):
                result[str(row["owner"])] = data
        return result

    def delete_run_queue(self, kind: str, owner: str) -> None:
        """Remove a persisted page queue snapshot."""
        with self.connect() as db:
            db.execute("DELETE FROM run_queues WHERE kind=? AND owner=?", (str(kind), str(owner)))

    def load_job_payload(self, job_id: str) -> dict | None:
        """Read one persisted job payload by ID, or None if not found."""
        with self.connect() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (str(job_id),)).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(row["payload"])
        except (TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def issue_owner(self, owner=None):
        owner = owner or secrets.token_hex(24)
        payload = f"{owner}.{int(time.time()) + OWNER_TTL}"
        return (
            payload
            + "."
            + hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()
        )

    def verify_owner(self, token):
        try:
            owner, expiry, signature = token.split(".")
            if len(owner) != 48 or any(c not in "0123456789abcdef" for c in owner):
                return None
            payload = f"{owner}.{expiry}"
            expected = hmac.new(
                self.secret, payload.encode(), hashlib.sha256
            ).hexdigest()
            return (
                owner
                if int(expiry) > time.time()
                and hmac.compare_digest(signature, expected)
                else None
            )
        except (AttributeError, ValueError):
            return None

    def recovery_key(self, owner):
        return (
            owner
            + "."
            + hmac.new(
                self.secret, ("recovery:" + owner).encode(), hashlib.sha256
            ).hexdigest()
        )

    def recovery_owner(self, key):
        try:
            owner, signature = key.split(".")
            if len(owner) != 48 or any(c not in "0123456789abcdef" for c in owner):
                return None
            return owner if hmac.compare_digest(self.recovery_key(owner), key) else None
        except (ValueError, AttributeError):
            return None

    def save_job(self, job):
        # No prompt text, graph text, uploaded inputs or provider credentials.
        fields = (
            "id",
            "owner",
            "family",
            "prompt_id",
            "output_token",
            "state",
            "stage",
            "created_at",
            "finished_at",
            "outputs",
            "variant",
            "variant_seeds",
            "retry_of",
            "media_indices",
            "output_indices",
            "recoverable_sources",
            "finishing_offsets",
            "idempotency_key",
            "request_digest",
            "canvas_request",
            "source_asset_ids",
        )
        payload = {key: getattr(job, key) for key in fields}
        # Progress/error strings can include backend text. Keep unsaved history
        # technical even when a callback includes user content in its status.
        payload["stage"] = f"{job.family}: {job.state}"
        payload["failed_variants"] = sorted(job.failed_variants)
        payload["ledger"] = [
            {
                k: v
                for k, v in entry.items()
                if k not in {"graph_json", "error", "stage"}
            }
            for entry in job.ledger
        ]
        payload["error"] = (
            "Execution failed; inspect backend history." if job.error else None
        )
        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                (
                    job.id,
                    job.owner,
                    job.created_at,
                    job.idempotency_key,
                    job.request_digest,
                    json.dumps(payload),
                ),
            )

    def jobs(self, owner=None, limit=128):
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM jobs"
                + (" WHERE owner=?" if owner else "")
                + " ORDER BY created DESC LIMIT ?",
                ((owner, limit) if owner else (limit,)),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def job(self, owner, job_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM jobs WHERE id=? AND owner=?", (job_id, owner)
            ).fetchone()
        if row is None:
            raise ValueError("This job is unavailable for this browser owner.")
        return json.loads(row[0])

    def job_for_key(self, owner, key):
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM jobs WHERE owner=? AND request_key=?", (owner, key)
            ).fetchone()
        return json.loads(row[0]) if row else None

    # Storyboards are shared like the Media library: the Workshop and the GPU endpoint
    # are different sites, so their browser owners differ. ``owner`` records the creator.
    def save_storyboard(self, owner, storyboard_id, payload):
        """Insert a storyboard, or replace one with the same id."""
        now = time.time()
        with self.connect() as db:
            db.execute(
                "INSERT INTO storyboards VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "name=excluded.name, updated=excluded.updated, payload=excluded.payload",
                (storyboard_id, owner, payload["name"], now, now, json.dumps(payload)),
            )

    def storyboards(self, owner=None):
        with self.connect() as db:
            return [
                dict(row) for row in db.execute(
                    "SELECT id, name, updated, EXISTS(SELECT 1 FROM json_each(payload, '$.takes')) "
                    "AS generated FROM storyboards ORDER BY updated DESC"
                )
            ]

    def storyboard(self, owner, storyboard_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM storyboards WHERE id=?", (storyboard_id,)).fetchone()
        if row is None:
            raise ValueError("This storyboard no longer exists.")
        return json.loads(row[0])

    def delete_storyboard(self, owner, storyboard_id):
        with self.connect() as db:
            db.execute("DELETE FROM storyboards WHERE id=?", (storyboard_id,))

    def soundstage_projects(self):
        with self.connect() as db:
            return [(row["name"], bool(row["result"])) for row in db.execute(
                "SELECT name, result FROM soundstage_projects ORDER BY updated DESC")]

    def save_soundstage_project(self, name, payload):
        with self.connect() as db:
            db.execute("INSERT INTO soundstage_projects(name, payload, updated) VALUES (?, ?, ?) "
                       "ON CONFLICT(name) DO UPDATE SET payload=excluded.payload, updated=excluded.updated",
                       (name, json.dumps(payload), time.time()))

    def create_soundstage_project(self, name, payload):
        """Create once, including when two server processes use the same workspace."""
        try:
            with self.connect() as db:
                db.execute("INSERT INTO soundstage_projects(name, payload, updated) VALUES (?, ?, ?)",
                           (name, json.dumps(payload), time.time()))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"A project named {name} already exists.") from exc

    def soundstage_project(self, name):
        with self.connect() as db:
            row = db.execute("SELECT payload, result FROM soundstage_projects WHERE name=?", (name,)).fetchone()
        if row is None:
            raise ValueError("Select a saved Sound Stage project.")
        from h3_app.soundstage.slots import upgrade_sound_slots
        return upgrade_sound_slots(json.loads(row["payload"])), row["result"]

    @contextmanager
    def edit_soundstage_project(self, name, *, reset_result=False, result=None):
        """One transactional read/modify/write, including writers in other processes.

        Callers must only do short local edits while holding this transaction.
        Hosted writers and generation run before entering it. A supplied result
        is published with the payload in the same transaction.
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM soundstage_projects WHERE name=?", (name,)).fetchone()
            if row is None:
                raise ValueError("Select a saved Sound Stage project.")
            from h3_app.soundstage.slots import upgrade_sound_slots
            data = upgrade_sound_slots(json.loads(row["payload"]))
            yield data
            db.execute("UPDATE soundstage_projects SET payload=?, updated=?, "
                       "result=CASE WHEN ? THEN NULL ELSE COALESCE(?, result) END WHERE name=?",
                       (json.dumps(data), time.time(), reset_result, result, name))

    def mark_soundstage_generated(self, name, result):
        with self.connect() as db:
            db.execute("UPDATE soundstage_projects SET result=?, updated=? WHERE name=?", (str(result), time.time(), name))

    def soundstage_pages_site(self, name):
        """Keep publishing destinations out of editable and cloned project data."""
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO soundstage_pages(name, site) VALUES (?, ?)",
                       (name, "soundstage-" + uuid.uuid4().hex[:16]))
            return db.execute("SELECT site FROM soundstage_pages WHERE name=?", (name,)).fetchone()[0]

    def delete_soundstage_project(self, name):
        with self.connect() as db:
            cursor = db.execute("DELETE FROM soundstage_projects WHERE name=?", (name,))
        if cursor.rowcount == 0:
            raise ValueError("Select a saved Sound Stage project.")

    def rename_soundstage_project(self, old_name, new_name):
        new_name = str(new_name or "").strip()
        if not new_name:
            raise ValueError("Enter a project name.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT 1 FROM soundstage_projects WHERE name=?", (old_name,)).fetchone()
            if row is None:
                raise ValueError("Select a saved Sound Stage project.")
            if new_name == old_name:
                return
            try:
                db.execute(
                    "UPDATE soundstage_projects SET name=?, updated=? WHERE name=?",
                    (new_name, time.time(), old_name),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f'A Soundstage project named "{new_name}" already exists.') from exc

    def index_asset(self, path, kind, metadata=None):
        path = Path(path).resolve()
        asset_id = uuid.uuid5(uuid.NAMESPACE_URL, path.as_uri()).hex
        with self.connect() as db:
            db.execute(
                _INDEX_ASSET_SQL,
                (
                    asset_id,
                    str(path),
                    kind,
                    path.stat().st_mtime,
                    json.dumps(metadata or {}),
                ),
            )
            if metadata and "_media" in metadata:
                db.execute("INSERT OR IGNORE INTO media_catalog VALUES (?)", (asset_id,))
            else:
                db.execute("DELETE FROM media_catalog WHERE asset_id=?", (asset_id,))
        return asset_id

    def index_assets(self, assets):
        """Commit media records once, preserving existing identities/annotations."""
        rows = []
        indexed = set()
        catalog_ids = []
        uncataloged_ids = []
        for source, kind, metadata in assets:
            try:
                path = Path(source).resolve()
                modified = path.stat().st_mtime
            except OSError:
                continue
            asset_id = uuid.uuid5(uuid.NAMESPACE_URL, path.as_uri()).hex
            rows.append(
                (
                    asset_id,
                    str(path),
                    kind,
                    modified,
                    json.dumps(metadata or {}),
                )
            )
            indexed.add(path)
            if metadata and "_media" in metadata:
                catalog_ids.append((asset_id,))
            else:
                uncataloged_ids.append((asset_id,))
        if rows:
            with self.connect() as db:
                db.executemany(_INDEX_ASSET_SQL, rows)
                db.executemany("INSERT OR IGNORE INTO media_catalog VALUES (?)", catalog_ids)
                db.executemany("DELETE FROM media_catalog WHERE asset_id=?", uncataloged_ids)
        return indexed

    def annotate(self, asset_id, *, tags, favorite):
        tags = sorted({str(tag).strip()[:40] for tag in tags if str(tag).strip()})[:32]
        with self.connect() as db:
            if not db.execute(
                "SELECT id FROM assets WHERE id=?", (asset_id,)
            ).fetchone():
                raise ValueError("The selected asset is unavailable.")
            db.execute(
                "INSERT INTO annotations VALUES (?, ?, ?) ON CONFLICT(asset_id) DO UPDATE SET tags=excluded.tags, favorite=excluded.favorite",
                (asset_id, json.dumps(tags), int(bool(favorite))),
            )

    def add_tags(self, path, tags):
        """Merge ``tags`` into an indexed file's tags, keeping its own tags and favorite; False if not indexed."""
        asset_id = uuid.uuid5(uuid.NAMESPACE_URL, Path(path).resolve().as_uri()).hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT id FROM assets WHERE id=?", (asset_id,)).fetchone():
                return False
            row = db.execute("SELECT tags, favorite FROM annotations WHERE asset_id=?", (asset_id,)).fetchone()
            current = json.loads(row["tags"]) if row else []
            merged = sorted({str(tag).strip()[:40] for tag in [*current, *tags] if str(tag).strip()})[:32]
            db.execute(
                "INSERT INTO annotations VALUES (?, ?, ?) ON CONFLICT(asset_id) DO UPDATE SET tags=excluded.tags",
                (asset_id, json.dumps(merged), int(row["favorite"]) if row else 0),
            )
        return True

    def search_assets(self, *, query="", kind=None, favorite=False, limit=200):
        pattern = (
            "%"
            + query.casefold()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
            + "%"
        )
        with self.connect() as db:
            rows = db.execute(
                "SELECT a.*, COALESCE(n.tags, '[]') AS tags, COALESCE(n.favorite, 0) AS favorite "
                "FROM assets a LEFT JOIN annotations n ON a.id=n.asset_id "
                "WHERE available=1 AND (? IS NULL OR kind=?) AND (?=0 OR n.favorite=1) "
                "AND lower(path || ' ' || COALESCE(n.tags,'[]') || ' ' || metadata) LIKE ? ESCAPE '\\' "
                "ORDER BY modified DESC LIMIT ?",
                (
                    kind,
                    kind,
                    int(favorite),
                    pattern,
                    -1 if limit is None else min(max(1, limit), 200),
                ),
            ).fetchall()
        results = []
        for row in rows:
            data = dict(row)
            data["metadata"] = json.loads(data["metadata"])
            data["tags"] = json.loads(data["tags"])
            results.append(data)
        return results

    def _catalog_scope(self, roots):
        """Available, cataloged assets under the managed roots: the shared FROM/WHERE."""
        where = (
            "FROM assets a JOIN media_catalog c ON c.asset_id=a.id LEFT JOIN annotations n ON a.id=n.asset_id "
            "WHERE available=1 "
        )
        params = ()
        if roots:
            prefixes = tuple(str(root) + os.sep for root in roots)
            where += "AND (" + " OR ".join("substr(path,1,?)=?" for _ in prefixes) + ") "
            params += tuple(value for prefix in prefixes for value in (len(prefix), prefix))
        return where, params

    def catalog_page(
        self,
        *,
        kind,
        query="",
        favorite=False,
        limit=None,
        offset=0,
        roots=None,
        engine="",
        sort="newest",
    ):
        """Read a bounded, persisted media page without touching output files."""
        pattern = "%" + query.casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where, params = self._catalog_scope(roots)
        if kind and kind != "All":
            where += "AND kind=? "
            params += (kind,)
        where += "AND (?=0 OR n.favorite=1) "
        params += (int(favorite),)
        if query.strip():
            where += "AND lower(path || ' ' || COALESCE(n.tags,'[]') || ' ' || metadata) LIKE ? ESCAPE '\\' "
            params += (pattern,)
        if engine:
            where += f"AND {_FAMILY_SQL}=? "
            params += (engine,)
        safe_limit = -1 if limit is None else max(0, int(limit))
        safe_offset = max(0, int(offset or 0))
        page_sql = " LIMIT ? OFFSET ?" if safe_offset > 0 else " LIMIT ?"
        page_params = (*params, safe_limit, safe_offset) if safe_offset > 0 else (*params, safe_limit)
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) " + where, params).fetchone()[0]
            rows = db.execute(
                "SELECT a.*, COALESCE(n.tags,'[]') AS tags, COALESCE(n.favorite,0) AS favorite "
                + where + "ORDER BY " + _CATALOG_ORDER.get(sort, _CATALOG_ORDER["newest"]) + page_sql,
                page_params,
            ).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["metadata"] = json.loads(record["metadata"])
            record["tags"] = json.loads(record["tags"])
            records.append(record)
        return records, total

    def asset_lineage(self, asset_id, *, limit=8):
        """The assets this one was made from, and copies made from it (newest first).

        Snapshots link outputs by ``source_asset_ids``; image enhancements written
        before that also name their source file in ``settings.source``.
        """
        with self.connect() as db:
            row = db.execute("SELECT path, metadata FROM assets WHERE id=?", (asset_id,)).fetchone()
            if row is None:
                return [], []
            source_ids = json.loads(row["metadata"]).get("source_asset_ids") or []
            sources = db.execute(
                "SELECT path, metadata FROM assets WHERE id IN (SELECT value FROM json_each(?)) LIMIT ?",
                (json.dumps(source_ids), limit),
            ).fetchall()
            copies = db.execute(
                "SELECT path, metadata FROM assets WHERE available=1 AND id<>? AND ("
                "EXISTS (SELECT 1 FROM json_each(metadata, '$.source_asset_ids') WHERE value=?) "
                "OR json_extract(metadata, '$.settings.source')=?) ORDER BY modified DESC LIMIT ?",
                (asset_id, asset_id, Path(row["path"]).name, limit),
            ).fetchall()
        return (
            [(item["path"], json.loads(item["metadata"])) for item in sources],
            [(item["path"], json.loads(item["metadata"])) for item in copies],
        )

    def catalog_summary(self, *, roots=None):
        """Counts per media kind and the engines (families) present in each."""
        where, params = self._catalog_scope(roots)
        counts, engines = {}, {}
        with self.connect() as db:
            for kind, family, count in db.execute(
                f"SELECT kind, {_FAMILY_SQL} AS family, COUNT(*) " + where + "GROUP BY kind, family ORDER BY family",
                params,
            ):
                counts[kind] = counts.get(kind, 0) + count
                if family:
                    engines.setdefault(kind, []).append(family)
        return counts, engines

    def forget_asset(self, source):
        with self.connect() as db:
            db.execute("UPDATE assets SET available=0 WHERE path=?", (str(Path(source).resolve()),))

    def reconcile_catalog(self, paths, roots, *, started_ns):
        with self.connect() as db:
            db.execute("CREATE TEMP TABLE seen_media (path TEXT PRIMARY KEY)")
            db.executemany("INSERT OR IGNORE INTO seen_media VALUES (?)", ((path,) for path in paths))
            for root in roots:
                prefix = str(root) + os.sep
                db.execute(
                    "UPDATE assets SET available=0 WHERE substr(path,1,?)=? AND path NOT IN (SELECT path FROM seen_media) "
                    "AND COALESCE(json_extract(metadata, '$._media.registered_ns'),0)<=?",
                    (len(prefix), prefix, started_ns),
                )

    def rebuild_index(self, paths):
        # Keep identity and annotation rows authoritative, even for missing files.
        with self.connect() as db:
            db.execute("UPDATE assets SET available=0")
        for path, kind, metadata in paths:
            if Path(path).is_file():
                self.index_asset(path, kind, metadata)

    def backup(self, destination):
        destination = Path(destination).resolve()
        if destination == self.database:
            raise ValueError("The backup must use a different path.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as source, closing(sqlite3.connect(destination)) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("Workspace backup failed its integrity check.")
        return destination


def _configured_api_key() -> str:
    return (os.getenv("H3_WORKSHOP_API_KEY") or os.getenv("H3_API_KEY") or "").strip()


def _extract_api_key(request) -> str:
    headers = getattr(request, "headers", None)
    if not headers:
        return ""
    direct = str(headers.get("x-h3-api-key") or "").strip()
    if direct:
        return direct
    auth = str(headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def api_key_owner(request) -> str | None:
    """Resolve a stable owner for stateless API agents authenticated via ``H3_WORKSHOP_API_KEY``.

    Returns ``None`` when no API key is presented. Raises ``PermissionError`` when a key is
    presented but does not match the configured server key.
    """
    presented = _extract_api_key(request)
    if not presented:
        return None
    expected = _configured_api_key()
    if not expected or not hmac.compare_digest(presented, expected):
        raise PermissionError("Invalid Workshop API key.")
    headers = getattr(request, "headers", None)
    raw_id = str(headers.get("x-h3-agent-id") or "").strip() if headers else ""
    if raw_id:
        safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in raw_id)[:40].strip("_")
        if safe:
            return f"agent:{safe}"
    return "agent"


def request_owner(request, store):
    agent_owner = api_key_owner(request)
    if agent_owner:
        return agent_owner
    token = getattr(request, "cookies", {}).get(COOKIE)
    owner = store.verify_owner(token) if store else None
    if owner:
        return owner
    # Unit fixtures and direct API clients still receive isolated session scopes.
    session = getattr(request, "session_hash", None)
    if session:
        return "api:" + session if store else session
    raise ValueError("A browser owner or live API session is required.")


def install_owner_cookie(app, store):
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse

    @app.post("/workspace/owner/recover")
    async def recover_owner(request: Request):
        payload = await request.json()
        owner = store.recovery_owner(payload.get("key"))
        if not owner:
            raise HTTPException(403, "Invalid browser recovery key")
        response = JSONResponse({"restored": True})
        response.set_cookie(
            COOKIE,
            store.issue_owner(owner),
            max_age=OWNER_TTL,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
        return response

    @app.middleware("http")
    async def owner_cookie(request, call_next):
        from h3_app.llm.gemini import owner_context

        try:
            agent_owner = api_key_owner(request)
        except PermissionError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=401)
        if agent_owner:
            with owner_context(agent_owner):
                return await call_next(request)

        token = request.cookies.get(COOKIE)
        owner = store.verify_owner(token)
        issued = None
        if not owner:
            issued = store.issue_owner()
            owner = store.verify_owner(issued)
            request.scope["headers"] = [
                (k, v) for k, v in request.scope["headers"] if k != b"cookie"
            ] + [
                (
                    b"cookie",
                    (
                        request.headers.get("cookie", "") + f"; {COOKIE}={issued}"
                    ).encode(),
                )
            ]
        elif int(token.split(".")[1]) - time.time() < 7 * 86400:
            issued = store.issue_owner(owner)
        with owner_context(owner):
            response = await call_next(request)
        if issued and request.url.path != "/workspace/owner/recover":
            response.set_cookie(
                COOKIE,
                issued,
                max_age=OWNER_TTL,
                httponly=True,
                samesite="lax",
                secure=request.url.scheme == "https",
            )
        return response


def default_store(outputs_dir):
    override = os.getenv("H3_WORKSPACE_DIR")
    if override:
        return WorkspaceStore(override)
    output = Path(outputs_dir).resolve()
    root = output / ".h3-workspace"
    previous = output.parent / "h3-workspace" / "workspace.sqlite3"
    destination = root / "workspace.sqlite3"
    if not destination.is_file() and previous.is_file():
        root.mkdir(parents=True, exist_ok=True)
        temporary = root / f"migration-{uuid.uuid4().hex}.sqlite3"
        try:
            with closing(sqlite3.connect(previous)) as source, closing(sqlite3.connect(temporary)) as target:
                source.backup(target)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return WorkspaceStore(output.parent / "h3-workspace", database=destination)
