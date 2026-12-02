"""JSON-line transport for isolated model workers. Keep imports standard-library only."""

import json
import os
from pathlib import Path
import sys
import traceback


def serve_worker(worker_type, models_dir, requests=None, replies=None):
    if replies is None:
        # Keep even native libraries' stdout writes out of the reply stream.
        replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr

    def send(message):
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    worker = worker_type(Path(models_dir))
    for line in requests if requests is not None else sys.stdin.buffer:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")

        def report(status, request_id=request_id):
            send({"id": request_id, "event": "progress", "status": status})

        try:
            result = worker.handle(request, emit=report if request.get("progress") else None)
            reply = {"ok": True, **result}
        except Exception as exc:
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stderr.flush()
        send({"id": request_id, "loaded": worker.loaded, **reply})
