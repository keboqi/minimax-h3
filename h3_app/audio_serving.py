"""Scheduling and checkpoint I/O for the isolated audio tools process."""

from contextlib import contextmanager
import os
import sys
import threading
import traceback

from h3_gpu import has_full_studio


@contextmanager
def read_ahead(paths):
    """Warm the OS file cache during library imports without retaining a second checkpoint."""
    done = threading.Event()

    def read():
        buffer = bytearray(4 << 20)
        for path in paths:
            try:
                with path.open("rb", buffering=0) as stream:
                    while not done.is_set() and stream.readinto(buffer):
                        pass
            except OSError:
                # The actual loader owns missing-file and permission errors.
                continue

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def batch_limit(name):
    default = 16 if has_full_studio() else 4
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def serve_batches(items, *, plan, infer, write, keep_going):
    """Group compatible jobs, split failed inference, and commit each output only once."""
    outputs = [None] * len(items)
    errors = [""] * len(items)
    groups = {}

    def fail(index, exc):
        if not keep_going:
            raise exc
        traceback.print_exc()
        errors[index] = f"{type(exc).__name__}: {exc}"

    for index, item in enumerate(items):
        try:
            key, limit, cost = plan(item)
            groups.setdefault((key, limit), []).append((cost, index))
        except Exception as exc:
            fail(index, exc)

    def run(indices):
        try:
            results = infer([items[i] for i in indices])
            if len(results) != len(indices):
                raise RuntimeError(f"Expected {len(indices)} clips, received {len(results)}")
        except Exception as exc:
            if len(indices) == 1:
                fail(indices[0], exc)
                return
            print(f"[audio-tools] Splitting batch of {len(indices)} after {type(exc).__name__}",
                  file=sys.stderr, flush=True)
        else:
            for i, result in zip(indices, results):
                try:
                    outputs[i] = write(items[i], result)
                except Exception as exc:
                    fail(i, exc)
            return
        # Leave the exception scope before retrying so the traceback releases GPU tensors.
        middle = len(indices) // 2
        run(indices[:middle])
        run(indices[middle:])

    for (_, limit), group in groups.items():
        indices = [i for _, i in sorted(group)]
        for start in range(0, len(indices), limit):
            run(indices[start:start + limit])
    return {"outputs": outputs, "errors": errors}
