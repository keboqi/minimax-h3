"""Pinned checkouts for the Modal image builder. No Modal SDK required."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time


def checkout(url: str, ref: str, destination: Path) -> None:
    subprocess.run(["git", "init", "-q", destination], check=True)
    git = ["git", "-C", destination]
    subprocess.run([*git, "remote", "add", "origin", url], check=True)
    # Retry only the network operation. Never fall back to an unpinned branch.
    for attempt in range(3):
        try:
            subprocess.run(
                [*git, "fetch", "--depth", "1", "origin", ref],
                check=True, timeout=300,
            )
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed to fetch {url} at {ref} after 3 attempts") from exc
            print(f"[modal-h3] Retrying {url} at {ref}", flush=True)
            time.sleep(2 ** attempt)
    subprocess.run([*git, "checkout", "--detach", ref], check=True)
    print(f"[modal-h3] {destination.name} at {ref[:12]}", flush=True)


def install_nodes(root: Path, sources: dict[str, tuple[str, str]], *, subtree_only: set[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)

    def install(name: str) -> None:
        destination = root / name
        if name in subtree_only:
            # Only publish the comfyui/ package from these larger repositories.
            with TemporaryDirectory(dir=root) as staging:
                repo = Path(staging) / name
                checkout(*sources[name], repo)
                (repo / "comfyui").rename(destination)
        else:
            checkout(*sources[name], destination)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(install, name) for name in sources]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            for future in futures:
                future.cancel()
