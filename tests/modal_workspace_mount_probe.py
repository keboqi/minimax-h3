"""Check whether a Modal container can host a userspace network filesystem mount."""

import modal

app = modal.App("prism-workspace-mount-probe")
image = modal.Image.debian_slim().apt_install("fuse3", "rclone")


def check_mount():
    import os
    import subprocess
    import tempfile
    import time
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        mount = root / "mount"
        source.mkdir()
        mount.mkdir()
        (source / "probe").write_text("workspace mount probe")
        with (root / "mount.log").open("w+") as log:
            process = subprocess.Popen(
                ["rclone", "mount", str(source), str(mount), "--vfs-cache-mode", "writes"],
                stdout=log, stderr=log,
            )
            mounted = False
            readable = False
            try:
                for _ in range(50):
                    mounted = os.path.ismount(mount)
                    if mounted or process.poll() is not None:
                        break
                    time.sleep(0.1)
                readable = mounted and (mount / "probe").read_text() == "workspace mount probe"
            finally:
                if mounted:
                    subprocess.run(["fusermount3", "-u", str(mount)], timeout=5, check=False)
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)
            log.seek(0)
            return {
                "fuse_device": os.path.exists("/dev/fuse"),
                "mounted": mounted,
                "readable": readable,
                "log": log.read(),
            }


@app.function(image=image, timeout=60)
def check_function_mount():
    return check_mount()


@app.local_entrypoint()
def main(vm: bool = False):
    if not vm:
        print(check_function_mount.remote())
        return

    import inspect

    sandbox = modal.Sandbox.create(app=app, image=image, runtime="vm", timeout=90)
    try:
        code = inspect.getsource(check_mount) + "\nprint(check_mount())"
        process = sandbox.exec("python", "-c", code, timeout=30)
        print(process.stdout.read())
        if process.wait():
            raise RuntimeError(process.stderr.read())
    finally:
        sandbox.terminate()
