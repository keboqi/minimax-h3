"""Shared local image recipe helpers for both Modal deploy entrypoints."""

WORKSHOP_FILES = (
    "gradio_app.py", "h3_models.py", "h3_model_catalog.py", "h3_gpu.py",
    "h3_workshop.py", "h3_prompt_rewriter.py", "h3_requirements.py",
    "h3_workshop_requirements.py",
)
PACKAGES = ("h3_app", "h3_ui")


def install_tailscale(image):
    # A pipeline into sh can succeed even when curl failed or returned partial data.
    return image.apt_install("curl", "ca-certificates").run_commands(
        "curl -fsSL --retry 3 --connect-timeout 20 --max-time 120 "
        "https://tailscale.com/install.sh -o /tmp/h3-tailscale.sh "
        "&& sh /tmp/h3-tailscale.sh && rm /tmp/h3-tailscale.sh",
        "tailscale version",
    )


def mount_runtime(image, local, root, files, directories):
    for source, destination in files:
        image = image.add_local_file(source, remote_path=destination.as_posix(), copy=False)
    for name in directories:
        # Bytecode churn invalidates memory snapshots even when source is unchanged.
        image = image.add_local_dir(
            local / name, remote_path=(root / name).as_posix(), copy=False,
            ignore=["**/__pycache__", "**/*.pyc"],
        )
    return image
