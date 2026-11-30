import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import h3_models
from h3_app import model_service


class HfCacheCleanupTests(unittest.TestCase):
    def test_kandinsky_vsr_clean_install_and_reuse(self):
        keys = h3_models.KANDINSKY_VSR_MODEL_KEYS
        specs = [h3_models.MODEL_SPECS[key] for key in keys]
        weights = b"x" * (h3_models.MIN_VALID_MODEL_BYTES + 1)
        contents = {
            spec.filename: b"{}" if spec.filename.endswith(".json") else weights
            for spec in specs
        }
        files = {
            name: SimpleNamespace(size=len(content), blob_id=name, lfs=None)
            for name, content in contents.items()
        }

        def download(*, filename, local_files_only=False, cache_dir=None, **_kwargs):
            if local_files_only:
                raise FileNotFoundError("not in the shared cache")
            cached = Path(cache_dir) / "blob"
            cached.parent.mkdir(parents=True)
            cached.write_bytes(contents[filename])
            return str(cached)

        with (
            TemporaryDirectory() as directory,
            patch.object(h3_models, "_fetch_repo", return_value=(specs[0].revision, files)),
            patch("huggingface_hub.hf_hub_download", side_effect=download) as hub,
        ):
            root = Path(directory) / "models"
            manifest = root / "manifest.json"
            sync_args = dict(root=root, manifest_path=manifest, model_keys=keys)
            h3_models.sync_models(**sync_args, token="test")
            for spec in specs:
                target = root / spec.folder / spec.local_name
                self.assertEqual(target.read_bytes(), contents[spec.filename])
            self.assertFalse(list(root.rglob("*.partial")))
            self.assertEqual(h3_models.stale_model_keys(**sync_args), [])

            hub.reset_mock()
            h3_models.sync_models(**sync_args, token="test")
            hub.assert_not_called()

    def test_concurrent_downloads_use_private_caches_before_cleanup(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            finished = set()
            cleaned = []
            caches = {}
            keys = ("ltx25_video_vae", "ltx25_audio_vae")

            def plan_model(**kwargs):
                key = kwargs["key"]
                return {
                    "key": key,
                    "spec": kwargs["spec"],
                    "dest": root / key,
                    "manifest_key": key,
                    "remote_ok": True,
                    "revision": "rev",
                    "sha256": None,
                    "size": 4,
                    "blob_id": key,
                    "identity": key,
                    "needs_download": True,
                }

            def download(plan, _token, _log_prefix, cleanup_cache):
                self.assertFalse(cleanup_cache)
                caches[plan["key"]] = plan["cache_dir"]
                plan["dest"].write_bytes(b"data")
                plan["cached_path"] = root / "cache" / plan["key"]
                finished.add(plan["key"])
                return plan["key"]

            def cleanup(_cached, plan, log_prefix):
                self.assertEqual(log_prefix, "[h3-models]")
                self.assertIn(plan["key"], finished)
                cleaned.append(plan["key"])

            with (
                patch.object(h3_models, "_fetch_repositories", return_value={}),
                patch.object(h3_models, "_plan_model", side_effect=plan_model),
                patch.object(h3_models, "_download_model", side_effect=download),
                patch.object(h3_models, "_remove_hf_cache", side_effect=cleanup),
                patch.object(h3_models, "_build_config", return_value={}),
            ):
                h3_models.sync_models(
                    root=root,
                    manifest_path=root / "manifest.json",
                    model_keys=keys,
                    download_workers=2,
                )
            self.assertEqual(set(cleaned), set(keys))
            self.assertEqual(len(set(caches.values())), len(keys))

    def test_ltx_cache_failure_does_not_claim_authentication_failed(self):
        runtime = SimpleNamespace(
            comfy_dir=Path("comfy"), models_config=Path("models/config.json")
        )

        def fail_sync(**_kwargs):
            try:
                raise FileNotFoundError("snapshot directory disappeared")
            except FileNotFoundError as exc:
                raise RuntimeError("one model download failed") from exc

        with (
            patch.object(model_service, "missing_ltx25_model_names", return_value=["vae"]),
            patch.object(model_service, "resolve_hf_token", return_value="token"),
            patch.object(model_service, "sync_models", side_effect=fail_sync),
        ):
            with self.assertRaisesRegex(model_service.H3Error, "cache path disappeared"):
                model_service.ensure_ltx25_models(runtime=runtime)

    def test_remove_hf_cache_cleans_snapshot_and_blob_without_touching_dest(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            hub = temp / "hub"
            repo_dir = hub / "models--testorg--testmodel"
            blobs_dir = repo_dir / "blobs"
            snapshots_dir = repo_dir / "snapshots" / "commit123"
            blobs_dir.mkdir(parents=True)
            snapshots_dir.mkdir(parents=True)
            (repo_dir / "refs").mkdir()
            (repo_dir / "refs" / "main").write_text("commit123")
            (repo_dir / ".no_exist" / "commit123").mkdir(parents=True)
            (repo_dir / ".no_exist" / "commit123" / "missing.bin").touch()

            blob_sha = "aabbccddeeff11223344"
            blob_file = blobs_dir / blob_sha
            blob_file.write_bytes(b"model-weights-content")

            snapshot_file = snapshots_dir / "model.safetensors"
            try:
                snapshot_file.symlink_to(blob_file)
            except OSError:
                # Fallback to hardlink if symlinks not permitted
                os.link(blob_file, snapshot_file)

            comfy_models = temp / "ComfyUI" / "models" / "diffusion_models"
            comfy_models.mkdir(parents=True)
            dest = comfy_models / "model.safetensors"
            dest.write_bytes(b"model-weights-content")

            plan = {
                "dest": dest,
                "sha256": blob_sha,
                "blob_id": blob_sha,
            }

            self.assertTrue(snapshot_file.exists() or snapshot_file.is_symlink())
            self.assertTrue(blob_file.exists())
            self.assertTrue(dest.exists())

            h3_models._remove_hf_cache(snapshot_file, plan=plan)

            self.assertFalse(snapshot_file.exists())
            self.assertFalse(snapshot_file.is_symlink())
            self.assertFalse(blob_file.exists())
            self.assertFalse(repo_dir.exists())

            # Crucial: destination file in ComfyUI models must remain untouched!
            self.assertTrue(dest.exists())
            self.assertEqual(dest.read_bytes(), b"model-weights-content")

    def test_download_recreates_removed_destination_before_installing(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            cached_dir = temp / "hub" / "models--org--repo" / "snapshots" / "rev1"
            cached_dir.mkdir(parents=True)
            cached_file = cached_dir / "weights.safetensors"
            cached_file.write_bytes(b"downloaded-data")

            dest = temp / "comfy" / "models" / "transformer" / "weights.safetensors"
            dest.parent.mkdir(parents=True)

            spec = h3_models.ModelSpec(
                repo_id="org/repo",
                folder="test",
                filename="weights.safetensors",
                source="test",
            )
            plan = {
                "key": "test_key",
                "spec": spec,
                "dest": dest,
                "revision": "rev1",
                "size": len(b"downloaded-data"),
                "sha256": None,
                "blob_id": None,
            }

            def download(**_kwargs):
                dest.parent.rmdir()
                return str(cached_file)

            with patch("huggingface_hub.hf_hub_download", side_effect=download):
                result = h3_models._download_model(plan, token=None, log_prefix="[test]")

            self.assertEqual(result, "test_key")
            self.assertTrue(dest.is_file())
            self.assertEqual(dest.read_bytes(), b"downloaded-data")
            # Cached file must have been removed immediately
            self.assertFalse(cached_file.exists())

    def test_download_links_the_cached_blob_instead_of_copying(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            repo = temp / "hub" / "models--org--repo"
            blob = repo / "blobs" / "abc123"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"complete download")
            cached = repo / "snapshots" / "rev1" / "weights.bin"
            cached.parent.mkdir(parents=True)
            try:
                cached.symlink_to(blob)
            except OSError:
                os.link(blob, cached)  # Windows without symlink rights, like the Hub
            dest = temp / "comfy" / "weights.bin"
            dest.parent.mkdir()
            spec = h3_models.ModelSpec(
                repo_id="org/repo", folder="test", filename="weights.bin", source="test"
            )
            plan = {
                "key": "test_key", "spec": spec, "dest": dest,
                "revision": "rev1", "size": blob.stat().st_size,
            }
            with (
                patch("huggingface_hub.hf_hub_download", return_value=str(cached)),
                patch.object(h3_models.shutil, "copy2", side_effect=AssertionError("copied")),
            ):
                h3_models._download_model(plan, token=None, log_prefix="[test]")

            self.assertEqual(dest.read_bytes(), b"complete download")
            # The cache entry is gone; the model file keeps the downloaded bytes.
            self.assertFalse(cached.exists() or cached.is_symlink())
            self.assertFalse(blob.exists())
            self.assertFalse(dest.with_suffix(".bin.partial").exists())

    def test_failed_copy_keeps_download_for_retry_and_removes_partial(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            cached = temp / "hub" / "models--org--repo" / "snapshots" / "rev1" / "weights.bin"
            cached.parent.mkdir(parents=True)
            cached.write_bytes(b"complete download")
            dest = temp / "comfy" / "weights.bin"
            dest.parent.mkdir()
            spec = h3_models.ModelSpec(
                repo_id="org/repo", folder="test", filename="weights.bin", source="test"
            )
            plan = {
                "key": "test_key", "spec": spec, "dest": dest,
                "revision": "rev1", "size": cached.stat().st_size,
            }

            def fail_copy(_source, target):
                Path(target).write_bytes(b"partial")
                raise OSError("disk full")

            with (
                patch("huggingface_hub.hf_hub_download", return_value=str(cached)),
                patch.object(h3_models.os, "link", side_effect=OSError("cross-device link")),
                patch.object(h3_models.shutil, "copy2", side_effect=fail_copy),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    h3_models._download_model(plan, token=None, log_prefix="[test]")

            self.assertTrue(cached.exists())
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_suffix(".bin.partial").exists())

    def test_remove_hf_cache_preserves_blob_used_by_another_snapshot(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            repo = temp / "hub" / "models--org--repo"
            blob = repo / "blobs" / "shared"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"shared weights")
            first = repo / "snapshots" / "rev1" / "weights.bin"
            second = repo / "snapshots" / "rev2" / "weights.bin"
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            try:
                first.symlink_to(blob)
                second.symlink_to(blob)
            except OSError:
                os.link(blob, first)
                os.link(blob, second)

            dest = temp / "models" / "weights.bin"
            dest.parent.mkdir()
            shutil.copy2(first, dest)
            h3_models._remove_hf_cache(first, plan={"dest": dest, "blob_id": "shared"})

            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertEqual(second.read_bytes(), b"shared weights")
            self.assertTrue(blob.exists())

    def test_prune_hf_cache_cleans_target_repos(self):
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            target_repo = "org/model-target"
            other_repo = "other/model-keep"

            target_folder = temp / f"models--{target_repo.replace('/', '--')}"
            other_folder = temp / f"models--{other_repo.replace('/', '--')}"

            for f in (target_folder / "snapshots" / "revA", other_folder / "snapshots" / "revB"):
                f.mkdir(parents=True)
                (f / "file.bin").write_bytes(b"dummy")

            with patch("huggingface_hub.constants.HF_HUB_CACHE", str(temp)):
                freed = h3_models.prune_hf_cache(repo_ids=[target_repo], log_prefix="[test]")

            self.assertGreater(freed, 0)
            self.assertFalse(target_folder.exists())
            self.assertTrue(other_folder.exists())


if __name__ == "__main__":
    unittest.main()
