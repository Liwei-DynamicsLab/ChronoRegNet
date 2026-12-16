import hashlib
import importlib.util
import io
import json
import os
import stat
import tempfile
import unittest
from unittest.mock import patch
import urllib.request
import zipfile
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "reproduce/data/fetch.py"
SPEC = importlib.util.spec_from_file_location("data_fetch", PATH)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class DataAssetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def archive(self, names):
        path = self.root / "input.zip"
        with zipfile.ZipFile(path, "w") as stream:
            for name in names:
                stream.writestr(name, b"data")
        return path

    def test_distribution_index_is_local_only(self):
        records = json.loads(PATH.with_name("assets.json").read_text(encoding="utf-8"))["assets"]
        with patch.object(fetch.urllib.request, "build_opener") as network:
            for asset in records:
                with self.subTest(asset=asset["id"]):
                    self.assertIn(asset["access_status"], fetch.LOCAL_ONLY)
                    self.assertFalse(asset.get("url") or asset.get("api_url"))
                    with patch("sys.argv", ["fetch.py", asset["id"], "--output",
                                            str(self.root / asset["filename"])]), \
                            patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
                        fetch.main()
                    self.assertIn("no current download", err.getvalue())
            network.assert_not_called()

    def test_verified_existing_file_avoids_download(self):
        path = self.root / "existing"
        path.write_bytes(b"data")
        asset = {"bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()}
        self.assertEqual(fetch.download(asset, path), path)

    def test_hash_failure_leaves_existing_file_intact(self):
        path = self.root / "existing"
        path.write_bytes(b"data")
        with self.assertRaises(ValueError):
            fetch.download({"bytes": 4, "sha256": "0" * 64}, path)
        self.assertEqual(path.read_bytes(), b"data")

    def test_safe_archive_preserves_payload(self):
        destination = self.root / "unpacked"
        fetch.extract(self.archive(["data/array.txt"]), destination, 4)
        self.assertEqual((destination / "data/array.txt").read_bytes(), b"data")
        with self.assertRaises(FileExistsError):
            fetch.extract(self.root / "input.zip", destination, 4)

    def test_unsafe_member_is_rejected_before_extraction(self):
        for name in ("../outside", "/absolute", "C:/drive", "folder\\..\\outside"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    fetch.extract(self.archive([name]), self.root / "unpacked", 100)
                self.assertFalse((self.root / "unpacked").exists())

    def test_case_collisions_are_rejected(self):
        with self.assertRaises(ValueError):
            fetch.extract(self.archive(["Data", "data"]), self.root / "unpacked", 100)

    def test_symlinks_are_rejected(self):
        path = self.root / "link.zip"
        member = zipfile.ZipInfo("link")
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(path, "w") as stream:
            stream.writestr(member, "outside")
        with self.assertRaises(ValueError):
            fetch.extract(path, self.root / "unpacked", 100)

    def test_unpacked_size_is_bounded(self):
        with self.assertRaises(ValueError):
            fetch.extract(self.archive(["data"]), self.root / "unpacked", 3)

    def test_cross_host_redirect_drops_authorization(self):
        original = urllib.request.Request("https://api.github.com/asset", headers={"Authorization": "Bearer test-value"})
        redirected = fetch.HTTPSRedirect().redirect_request(original, None, 302, "Found", {}, "https://release-assets.githubusercontent.com/file")
        self.assertFalse(redirected.has_header("Authorization"))

    def test_http_redirect_is_rejected(self):
        original = urllib.request.Request("https://api.github.com/asset")
        with self.assertRaises(ValueError):
            fetch.HTTPSRedirect().redirect_request(original, None, 302, "Found", {}, "http://example.com/file")

    def test_token_cannot_be_sent_to_another_host(self):
        with self.assertRaises(ValueError):
            fetch.download({"api_url": "https://example.com/asset"}, self.root / "asset", "test-value")

    def multipart_fixture(self):
        destination = self.root / "data.zip"
        cache = self.root / ".data.zip.parts"
        cache.mkdir()
        parts = []
        for index, value in enumerate((b"first", b"second")):
            name = f"part{index}"
            (cache / name).write_bytes(value)
            parts.append({"filename": name, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()})
        return destination, {"bytes": 11, "sha256": hashlib.sha256(b"firstsecond").hexdigest(), "parts": parts}

    def test_multipart_assembles_verified_parts_in_registered_order(self):
        destination, asset = self.multipart_fixture()
        fetch.download(asset, destination)
        self.assertEqual(destination.read_bytes(), b"firstsecond")

    def test_corrupt_part_does_not_create_combined_output(self):
        destination, asset = self.multipart_fixture()
        (self.root / ".data.zip.parts/part0").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            fetch.download(asset, destination)
        self.assertFalse(destination.exists())

    def test_multipart_combined_hash_is_checked(self):
        destination, asset = self.multipart_fixture()
        asset["parts"].reverse()
        with self.assertRaises(ValueError):
            fetch.download(asset, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".assemble-*")), [])

    def test_multipart_paths_and_size_totals_are_validated(self):
        destination, asset = self.multipart_fixture()
        asset["parts"][0]["filename"] = "../outside"
        with self.assertRaises(ValueError):
            fetch.download(asset, destination)
        asset["parts"][0]["filename"] = "PART1"
        with self.assertRaises(ValueError):
            fetch.download(asset, destination)
        asset["parts"][0]["filename"] = "part0"
        asset["bytes"] += 1
        with self.assertRaises(ValueError):
            fetch.download(asset, destination)

    def call_private_multipart_cli(self, asset, destination):
        manifest = self.root / 'assets.json'
        manifest.write_text(json.dumps({'assets': [dict(asset, id='test',
            access_status='private_repository_authorization_required')]}), encoding='utf-8')
        with patch.dict(os.environ, {}, clear=True), patch('sys.argv', [
                'fetch.py', 'test', '--output', str(destination), '--manifest', str(manifest)]), \
                patch('sys.stdout', io.StringIO()), patch('sys.stderr', io.StringIO()):
            fetch.main()

    def test_cli_can_assemble_all_cached_private_parts_without_token_or_urls(self):
        destination, asset = self.multipart_fixture()
        self.call_private_multipart_cli(asset, destination)
        self.assertEqual(destination.read_bytes(), b'firstsecond')

    def test_cli_cached_parts_still_require_individual_and_combined_identity(self):
        destination, asset = self.multipart_fixture()
        with self.subTest(failure='part'):
            (self.root / '.data.zip.parts/part0').write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                self.call_private_multipart_cli(asset, destination)
            self.assertFalse(destination.exists())
        (self.root / '.data.zip.parts/part0').write_bytes(b'first')
        with self.subTest(failure='combined'):
            asset['sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                self.call_private_multipart_cli(asset, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(self.root.glob('.assemble-*')), [])

    def test_cli_missing_private_part_requires_url_then_token(self):
        destination, asset = self.multipart_fixture()
        (self.root / '.data.zip.parts/part1').unlink()
        with self.assertRaises(SystemExit) as error:
            self.call_private_multipart_cli(asset, destination)
        self.assertEqual(error.exception.code, 2)
        asset['parts'][1]['url'] = 'https://github.com/asset/part1'
        with self.assertRaises(SystemExit) as error:
            self.call_private_multipart_cli(asset, destination)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(destination.exists())

    def test_multipart_download_interruption_preserves_valid_cache_for_retry(self):
        destination, asset = self.multipart_fixture()
        cache = self.root / '.data.zip.parts'
        for item in cache.iterdir():
            item.unlink()
        for part in asset['parts']:
            part['url'] = 'https://github.com/asset/' + part['filename']
        requests, read_sizes = [], []
        interrupted = [True]

        class Response(io.BytesIO):
            def read(self, size=-1):
                read_sizes.append(size)
                if self.fail:
                    raise OSError('interrupted test response')
                return super().read(size)

        class Opener:
            def open(self, request, timeout):
                requests.append(request.full_url)
                second = request.full_url.endswith('part1')
                result = Response(b'second' if second else b'first')
                result.fail = second and interrupted[0]
                return result

        with patch.object(fetch.urllib.request, 'build_opener', return_value=Opener()):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                fetch.download(asset, destination)
            self.assertEqual((cache / 'part0').read_bytes(), b'first')
            self.assertFalse((cache / 'part1').exists())
            self.assertFalse(destination.exists())
            self.assertEqual(list(cache.glob('.download-*')), [])
            interrupted[0] = False
            fetch.download(asset, destination)
        self.assertEqual(destination.read_bytes(), b'firstsecond')
        self.assertEqual([url.rsplit('/', 1)[-1] for url in requests], ['part0', 'part1', 'part1'])
        self.assertTrue(all(size == 4 * 1024**2 for size in read_sizes))


if __name__ == "__main__":
    unittest.main()
