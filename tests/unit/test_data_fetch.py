import hashlib
import importlib.util
import stat
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
