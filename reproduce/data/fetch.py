"""Download a registered data asset and optionally extract it after verification."""
import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        if urllib.parse.urlsplit(url).scheme != "https":
            raise ValueError("Refusing a non-HTTPS redirect")
        redirected = super().redirect_request(request, response, code, message, headers, url)
        if urllib.parse.urlsplit(request.full_url).hostname != urllib.parse.urlsplit(url).hostname:
            redirected.remove_header("Authorization")
        return redirected


def verify(path, asset):
    if path.stat().st_size != asset["bytes"]:
        raise ValueError("Asset size differs from the registered value")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != asset["sha256"]:
        raise ValueError("Asset SHA-256 differs from the registered value")


def download(asset, destination, token=None):
    destination = Path(destination)
    if destination.exists():
        verify(destination, asset)
        return destination
    url = asset["api_url"] if token else asset["url"]
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ValueError("Asset URLs must use HTTPS without embedded credentials")
    headers = {"Accept": "application/octet-stream", "User-Agent": "ChronoRegNet-data"}
    if token:
        if parsed.hostname != "api.github.com":
            raise ValueError("GitHub credentials may only be sent to api.github.com")
        headers["Authorization"] = "Bearer " + token
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".download-", dir=destination.parent)
    temporary = Path(name)
    try:
        request = urllib.request.Request(url, headers=headers)
        with os.fdopen(descriptor, "wb") as output:
            with urllib.request.build_opener(HTTPSRedirect()).open(request, timeout=60) as response:
                count = 0
                for block in iter(lambda: response.read(4 * 1024**2), b""):
                    count += len(block)
                    if count > asset["bytes"]:
                        raise ValueError("Download exceeds the registered asset size")
                    output.write(block)
        verify(temporary, asset)
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def extract(archive, destination, max_bytes):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as stream:
        members = stream.infolist()
        names = set()
        total = 0
        for member in members:
            path = PurePosixPath(member.filename)
            key = str(path).casefold()
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename or ":" in member.filename or key in names:
                raise ValueError("Unsafe or duplicate archive member")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Symbolic links are not supported in data archives")
            names.add(key)
            total += member.file_size
        if total > max_bytes:
            raise ValueError("Archive exceeds its registered unpacked size")
        with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as name:
            temporary = Path(name).resolve()
            if not temporary.is_relative_to(destination.parent):
                raise ValueError("Temporary directory is outside the destination parent")
            for member in members:
                target = temporary / member.filename
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with stream.open(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, length=1024**2)
            if destination.exists():
                raise FileExistsError(destination)
            temporary.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extract-to", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("assets.json"))
    args = parser.parse_args()
    assets = json.loads(args.manifest.read_text(encoding="utf-8"))["assets"]
    asset = next((item for item in assets if item["id"] == args.asset), None)
    if asset is None:
        parser.error("Unknown asset identifier")
    if not asset.get("url") and not args.output.is_file():
        parser.error("This asset is prepared but not yet uploaded; obtain the registered archive before using --output")
    if asset["access_status"] == "private_repository_authorization_required" and not os.environ.get("GH_TOKEN") and not args.output.exists():
        parser.error("This private asset requires GH_TOKEN from an account with repository access")
    path = download(asset, args.output, os.environ.get("GH_TOKEN"))
    if args.extract_to:
        extract(path, args.extract_to, asset["unpacked_bytes"])
    print("ASSET_IDENTITY_PASS")


if __name__ == "__main__":
    main()
