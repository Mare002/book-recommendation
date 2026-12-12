import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bookrec import config
from bookrec.config import Source
from bookrec.download import fetch_source
from bookrec.ingest import IngestError


def make_zip(*names: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n in names:
            zf.writestr(n, "id\n1\n")
    return buf.getvalue()


@pytest.fixture
def server():
    """Local HTTP server: /ok.zip redirects like Kaggle does, the rest are failure cases."""
    files = {"/ok.zip": make_zip("a.csv", "b.csv", "extra.png"),
             "/partial.zip": make_zip("a.csv"), "/junk.zip": b"<html>not a zip</html>"}  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/ok.zip")
                self.end_headers()
                return
            body = files.get(self.path)
            self.send_response(200 if body else 404)
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.fixture
def source(tmp_path):
    return Source(name="t", default_path=tmp_path / "absent", files=("a.csv", "b.csv"),
                  env_var="UNUSED_VAR", kaggle_slug="owner/name")  # fmt: skip


def test_downloads_follows_redirect_and_skips_second_time(server, source, tmp_path, caplog):
    dest = tmp_path / "dl" / "t.zip"
    fetch_source(source, dest, url=f"{server}/redirect")
    assert zipfile.ZipFile(dest).namelist() == ["a.csv", "b.csv", "extra.png"]

    caplog.set_level("INFO")
    fetch_source(source, dest, url=f"{server}/missing")  # would fail if it downloaded
    assert "already exists, skipped" in caplog.text


@pytest.mark.parametrize(("path", "message"), [("/junk.zip", "not a valid zip"),
                                               ("/partial.zip", "missing ['b.csv']"),
                                               ("/missing", "HTTP 404")])  # fmt: skip
def test_bad_download_leaves_nothing_behind(server, source, tmp_path, path, message):
    dest = tmp_path / "dl" / "t.zip"
    with pytest.raises(IngestError, match=message.replace("[", r"\[").replace("]", r"\]")):
        fetch_source(source, dest, url=server + path)
    assert list(dest.parent.iterdir()) == []  # no zip and no temporary file


def test_source_path_falls_back_to_downloaded_zip(source, tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKREC_DATA_DIR", str(tmp_path / "data"))
    assert source.path == source.default_path  # nothing anywhere: report the expected folder
    source.download_path.parent.mkdir(parents=True)
    source.download_path.write_bytes(make_zip("a.csv", "b.csv"))
    assert source.path == source.download_path
    source.default_path.mkdir()
    assert source.path == source.default_path  # a local copy wins over the download


def test_kaggle_source_is_downloadable():
    assert config.KAGGLE.kaggle_slug == "arashnic/book-recommendation-dataset"
