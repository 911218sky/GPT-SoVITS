#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Upload to GoFile: try Chinese filename, fall back to ASCII if needed.

Fixed 2026-12-01: the old urllib implementation streamed the file in tiny
blocks and crawled at ~39 KB/s. This version shells out to curl (measured
11-15 MB/s to the same gofile servers) and keeps the exact same CLI and
JSON output contract. If curl is unavailable it falls back to urllib.
"""
from __future__ import annotations

import json
import mimetypes
import shutil
import ssl
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

CTX = ssl.create_default_context()


def get_server() -> str:
    with urllib.request.urlopen("https://api.gofile.io/servers", context=CTX, timeout=30) as r:
        data = json.load(r)
    return data["data"]["servers"][0]["name"]


def _result_from_api(j: dict, filename: str, server: str, file_size: int, http: int | None) -> dict:
    d = j.get("data") or {}
    name = d.get("name")
    return {
        "ok": j.get("status") == "ok" and bool(d.get("downloadPage")),
        "http": http,
        "status": j.get("status"),
        "filename_sent": filename,
        "filename_returned": name,
        "name_matches": name == filename,
        "link": d.get("downloadPage"),
        "code": d.get("code") or d.get("parentFolderCode"),
        "size": d.get("size") or file_size,
        "server": server,
        "md5": d.get("md5"),
    }


def upload_file_curl(path: Path, filename: str) -> dict:
    server = get_server()
    url = f"https://{server}.gofile.io/uploadFile"
    file_size = path.stat().st_size
    t0 = time.time()
    try:
        proc = subprocess.run(
            [
                "curl", "-s", "-S",
                "-w", "\n%{http_code}",
                "-F", f"file=@{path};filename={filename}",
                url,
            ],
            capture_output=True, text=True, timeout=3600,
        )
    except Exception as e:
        return {"ok": False, "http": None, "error": f"{type(e).__name__}: {e}",
                "filename_sent": filename, "server": server, "size": file_size}
    elapsed = max(time.time() - t0, 0.001)
    out = proc.stdout or ""
    body, _, code_s = out.rpartition("\n")
    try:
        http = int(code_s.strip())
    except ValueError:
        http = None
        body = out
    if proc.returncode != 0 or http != 200:
        return {"ok": False, "http": http,
                "error": (body or proc.stderr or "")[:800],
                "filename_sent": filename, "server": server, "size": file_size}
    try:
        j = json.loads(body)
    except json.JSONDecodeError:
        return {"ok": False, "http": http, "error": body[:800],
                "filename_sent": filename, "server": server, "size": file_size}
    res = _result_from_api(j, filename, server, file_size, http)
    res["speed_Bps"] = round(file_size / elapsed)
    return res


def upload_file_urllib(path: Path, filename: str) -> dict:
    """Original implementation, kept only as a no-curl fallback (slow)."""
    server = get_server()
    url = f"https://{server}.gofile.io/uploadFile"
    boundary = "----Boundary" + uuid.uuid4().hex
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    disposition = (
        f'Content-Disposition: form-data; name="file"; '
        f'filename="{filename}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )
    header = (
        f"--{boundary}\r\n{disposition}\r\n"
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8")
    footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    file_size = path.stat().st_size

    class Body:
        def __init__(self) -> None:
            self._f = path.open("rb")
            self._parts = [header, None, footer]
            self._idx = 0
            self._buf = b""

        def read(self, n: int = -1) -> bytes:
            if n == 0:
                return b""
            out = bytearray()
            while n < 0 or len(out) < n:
                need = n if n < 0 else n - len(out)
                if self._buf:
                    take = self._buf if n < 0 else self._buf[:need]
                    out.extend(take)
                    self._buf = self._buf[len(take):]
                    if n >= 0 and len(out) >= n:
                        break
                    continue
                if self._idx >= len(self._parts):
                    break
                part = self._parts[self._idx]
                if part is None:
                    chunk = self._f.read(1024 * 1024 if n < 0 else need)
                    if chunk:
                        out.extend(chunk)
                        if n >= 0 and len(out) >= n:
                            break
                    else:
                        self._f.close()
                        self._idx += 1
                else:
                    self._buf = part
                    self._idx += 1
            return bytes(out)

        def __len__(self) -> int:
            return len(header) + file_size + len(footer)

    body = Body()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req.add_header("Content-Length", str(len(body)))
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=3600) as resp:
            raw = resp.read().decode("utf-8", "replace")
            http = resp.status
    except urllib.error.HTTPError as e:
        return {"ok": False, "http": e.code,
                "error": e.read().decode("utf-8", "replace")[:800],
                "filename_sent": filename, "server": server, "size": file_size}
    except Exception as e:
        return {"ok": False, "http": None, "error": f"{type(e).__name__}: {e}",
                "filename_sent": filename, "server": server, "size": file_size}
    try:
        j = json.loads(raw)
    except json.JSONDecodeError:
        return {"ok": False, "http": http, "error": raw[:800],
                "filename_sent": filename, "server": server, "size": file_size}
    return _result_from_api(j, filename, server, file_size, http)


def upload_file(path: Path, filename: str) -> dict:
    if shutil.which("curl"):
        return upload_file_curl(path, filename)
    return upload_file_urllib(path, filename)


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: gofile_upload_cn_fallback.py <path> <cn_name> [ascii_name]", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    cn_name = sys.argv[2]
    ascii_name = sys.argv[3] if len(sys.argv) > 3 else "class_nightmare_game_137_realman.mp3"
    if not path.is_file():
        print(json.dumps({"ok": False, "error": f"missing file: {path}"}, ensure_ascii=False))
        return 1

    attempts = []
    result = upload_file(path, cn_name)
    attempts.append(result)
    used = cn_name
    final = result
    if not result.get("ok") or not result.get("name_matches"):
        fb = upload_file(path, ascii_name)
        attempts.append(fb)
        used = ascii_name
        final = fb

    out = {
        "success": bool(final.get("ok")),
        "link": final.get("link"),
        "filename_used": final.get("filename_returned") or used,
        "filename_requested": used,
        "chinese_attempt_ok": bool(attempts[0].get("ok") and attempts[0].get("name_matches")),
        "size_bytes": final.get("size") or path.stat().st_size,
        "attempts": attempts,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
