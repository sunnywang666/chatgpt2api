"""Losslessly compress a page of existing private listing inputs.

Run with python -m scripts.compact_listing_inputs from the deployed pool, only
after its rollback image also reads gzip. Dry run by default. No task service is
started. SQLite is read-only. The answered modes replace matching pictures
only after a saved reply and require a rollback version that reads listing_step.
"""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import uuid
import zlib

from services import listing_program as program
from services.receipt_inputs import text_request_hash
from services.task_store import LISTING_STREAM_LIMIT, TaskStore, _picture_chars


def _require(condition):
    if not condition:
        raise ValueError("listing input changed or is not a verified private file")


def _selection(db, kind, after, count):
    if kind in ("answered-text", "answered-image"):
        if kind == "answered-text":
            sql = """SELECT rowid, 'text', owner, id FROM requests WHERE rowid>?
                     AND json_extract(receipt,'$._source')='internal:listing'
                     AND json_extract(receipt,'$.status')='succeeded'
                     AND json_type(receipt,'$._product_work')='object' ORDER BY rowid LIMIT ?"""
        else:
            sql = """SELECT rowid, 'image', json_extract(receipt,'$.owner_id'), json_extract(receipt,'$.id')
                     FROM image_requests WHERE rowid>? AND json_extract(receipt,'$._source')='internal:listing'
                     AND json_extract(receipt,'$.status')='success'
                     AND json_type(receipt,'$._product_work')='object' ORDER BY rowid LIMIT ?"""
        return db.execute(sql, (after, count)).fetchall()
    if kind == "plan":
        sql = """SELECT rowid, name, json_extract(value,'$.input'), json_extract(value,'$.digest'),
                        json_extract(value,'$.owner'), json_extract(value,'$.id'), json_extract(value,'$.ref')
                 FROM task_runtime WHERE rowid>? AND name GLOB 'listing_program:*' ORDER BY rowid LIMIT ?"""
    else:
        _require(kind == "text")
        sql = """SELECT rowid, id, json_extract(receipt,'$._input_ref'), request_hash, owner,
                        json_extract(receipt,'$.request_id'), json_extract(receipt,'$._product_work.product_ref')
                 FROM requests WHERE rowid>? AND json_extract(receipt,'$._source')='internal:listing'
                 AND json_type(receipt,'$._product_work')='object' ORDER BY rowid LIMIT ?"""
    return db.execute(sql, (after, count)).fetchall()


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            st.st_mode, st.st_uid, st.st_gid, st.st_nlink)


def _verified(store, kind, row):
    _, key, name, digest, owner, rid, ref = row
    body = store.load_input(name)
    _require(type(body) is dict and owner and ref and rid)
    if kind == "plan":
        _require(key == program._PROGRAM + program._name(owner, ref)
                 and body.get("program_id") == rid and body.get("product_ref") == ref
                 and program._digest(body) == digest)
    else:
        _require(key == rid == body.get("client_request_id")
                 and (body.get("product_work") or {}).get("product_ref") == ref
                 and text_request_hash(body) == digest)
    return _picture_chars(body) >= 256 * 1024


def _compare(stream, encoded):
    stream.seek(0)
    encoded.seek(0)
    with gzip.GzipFile(fileobj=encoded, mode="rb") as restored:
        while chunk := stream.read(1024 * 1024):
            _require(restored.read(len(chunk)) == chunk)
        _require(not restored.read(1))


def _publish(db, store, kind, row, folder, before, temp, staged):
    # Use the same nonblocking directory lock as the original-intake review.
    # All compression, fsync and byte comparison are outside this section.
    db.execute("BEGIN")
    try:
        _require(_selection(db, kind, row[0] - 1, 1) == [row])
        with store.input_directory(review=True) as locked:
            _require(os.path.samestat(os.fstat(folder), os.fstat(locked)))
            _require(_identity(os.stat(row[2], dir_fd=locked, follow_symlinks=False)) == _identity(before))
            _require(_identity(os.stat(temp, dir_fd=locked, follow_symlinks=False)) == _identity(staged))
            os.replace(temp, row[2], src_dir_fd=locked, dst_dir_fd=locked)
    finally:
        db.rollback()
    os.fsync(folder)


def _one(db, store, kind, row, folder, apply):
    name = row[2]
    if not name:
        return "no_file", 0
    _require(type(name) is str and re.fullmatch(r"[a-f0-9]{32}\.json", name))
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as source:
        before = os.fstat(source.fileno())
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
                 and before.st_uid == os.getuid() and stat.S_IMODE(before.st_mode) == 0o600)
        if before.st_size < 256 * 1024 or before.st_size > LISTING_STREAM_LIMIT:
            return "size", 0
        if source.peek(2)[:2] == b"\x1f\x8b":
            return "compressed", 0
        if not _verified(store, kind, row):
            return "no_picture", 0
        temporary = "." + uuid.uuid4().hex + ".partial"
        created = None
        try:
            if apply:
                free = os.fstatvfs(folder)
                _require(free.f_bavail * free.f_frsize > before.st_size * 2)
                fd = os.open(temporary, os.O_RDWR | os.O_NOFOLLOW | os.O_EXCL | os.O_CREAT,
                             0o600, dir_fd=folder)
                created = os.fstat(fd)
            compressor = zlib.compressobj(1, zlib.DEFLATED, 31, 8, zlib.Z_HUFFMAN_ONLY)
            remaining = before.st_size
            with (os.fdopen(fd, "w+b") if apply else nullcontext()) as out:
                while True:
                    block = source.read(1024 * 1024)
                    part = compressor.compress(block) if block else compressor.flush()
                    remaining -= len(part)
                    if apply:
                        out.write(part)
                    if not block:
                        break
                _require(_identity(before) == _identity(os.fstat(source.fileno())))
                if remaining <= 0:
                    return "no_reduction", 0
                if not apply:
                    return "eligible", remaining
                out.flush()
                _compare(source, out)
                os.utime(fd, ns=(before.st_atime_ns, before.st_mtime_ns))
                os.fsync(fd)
                staged = os.fstat(fd)
                _require((staged.st_uid, staged.st_gid, staged.st_mode, staged.st_nlink)
                         == (before.st_uid, before.st_gid, before.st_mode, 1))
                _require(staged.st_size == before.st_size - remaining)
                _publish(db, store, kind, row, folder, before, temporary, staged)
                created = None
            _require(os.path.samestat(staged, os.stat(name, dir_fd=folder, follow_symlinks=False)))
            _require(_verified(store, kind, row))
            return "compacted", remaining
        finally:
            if created is not None:
                try:
                    if os.path.samestat(created, os.stat(temporary, dir_fd=folder, follow_symlinks=False)):
                        os.unlink(temporary, dir_fd=folder)
                except FileNotFoundError:
                    pass


def compact(path, *, kind, after=0, count=16, apply=False):
    _require(type(after) is int and after >= 0 and type(count) is int and 1 <= count <= 256)
    _require(type(apply) is bool)
    store = TaskStore(Path(path))
    _require(store.path.is_file() and not store.path.is_symlink())
    uri = store.path.absolute().as_uri() + "?mode=ro"
    result = Counter()
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
        db.execute("PRAGMA query_only=ON")
        rows = _selection(db, kind, after, count)
        if not rows:
            return dict(apply=apply, kind=kind, inspected=0, through=after, end=True)
        folder = os.open(store.input_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for row in rows:
                if kind in ("answered-text", "answered-image"):
                    from services.listing_media import share
                    action, difference = share(store, db, row[1:], folder, apply=apply)
                else:
                    action, difference = _one(db, store, kind, row, folder, apply)
                result[action] += 1
                result["file_bytes_saved" if apply else "possible_bytes"] += difference
        finally:
            os.close(folder)
    return dict(result, apply=apply, kind=kind, inspected=len(rows),
                through=rows[-1][0] if rows else after, end=len(rows) < count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--kind", required=True, choices=["plan", "text", "answered-text", "answered-image"])
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--apply", action="store_true")
    os.nice(10)
    try:
        print(json.dumps(compact(**vars(parser.parse_args()))))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, zlib.error, EOFError):
        print(json.dumps({"error": "input not verified or storage busy; inspect the page before resuming"}))
        raise SystemExit(1)
