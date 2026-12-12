"""Audit and repair sermon folder names under the storage root.

A folder's name is `<video-id>_<title-slug>`, built by storage.folder_name(). Titles on
YouTube get edited after upload, so names drift. This reports the drift and can rename
folders to match the current title. It renames only; it never deletes anything.
"""

from pathlib import Path

import storage


def report(root: Path) -> list:
    """Print one line per sermon folder: OK, DRIFT, or UNKNOWN (no readable marker)."""
    entries = []
    for folder in storage.sermon_folders(root):
        marker = storage.read_marker(folder)
        if not marker.get("id"):
            print(f"  UNKNOWN  {folder.name}  (no video.json / done.json / moments.json)")
            entries.append((folder, None, None))
            continue
        wanted = storage.folder_name(marker) if marker.get("title") else folder.name
        status = "OK   " if wanted == folder.name else "DRIFT"
        print(f"  {status}  {folder.name}" + (f"  ->  {wanted}" if status == "DRIFT" else ""))
        entries.append((folder, marker, wanted))
    return entries


def fix(root: Path, entries: list) -> int:
    """Rename drifted folders to their canonical name. Skips collisions."""
    renamed = 0
    for folder, marker, wanted in entries:
        if not marker or not wanted or wanted == folder.name:
            continue
        target = root / wanted
        if target.exists():
            print(f"  skip {folder.name}: {wanted} already exists")
            continue
        folder.rename(target)
        print(f"  renamed {folder.name} -> {wanted}")
        renamed += 1
    print(f"  {renamed} folder(s) renamed")
    return renamed
