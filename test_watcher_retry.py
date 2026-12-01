"""A failed file is rescanned only after it changes on disk. No watchdog needed."""
import os, sys, tempfile, threading, time
from unittest.mock import MagicMock

for m in ("watchdog", "watchdog.observers", "watchdog.events"):
    sys.modules.setdefault(m, MagicMock())
sys.modules["watchdog.events"].FileSystemEventHandler = object
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.watcher import OptimizedFolderWatcher


def test_failed_file_retried_only_when_changed():
    d = tempfile.mkdtemp()
    f = os.path.join(d, "IMG_1.JPG")
    open(f, "wb").write(b"\xff\xd8partial")

    w = OptimizedFolderWatcher.__new__(OptimizedFolderWatcher)
    w.folder_path, w.lock = d, threading.Lock()
    w.image_extensions = [".jpg"]
    w.processed_files, w.pending_files, w.failed_files, w.failed_mtime = set(), set(), set(), {}
    w._handle_new_file = MagicMock()

    with w.lock:
        w._mark_failed(f)
    w._scan_for_new_files()
    assert not w._handle_new_file.called  # unchanged: stays skipped

    open(f, "ab").write(b"more\xff\xd9")
    os.utime(f, (time.time() + 5, time.time() + 5))
    w._scan_for_new_files()
    w._handle_new_file.assert_called_once()  # grew: retried


if __name__ == "__main__":
    test_failed_file_retried_only_when_changed(); print("OK")
