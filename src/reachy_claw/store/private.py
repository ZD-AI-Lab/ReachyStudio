"""Owner-only files for local credentials and conversation data."""
import os
from pathlib import Path
import stat


def create_private(path: Path):
    """Create exclusively, without a window of wider access before chmod."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def prepare_database(path: Path) -> None:
    if str(path) == ":memory:":
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        create_private(path).close()
    except FileExistsError:
        pass

    # SQLite derives new sidecar permissions from the database. Tighten any
    # existing ones before recovery, without opening/closing another SQLite fd.
    for suffix in ("", "-journal", "-wal", "-shm"):
        file = path.with_name(path.name + suffix)
        try:
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError("A private database requires a regular file without links")
            if stat.S_IMODE(info.st_mode) != 0o600:
                os.chmod(file, 0o600, follow_symlinks=False)
        except FileNotFoundError:
            if not suffix:
                raise
