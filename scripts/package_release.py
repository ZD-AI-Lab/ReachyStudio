"""Package reviewed Git files only, and verify the ZIP before replacing a previous release."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from check_release import ROOT, check, known_secrets, release_args


def package():
    args = release_args()
    if check(args.private_db):
        raise SystemExit(1)
    forbidden = known_secrets(args.private_db)
    files = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--stage", "-z"]
    ).decode().split("\0")
    release_name = "ReachyStudio"
    output = ROOT.parent / (release_name + ".zip")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        candidate = Path(tmp) / output.name
        with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED) as archive:
            for entry in filter(None, files):
                meta, name = entry.split("\t", 1)
                mode, oid, stage = meta.split()
                path = ROOT / name
                if (mode not in ("100644", "100755") or stage != "0" or path.is_symlink()
                        or not path.is_file() or not path.resolve().is_relative_to(ROOT)
                        or set(path.relative_to(ROOT).parts) & {
                            ".git", ".venv", "__pycache__", ".pytest_cache", "build", "dist", "results"}):
                    raise SystemExit("Unexpected index entry. Review staged paths.")
                # Never silently substitute unchecked edits for staged content or vice versa.
                data = subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob", oid])
                if data != path.read_bytes():
                    raise SystemExit("Working tree differs from index. Review edits before packaging.")
                archive.writestr(release_name + "/" + name, data)
        with zipfile.ZipFile(candidate) as archive:
            if release_name + "/examples/reachy-claw.example.db" not in archive.namelist():
                raise SystemExit("Missing public seed")
            for entry in archive.infolist():
                data = archive.read(entry)
                if any(secret in data or secret in entry.filename.encode() for secret in forbidden):
                    raise SystemExit("Private credential detected. ZIP rejected.")
        candidate.replace(output)
    print("Packaged verified release files:", output)


if __name__ == "__main__":
    package()
