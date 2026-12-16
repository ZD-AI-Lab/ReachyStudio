"""Check distributable content without printing credential values."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reachy_claw.core.config import Config, SECRET_KEYS


SECRET_NAME = re.compile(
    r'(?:^|[._])(?:api_key|access_token|password|secret|credential|token|key|app_id)$', re.I)


def known_secrets(path):
    """Read only the credentials needed for an exact comparison, never report them."""
    if path is None:
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        values = {json.loads(v).encode() for k, v, flag in
                  db.execute('SELECT key, value, secret FROM settings')
                  if (flag or k in SECRET_KEYS or SECRET_NAME.search(k)) and json.loads(v)}
    if not values:
        raise ValueError('No credentials found for private comparison. Check the database path.')
    return values


def release_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-db', type=Path,
                        help='optional private DB outside this release for exact matching')
    return parser.parse_args()


def check(private_db=None):
    forbidden = known_secrets(private_db)
    errors = []
    seed = ROOT / 'examples/reachy-claw.example.db'
    c = sqlite3.connect(f'file:{seed}?mode=ro', uri=True)
    settings = {k: json.loads(v) for k, v in c.execute('select key,value from settings')}
    cfg = Config()
    if cfg.agent.keep_transcripts is not False:
        errors.append("unsafe transcript default")
    for k, v, secret in c.execute('select key,value,secret from settings'):
        value = json.loads(v)
        cfg.apply(k, value)
        if k in SECRET_KEYS and not secret:
            errors.append('missing secret flag: ' + k)
        if (secret or k in SECRET_KEYS or SECRET_NAME.search(k)) and value:
            errors.append('nonempty credential field: ' + k)
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    if c.execute('pragma freelist_count').fetchone()[0]:
        errors.append('unexpected free pages in public seed')
    if tables != {'settings', 'meta', 'music', 'voices'}:
        errors.append('unexpected seed tables')
    if c.execute('pragma integrity_check').fetchone()[0] != 'ok':
        errors.append('seed integrity')
    if settings.get('agent.keep_transcripts') is not False:
        errors.append('transcript retention is enabled')
    for table in ('music', 'voices'):
        if c.execute(f'SELECT 1 FROM {table} LIMIT 1').fetchone():
            errors.append('public seed must have an empty table: ' + table)
        folder = ROOT / table
        if not folder.is_dir() or any(
            p.name != '.gitkeep' or not p.is_file() or p.stat().st_size
            for p in folder.iterdir()
        ):
            errors.append('expected an empty directory: ' + table)
    if settings.get('voice.reference_audio') or settings.get('voice.reference_text'):
        errors.append('public seed must not contain voice references')
    c.close()
    for path in (ROOT / 'examples').glob('*.json'):
        for k, v in json.loads(path.read_text()).items():
            cfg.apply(k, v)
            if k == 'agent.keep_transcripts' and v is not False:
                errors.append('transcript retention enabled in profile')
            if (k in SECRET_KEYS or SECRET_NAME.search(k)) and v:
                errors.append('credential in profile: ' + k)
    audio = {}
    for line in (ROOT / 'examples/audio-sha256.txt').read_text().splitlines():
        digest, name = line.split('  ', 1)
        audio[name] = digest
    patterns = [re.compile(rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
                re.compile(rb'\bsk-[A-Za-z0-9_-]{20,}\b'),
                re.compile(rb'\bgh[pousr]_[A-Za-z0-9]{20,}\b'),
                re.compile(rb'\bAKIA[A-Z0-9]{16}\b')]
    patterns.extend([
        re.compile(rb'\b(?:github_pat_|hf_|xox[baprs]-|AIza)[A-Za-z0-9_-]{16,}'),
        re.compile(rb'-----BEGIN (?:DSA |ENCRYPTED )PRIVATE KEY-----'),
    ])
    ignore = {'.git', '.venv', '__pycache__', '.pytest_cache', 'build', 'dist'}
    for p in ROOT.rglob('*'):
        rel = p.relative_to(ROOT)
        if set(rel.parts) & ignore or not p.is_file():
            continue
        if p != seed and (re.search(r'\.(?:db|sqlite)(?:$|[.-])', p.name) or p.name.startswith('.env') or p.name in {'.mcp.json', 'config.yaml'}):
            errors.append('private runtime file: ' + str(rel))
        if p.is_symlink():
            errors.append('unexpected symbolic link')
            continue
        data = p.read_bytes()
        suffix = p.suffix.lower()
        if suffix == '.wav':
            if audio.pop(rel.as_posix(), None) != hashlib.sha256(data).hexdigest():
                errors.append('unreviewed audio or changed audio content')
        elif suffix in {'.mp4', '.mov', '.webm', '.m4a', '.mp3', '.flac', '.ogg',
                        '.srt', '.log', '.bak', '.pem', '.key', '.sql'}:
            errors.append('private artifact type: ' + suffix)
        if any(value in data or value in str(rel).encode() for value in forbidden):
            errors.append('private credential matched; file name withheld')
        if any(pattern.search(data) for pattern in patterns):
            errors.append('credential pattern: ' + str(rel))
    if audio:
        errors.append('missing reviewed audio')
    for error in errors:
        print('FAIL:', error)
    if not errors and forbidden:
        print('PASS: private credential comparison')
    if not errors:
        print('PASS: seed credentials, profiles, schema, media references and common secret patterns')
    return bool(errors)


if __name__ == '__main__':
    sys.exit(check(release_args().private_db))
