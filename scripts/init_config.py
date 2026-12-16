"""Create a private working database from the public, credential-free seed."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reachy_claw.core.config import Config, SECRET_KEYS
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.private import create_private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['demo', 'cloud', 'local'], default='demo')
    parser.add_argument('--db', type=Path, default=ROOT / 'reachy-claw.db')
    args = parser.parse_args()
    # Never overwrite the user's keys or configuration.
    if args.db.exists():
        parser.error('database already exists; choose another --db path')
    values = {} if args.profile == 'demo' else json.loads(
        (ROOT / f'examples/{args.profile}.json').read_text())
    cfg = Config()
    for key, value in values.items():
        cfg.apply(key, value)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a concurrent invocation.
    with create_private(args.db) as output, (ROOT / 'examples/reachy-claw.example.db').open('rb') as seed:
        shutil.copyfileobj(seed, output)
    with SettingsStore(args.db) as store:
        store.set_many(values, secrets=set(SECRET_KEYS))
        # Absolute local paths work even if an MCP client starts elsewhere.
        store.set_many({'music.directory': str(ROOT / 'music'),
                        'voice.directory': str(ROOT / 'voices')})
    print(f'Created {args.profile} configuration. Credentials are empty. Configure locally in the console.')


if __name__ == '__main__':
    main()
