"""A secondary provider key must never be returned verbatim by the console."""
from starlette.testclient import TestClient
from reachy_claw.core.config import Config, SECRET_KEYS
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.controller import ReachyController
from reachy_claw.store.db import SettingsStore
from reachy_claw.web.app import create_app


def test_secondary_provider_key_is_masked_even_without_secret_flag(tmp_path):
    assert 'agent.openai_api_key' in SECRET_KEYS
    with SettingsStore(tmp_path / 'test.db') as store:
        value = 'test-secondary-provider-credential'
        store.set('agent.openai_api_key', value)
        controller = ReachyController(Config(), FakeBackend())
        with TestClient(create_app(store, controller, config_only=True)) as client:
            response = client.get('/api/config')
            assert response.status_code == 200
            assert value not in response.text
            assert response.json()['settings']['agent.openai_api_key']['secret'] is True


def test_all_provider_credentials_are_masked_without_database_flags(tmp_path):
    from reachy_claw.store.settings import resolve
    fields = {k for k in Config().flatten() if k.endswith(("_key", "_token"))}
    assert fields == SECRET_KEYS
    with SettingsStore(tmp_path / 'test.db') as store:
        for key in fields:
            store.set(key, "example-credential-"+key)
        public = {row["key"]: row for row in resolve(store).public()}
        for key in fields:
            assert public[key]["secret"] and public[key]["is_set"]
            assert "example-credential-" not in public[key]["value"]
