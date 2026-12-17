"""A structured Hermes model provider over Mistral Vibe's local ACP process."""
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import sys
import threading

from agent.acp_client import ACPClient
from providers import register_provider
from providers.base import ProviderProfile


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f'{__name__}.{name}', Path(__file__).with_name(f'{name}.py'))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Mistral ACP component: {name}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # This plugin's own namespace only.
    spec.loader.exec_module(module)
    return module


class VibeTransport(ACPClient):
    default_command = str(Path(__file__).with_name('vibe-acp-local').resolve())
    default_args = ('--hermes-native',)
    marker_base_url = 'process://mistral-vibe-native'
    placeholder_model = 'mistral-acp'
    label = 'Mistral Vibe ACP'
    missing_command_hint = 'Install the supported Vibe version: uv tool install mistral-vibe==2.24.5.'
    auth_required_hint = 'Sign in using the Mistral Vibe CLI: vibe --setup.'

    def _spawn(self):
        process = super()._spawn()
        if (stream := _STREAM.get()) is not None:
            stream.attach(process.terminate)
        return process

    @staticmethod
    def _model_option(result):
        return next((item for item in (result or {}).get('configOptions', [])
                     if isinstance(item, dict) and 'model' in (item.get('id'), item.get('category'))), {})

    def _select_requested_model(self, session, request, requested):
        if not requested:
            return
        option = self._model_option(session)
        offered = {item.get('value') for item in option.get('options', [])
                   if isinstance(item, dict) and not self.model_entry_disabled(item)}
        if requested not in offered:
            raise RuntimeError(f'Vibe does not offer {requested!r} in this session. Check your Vibe model configuration.')
        if option.get('currentValue') != requested:
            selection = request('session/set_config_option', {
                'sessionId': session['sessionId'], 'configId': option.get('id') or 'model', 'value': requested,
            })
            if self._model_option(selection).get('currentValue') != requested:
                raise RuntimeError(f'Vibe did not confirm model {requested!r}')


_STREAM = ContextVar('mistral_acp_stream', default=None)
_native = _load_sibling('native_provider')
_client = _native.client_class(VibeTransport, _STREAM, _load_sibling('live_stream'), _load_sibling('warm_session'))


_CATALOG: dict = {}
_CATALOG_LOADED = False


def _models_dev_entry(model):
    """models.dev record for a Vibe model id, looked up under Mistral's provider key.

    Vibe's own model ids are Mistral's, so the catalogue entry is the same one
    the direct API would use. Loaded once per process; a cold cache falls back
    to one network fetch.
    """
    global _CATALOG, _CATALOG_LOADED
    if not _CATALOG_LOADED:
        _CATALOG_LOADED = True
        try:
            from agent.models_dev import fetch_models_dev
            _CATALOG = fetch_models_dev(allow_network=False) or {}
            if not _CATALOG:
                _CATALOG = fetch_models_dev(allow_network=True) or {}
        except Exception:
            _CATALOG = {}
    return ((_CATALOG.get('mistral') or {}).get('models') or {}).get(model) or {}


def _live_models(timeout=20.0):
    """Ask a short-lived ACP session which models this account is offered.

    Vibe's session/new carries the account's model picker in its configOptions;
    reading it costs one process start and no inference request.
    """
    client = _client(acp_cwd=str(Path.cwd()))
    try:
        with client._session(timeout, allow_file_requests=False) as (session, _request):
            option = VibeTransport._model_option(session)
            return tuple(
                item['value'] for item in option.get('options', [])
                if isinstance(item, dict) and item.get('value') and not client.model_entry_disabled(item)
            )
    finally:
        client.close()


class MistralACPProfile(ProviderProfile):
    def create_client(self, **kwargs):
        # Always use this package's scoped launcher, not an inherited launcher
        # path or argv from a prior plugin revision or CLI installation.
        for key in ('command', 'args', 'acp_command', 'acp_args', 'cwd'):
            kwargs.pop(key, None)
        return _client(**kwargs)

    def discover_models(self, **kwargs):
        """The account's live model picker, read from a short ACP session."""
        try:
            ids = _live_models()
        except Exception:
            return None
        return [{'id': model_id, 'label': model_id, 'note': ''} for model_id in ids] or None

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        """Live catalog for the picker path.

        ``_profile_live_catalog`` calls ``fetch_models`` (not ``discover_models``) for
        ``auth_type="external_process"``; the base implementation would probe
        ``process://mistral-vibe-native/models`` and always fail, leaving the picker on
        ``fallback_models``. Delegate to the ACP session probe instead.
        """
        try:
            ids = _live_models(timeout=max(float(timeout or 0), 20.0))
        except Exception:
            return None
        return list(ids) or None

    def get_model_context_length(self, model):
        """Context window from models.dev, so compaction sizes the turn correctly."""
        limit = _models_dev_entry(model).get('limit') or {}
        context = limit.get('context')
        return context if isinstance(context, int) and context > 0 else None

    def get_max_tokens(self, model):
        """Output cap from models.dev instead of the generic default."""
        limit = _models_dev_entry(model).get('limit') or {}
        output = limit.get('output')
        return output if isinstance(output, int) and output > 0 else self.default_max_tokens

    def implicit_max_output_tokens(self, *, model=None, base_url=''):
        return self.get_max_tokens(model)

    def get_usage_cost(self, model, usage):
        """List-price estimate from models.dev — not the subscription charge."""
        cost = _models_dev_entry(model).get('cost') or {}
        if not cost:
            return None
        from decimal import Decimal

        from agent.usage_pricing import CostResult
        amount = (
            Decimal(getattr(usage, 'input_tokens', 0) or 0) * Decimal(str(cost.get('input') or 0))
            + Decimal(getattr(usage, 'output_tokens', 0) or 0) * Decimal(str(cost.get('output') or 0))
            + Decimal(getattr(usage, 'cache_read_tokens', 0) or 0) * Decimal(str(cost.get('cache_read') or 0))
        ) / Decimal(1_000_000)
        return CostResult(amount_usd=amount, status='estimated', source='official_docs_snapshot',
                          label='models.dev', pricing_version='models.dev')


_profile = MistralACPProfile(
    name='mistral-acp',
    aliases=('vibe-acp', 'mistral-vibe-acp', 'mistral-acp-native'),
    api_mode='chat_completions',
    display_name='Mistral Vibe (ACP)',
    description='Local Vibe ACP with structured Hermes-owned tools and live streaming',
    signup_url='https://console.mistral.ai/',
    env_vars=(),
    base_url=_client.marker_base_url,
    auth_type='external_process',
    process_command=_client.default_command,
    process_args=_client.default_args,
    login_args=('--setup',),
    supports_health_check=False,
    supports_vision=True,
    supports_streaming=True,
    fallback_models=('mistral-large-4', 'zai-glm-5-3', 'zai-glm-5-3-flash', 'deepseek-v4-1-flash-1017'),
    model_aliases={'large': 'mistral-large-4', 'glm': 'zai-glm-5-3',
                   'glm-flash': 'zai-glm-5-3-flash', 'deepseek': 'deepseek-v4-1-flash-1017',
                   'ds': 'deepseek-v4-1-flash-1017'},
)
register_provider(_profile)


def _warm_static_models():
    """Fill static_models in the background so the picker lists the account's models.

    The picker reads static_models (else fallback_models) without waiting, so a
    cold start still shows the curated list and the live one replaces it once
    the probe returns.
    """
    try:
        ids = _live_models()
    except Exception:
        return
    if ids:
        _profile.static_models = ids


threading.Thread(target=_warm_static_models, daemon=True, name='mistral-acp-models').start()
