# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

> **Fork note (`tml89/hermes-mistral-acp`).** Two fixes on top of upstream 1.1.0:
>
> - **Thinking levels actually work.** Vibe 2.24.5 maps `low` to `reasoning_effort="none"`, which the Mistral API rejects with HTTP 400 ("not supported for this model"), and collapses `medium`/`high`/`max` to `"high"`. This fork maps them to the API's real values, so the levels differ: 818 / 1485 / 1856 reasoning characters for the same prompt at `low` / `medium` / `high`. `off` still reasons — the API has no off switch for these models.
> - **The stall watchdog is configurable.** It was a hard 35 s, which killed real turns on reasoning models ("Mistral Vibe sent no completion progress for 35 seconds"). The default is now 120 s; override with `MISTRAL_ACP_IDLE_TIMEOUT` (seconds).
> - **The model list comes from the account.** `discover_models()` and a background warm of `static_models` read Vibe's own session picker, so the picker shows what the account is actually offered instead of a hardcoded list. One process start (~2 s), no inference request.
> - **Context window, output cap and cost come from models.dev.** `get_model_context_length()`, `get_max_tokens()` and `get_usage_cost()` look the model up under Mistral's catalogue key, so compaction sizes the turn correctly (1,048,576 for `mistral-large-4` instead of Hermes' 200k default), the output cap is the model's real one, and the cost display shows a list-price estimate instead of `unknown`. The estimate is not the subscription charge.
>
> Install with `hermes plugins install tml89/hermes-mistral-acp --enable`.

## Install

Requires Hermes Agent **0.23.4 or newer**, `uv`, and **Mistral Vibe 2.24.5**. The release was tested on macOS. Install and sign in to Vibe first:

```sh
uv tool install mistral-vibe==2.24.5
vibe --setup
hermes plugins install Thorballer/hermes-mistral-acp --enable
```

Select **Mistral Vibe (ACP)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m deepseek-v4-1-flash-1017`. Model choices are Mistral Large 4, GLM 5.3, GLM 5.3 Flash, and DeepSeek V4.1 Flash, subject to Vibe's session model configuration and your Mistral account. Use the Vibe CLI to configure models not offered by its default installation; the plugin will reject an unavailable model rather than silently switch. Aliases: `large`, `glm`, `glm-flash`, and `deepseek`.

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. The process does not inherit a Hermes `MISTRAL_API_KEY`. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python shim changes behavior only inside the launched Vibe process. It uses Vibe's session override layer for model selection, disables Vibe prompt execution on this transport, and disables Vibe tools, connectors and optional telemetry in the child. Neither installed Vibe code nor its saved config is edited. If the required version is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. No silent fallback to HTTP or the stock Vibe coding loop. Text and function calls are supported; image inputs are not.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's 2026-11-23 allowance change moves usage from third-party tools onto the monthly API allowance, while keeping "the use of Mistral harnesses via ACP with third-party tools" accepted. This plugin is that shape: the agent is Mistral's own `vibe-acp`, and the ACP client is Hermes.

The one place this plugin is **not** stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral's classifier requires the Vibe agent loop to have run, that bypass is what would move usage to the API allowance. To fall back to unambiguously stock Vibe, remove `--hermes-native` from the launcher arguments in `__init__.py`. You lose structured tool calls and pay the harness's prompt overhead, but the session is then stock Vibe end to end.

Verify empirically after a billing-period reset: note the Vibe Code budget percentage and the API usage figure, run several turns, and re-check. If Vibe moved and API did not, the carve-out applies.

## Development

This provider builds on Hermes's shared `ACPClient`. Run `PYTHONPATH=/path/to/hermes-agent python3 -m unittest discover -p 'test_*.py'` and `hermes plugins validate "$PWD" --install-deps`. Compatibility with Vibe is pinned because the subprocess shim uses its Python runtime internals.
