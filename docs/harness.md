# Freehand for T3

The `local/harness` branch has two installed entry points. `freehand` is the regular command line;
`freehand-t3` serves the T3 ACP profile on stdio. `freehand acp` still selects the generic server.
Install a reviewed revision with `uv tool install --python 3.11 --force "git+file://$PWD@$(git rev-parse HEAD)"`.
Use `freehand-t3 --status` to check the profile. No Python source is loaded from the user profile.
Reinstall the reviewed commit to roll back. Do not layer the former local extensions onto this build.

- Bash accepts a string or a list of independent shell commands. `max_concurrency` controls the number of
  active shells. It never infers dependencies. See [usage](usage.md#independent-shell-commands).
- `/goal` is an explicit opt-in. The task, verification and pause/resume state belong to the session;
  a local signing key in the user's Freehand profile protects stored checks. Never commit that key.
- Responses over the loopback CLIProxy gateway reuse one connection per provider, on the existing model
  allowlist only. Reuse requires an exact match of history, tools, options and outstanding calls. The
  original HTTP body remains available for fallback before output. `FREEHAND_LOCAL_WS=0` opts out.
- The T3 profile handles model/effort/priority selection, slash commands, manual skill integration, context
  and usage updates, prompt suggestions, explicit silent replies, steering and duplicate reload wrappers.
  T3's next-prompt client adapter is bundled separately as `t3/preload.cjs` and `t3/adapter.cjs`; only a
  configured T3 service loads it. It has no effect on ordinary CLI or generic ACP processes.
- A profile may keep its matching instruction template, guide files and optional cache salt as local data.
  Missing or mismatched data disables the relevant optimization. No session history, account settings, salt,
  user guides or host service configurations belong in the checkout.
- The optional local usage mirror follows new accounting events for that session, not a timer. With an
  existing, opted-in T3 integration, `python -m freehand.t3.usage` in the installed environment performs a
  one-off reconciliation. The mirror yields to a native T3 reader of Freehand sessions.

Offline regression: `uv run --extra dev pytest --suite core`. The `tests/t3` fixtures use isolated homes,
synthetic model responses and real shell commands. Never point them at a live T3 database.
