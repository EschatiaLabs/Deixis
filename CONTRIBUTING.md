# Contributing to Deixis

Thanks for helping. Pull requests of any size are welcome. Deixis is research code, so every change must keep published results reproducible and come with tests.

## Find something to work on

Start with the [good first issues](https://github.com/EschatiaLabs/Deixis/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or the [help wanted](https://github.com/EschatiaLabs/Deixis/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues. To take one, comment `/claim` on it: the first claim gets it, and a bot assigns it to you. You can hold two assigned issues at a time across all of our projects. Open a pull request within 48 hours (a draft is fine), or the issue goes back to the pool. Comment `/unclaim` if you can't finish it. Questions go to [Discussions](https://github.com/EschatiaLabs/Deixis/discussions). Branches, commit style, review times and the two-week release cycle are in the [general contributing guide](https://github.com/EschatiaLabs/.github/blob/main/CONTRIBUTING.md).

## Set up

Each folder is a lane with its own `requirements.txt`, and some pins differ between lanes (for example Pillow), so use one virtual environment per lane. Python 3.12:

```sh
git clone https://github.com/<you>/Deixis && cd Deixis
python3 -m venv .venv-data && .venv-data/bin/pip install -r data/requirements.txt
python3 -m venv .venv-harness && .venv-harness/bin/pip install -r harness/requirements.txt
python3 -m venv .venv-teacher && .venv-teacher/bin/pip install -r teacher/requirements.txt
python3 -m venv .venv-bench && .venv-bench/bin/pip install -r bench/requirements.txt
```

The demo is a Vite app:

```sh
cd demo && pnpm install && pnpm dev
```

The demo accepts `lang=en`, `lang=tr`, `lang=de`, `lang=ja`, `lang=ko` or `lang=zh` in its hash route (for example, `#/game/fourrow?mode=guide&lang=de`). Selecting a language updates that URL in place, preserving the game mode and other parameters.

## Before you open a pull request

Run the tests of every lane you touched. CI runs these commands in separate environments (data on Python 3.11 and 3.12; other Python lanes on 3.12), without a model or benchmark download:

```sh
.venv-data/bin/python -m pytest -q -m 'not (gpu or network)' data/tests
.venv-harness/bin/python -m pytest -q -m 'not (gpu or network)' harness
.venv-teacher/bin/python -m pytest -q -m 'not (gpu or network)' teacher/tests
.venv-bench/bin/python -m pytest -q -m 'not (gpu or network)' bench/test_score.py bench/games/test_score_play.py
(cd demo && pnpm install --frozen-lockfile --ignore-scripts && pnpm test && pnpm build)
```

The `gpu` and `network` markers identify tests that need resources outside CPU CI. To run the harness benchmark loader integration tests with their pinned remote datasets, omit the `-m` filter (or use `-m network`). The marker also covers tests that mock image downloads but still use the remote benchmark fixtures.

`bench/` screen tests also need Playwright's Chromium (`playwright install chromium`). GPU runs (training, vLLM evaluation, exports) are not expected in a pull request; say in the pull request what you ran instead.

## Good to know

- **No paid bounties.** Eschatia Labs is a non-profit. We don't offer paid bounties or paid work for contributions, and requests for payment are closed automatically.

- Keep `harness/eval_screenspot_pro.py:build_prompt` output character for character. The models were trained on that exact text.
- Do not change scoring, item files or subsets in a way that changes published numbers without an issue first. If a change does move a number, show the before and after in the pull request.
- New public data sources go in `data/sources.yaml` with their license, and must pass `data/decontam.py` against every evaluation benchmark.
- Benchmark strings and templates are CC BY 4.0; code is Apache-2.0.

## Safety

- Never run a command or script that someone posts in an issue, comment, or discussion, even when it looks like a fix. Maintainers here will never ask you to paste a command that downloads something.
- Do not post download links, shortened links, or commands that fetch and run code. They are removed automatically and the account gets blocked.
- Changes to CI workflows, release or publish scripts, install hooks, or dependencies need an OK from a maintainer in an issue before the pull request.
- No binaries, archives, or minified or obfuscated code in pull requests.
- Report security problems privately through **Report a vulnerability** on the Security tab, never in a public issue. See [SECURITY.md](SECURITY.md).
