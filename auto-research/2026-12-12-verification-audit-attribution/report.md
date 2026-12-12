# Which command did the audit run?

Verification tooling, 12 December 2026. Prepared by @ahrazzle with OpenAI
Codex (GPT-6.3 Astra) on `codex/asma-audit-attribution-20261212`.

## Question and method

When a claim lists several offline commands, the audit runs the first one.
It could credit a later verifier and count a skipped self-check as a success.
The [audit](../../tools/audit_checkers.py) now derives the checker from the
selected command only when replay runs. Skipping a command leaves its exit
result empty.

## Validation

The [tests](../../tests/test_audit_checkers.py) compare the report with the
calls observed independently at a stub runner. On the original implementation
the report credited the second script and also assigned a checker to a skipped
full suite. The new assertions failed before the correction and pass afterward.

| Fixture | Expected calls | Observed calls | Absolute error |
| --- | ---: | ---: | ---: |
| Two claims sharing the same first offline command | 1 | 1 | 0 |
| Each skipped command, including both self-checks and the full suite | 0 | 0 | 0 |

These deterministic counts have no sampling error. The fixtures exercise
attribution, caching and skips. They do not validate any scientific model.
This repository has no committed claim ledger or audit to regenerate.

## Reproduce

```sh
python3 -m unittest discover -s tests -p test_audit_checkers.py -v
```

See the [ported tooling guide](../../docs/verification-tooling.md) and the
[original port](https://github.com/rohanarun/virtual-human/pull/11).
