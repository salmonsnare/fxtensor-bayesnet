# Security Policy

## Supported versions

Security fixes are applied to the latest release on PyPI and to the `main`
branch. Older 0.x releases are not patched; please upgrade.

| Version | Supported          |
| ------- | ------------------ |
| 0.11.x  | Yes                |
| < 0.11  | No                 |

## Reporting a vulnerability

Please **do not** open a public GitHub issue, pull request, or discussion for
a security problem.

Preferred channel: [GitHub Private Vulnerability Reporting](https://github.com/salmonsnare/fxtensor-bayesnet/security/advisories/new)
for this repository.

If that form is unavailable, email the maintainer at **sakesnare@gmail.com**
(the contact address in `pyproject.toml`). Use a subject line that starts with
`[security] fxtensor-bayesnet`.

Please include:

- the affected version (`fxtensor-bayesnet --version`) and Python version
- a description of the issue and its impact
- steps to reproduce, or a minimal config / script
- any suggested fix, if you have one

## What to expect

This project has a single volunteer maintainer.

| Step                         | Target                         |
| ---------------------------- | ------------------------------ |
| Acknowledge the report       | within 7 days                  |
| Initial assessment           | within 14 days                 |
| Fix or mitigation plan       | as soon as practical; typically within 30 days for a confirmed issue |
| Public disclosure            | after a fix is released, or earlier if you and the maintainer agree |

You will be told whether the report is accepted, and kept informed if the
timeline needs to slip. Please give the maintainer a chance to release a fix
before any public write-up.

## Scope notes

In scope: vulnerabilities in this package's code, packaging, or documented
CLI / API that could cause unintended code execution, path traversal, denial
of service beyond the documented size limits, or similar harm.

Out of scope: disagreements with the probabilities in a user's config. Those
values are assumptions supplied by the caller; the tool does not certify them.

Dependency issues in NumPy, matplotlib, or
[fxtensor-salmon](https://github.com/salmonsnare/fxtensor-salmon) should also
be reported upstream. A report here is still welcome so this project can pin
or document a workaround.
