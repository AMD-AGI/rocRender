# Contributing to rocRender

Thanks for your interest in contributing to rocRender! This document explains how to file issues, propose changes, and get a pull request through review.

If you're reporting a security vulnerability, please **do not** open a public issue or pull request. Follow the process in [`SECURITY.md`](./SECURITY.md) instead.

## Code of Conduct

By participating in this project, you agree to behave respectfully and professionally toward other contributors. Harassment, personal attacks, and discriminatory language will not be tolerated.

## Ways to Contribute

- **Bug reports:** open a [GitHub issue](https://github.com/AMD-AGI/rocRender/issues) with reproduction steps, the affected commit, your environment (GPU, ROCm version, application and its version), and the actual versus expected output.
- **Feature requests:** open an issue describing the use case and the proposed change. For larger changes, please discuss the design before sending a pull request.
- **Code and documentation:** bug fixes, new API coverage, performance work, and documentation improvements are welcome.

rocRender is a fork of [Mesa](https://mesa3d.org). Fixes to Mesa code that are not specific to the Instinct backend should go to [upstream Mesa](https://docs.mesa3d.org/submittingpatches.html) first.

## Development Setup

See the "Build and install" section of [`README.md`](./README.md) for build instructions and [`docs/drivers/instinct.rst`](./docs/drivers/instinct.rst) for driver details and current limitations.

## Pull Request Workflow

1. Fork the repository and create a feature branch from `main`.
2. Make your changes in small, focused commits.
3. Build and run the tests locally:
   ```sh
   meson test -C build-instinct
   ```
   GPU rendering regressions can be checked with the harness described in [`src/instinct/ci/README.rst`](./src/instinct/ci/README.rst).
4. Open a pull request against `main` describing what the change does, why, and how you tested it.
5. Address review feedback by pushing additional commits to the same branch.

### Review Requirements

- Every pull request needs approval from at least one code owner listed in [`.github/CODEOWNERS`](./.github/CODEOWNERS).
- All required CI checks must pass.
- Direct pushes to `main` are not permitted.

## Code Style

Follow Mesa's conventions, which are configured in [`.clang-format`](./.clang-format) and [`.editorconfig`](./.editorconfig). See Mesa's [coding style guide](https://docs.mesa3d.org/codingstyle.html) for details.

## Commit Messages

Use Mesa's style: prefix the subject with the affected component, and explain what changed and why in the body.

```
instinct: skip the empty-viewport draw instead of rejecting it

Explain the motivation and anything a reviewer should know.
```

## License

rocRender is licensed under the MIT License (see [`LICENSE`](./LICENSE)). New source files should start with a copyright line and an `SPDX-License-Identifier: MIT` tag.

## Questions

If you're unsure about anything, open a draft issue or reach out to the code owners listed in [`.github/CODEOWNERS`](./.github/CODEOWNERS).
