# Contributing

## Branching model

```
main     ← released state, protected, only merged from dev via pull request
 └ dev   ← integration branch, always green
    └ feature/*   one branch per change
```

- `main` holds the published results and the baseline the regression gate protects.
- `dev` is where features land first and where CI runs the full suite.
- `feature/*` branches are short-lived and rebased on `dev` before opening a pull request.

Nothing is pushed straight to `main`.

## Workflow

```bash
git checkout dev && git pull
git checkout -b feature/short-description

# work, committing in small conventional commits
make test && make lint

git push -u origin feature/short-description
gh pr create --base dev --title "feat: short description"
```

Once CI is green, the pull request is merged into `dev`. A release is a pull request
from `dev` into `main`.

## Commit messages

Conventional commits, imperative mood, English:

```
feat: add reciprocal rank fusion
fix: pass the port through to the DAO connection
perf: rerank only the head of the candidate list
docs: explain why HotpotQA is not the primary dataset
test: cover the graded relevance convention
```

The body explains **why**, not what: the diff already shows what changed.

## Before opening a pull request

- `make test` passes
- `make lint` is clean
- `make check` reports no regression against `results/baseline.json`
- If a change moves the metrics, `make bench && make report && make baseline` is rerun
  and the updated results are part of the same pull request

## Changing the numbers

The results table in the README is generated. Never edit it by hand: run `make report`
and commit what it produces. If a change legitimately shifts a metric, update the
baseline in the same pull request and say why in the description.
