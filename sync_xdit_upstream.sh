#!/usr/bin/env bash

set -euo pipefail

readonly UPSTREAM_URL="${XDIT_UPSTREAM_URL:-https://github.com/xdit-project/xdit.git}"
readonly MAIN_BRANCH="main"
readonly REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PUSH_TO_ORIGIN=false

usage() {
    echo "Usage: ${0##*/} [--push]"
    echo "  --push  Also push the updated main branch to origin."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --push)
            PUSH_TO_ORIGIN=true
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'." >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

cd "$REPO_ROOT"

if ! command -v git >/dev/null 2>&1; then
    echo "Error: git is not installed." >&2
    exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Error: $REPO_ROOT is not a Git worktree." >&2
    exit 1
fi

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Error: tracked files have uncommitted changes. Commit or stash them first." >&2
    exit 1
fi

if [[ "$PUSH_TO_ORIGIN" == true ]]; then
    if ! git remote get-url origin >/dev/null 2>&1; then
        echo "Error: the origin remote is not configured." >&2
        exit 1
    fi
fi

if ! git show-ref --verify --quiet "refs/heads/$MAIN_BRANCH"; then
    echo "Error: local branch '$MAIN_BRANCH' does not exist." >&2
    exit 1
fi

if git remote get-url upstream >/dev/null 2>&1; then
    git remote set-url upstream "$UPSTREAM_URL"
else
    git remote add upstream "$UPSTREAM_URL"
fi

echo "Fetching $UPSTREAM_URL ($MAIN_BRANCH)..."
git fetch --prune upstream "$MAIN_BRANCH"

echo "Switching to $MAIN_BRANCH..."
git switch "$MAIN_BRANCH"

echo "Fast-forwarding $MAIN_BRANCH to upstream/$MAIN_BRANCH..."
if ! git merge --ff-only "upstream/$MAIN_BRANCH"; then
    echo "Error: local '$MAIN_BRANCH' has diverged. Reconcile it manually before syncing." >&2
    exit 1
fi

if [[ "$PUSH_TO_ORIGIN" == true ]]; then
    echo "Pushing $MAIN_BRANCH to origin..."
    git push origin "$MAIN_BRANCH:$MAIN_BRANCH"
    echo "Sync complete: origin/$MAIN_BRANCH now matches upstream/$MAIN_BRANCH."
else
    echo "Sync complete: local $MAIN_BRANCH now matches upstream/$MAIN_BRANCH; origin was not updated."
fi
