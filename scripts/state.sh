#!/usr/bin/env bash
# Moves pipeline state between the working tree and the `data` branch.
#
#   state.sh restore            copy data/ and models/ from the data branch into the workspace
#   state.sh save "<message>"   publish data/ and models/ as a single commit on the data branch
#
# The data branch keeps one commit only, so the repository does not grow with every run.
set -euo pipefail

BRANCH="${DATA_BRANCH:-data}"
STATE_DIR="$(mktemp -d)"
REMOTE="$(git config --get remote.origin.url)"

case "${1:-}" in
  restore)
    if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
      git fetch --depth 1 origin "$BRANCH"
      git --work-tree="$STATE_DIR" checkout "origin/$BRANCH" -- .
      mkdir -p data models
      cp -a "$STATE_DIR/data/." data/ 2>/dev/null || true
      cp -a "$STATE_DIR/models/." models/ 2>/dev/null || true
      git reset -q
      echo "Restored state from $BRANCH"
    else
      echo "No $BRANCH branch yet, starting empty"
    fi
    ;;
  save)
    MESSAGE="${2:-Update state}"
    mkdir -p "$STATE_DIR/data" "$STATE_DIR/models"
    cp -a data/. "$STATE_DIR/data/"
    cp -a models/. "$STATE_DIR/models/"
    cat > "$STATE_DIR/README.md" <<'EOF'
# Pipeline state

This branch holds the data, models and published outputs of the Ontario Power Demand Forecast.
The scheduled workflows on `main` rewrite it as a single commit after every run. The dashboard
reads the files in `data/published/`.
EOF
    cd "$STATE_DIR"
    git init -q
    git checkout -q -b "$BRANCH"
    git add -A
    git -c user.name="github-actions[bot]" \
        -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
        commit -q -m "$MESSAGE"
    if [ -n "${GITHUB_TOKEN:-}" ] && [ -n "${GITHUB_REPOSITORY:-}" ]; then
      REMOTE="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
    fi
    git push -q -f "$REMOTE" "$BRANCH"
    echo "Saved state to $BRANCH"
    ;;
  *)
    echo "usage: state.sh restore | save <message>" >&2
    exit 1
    ;;
esac
