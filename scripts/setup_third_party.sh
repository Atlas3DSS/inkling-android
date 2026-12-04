#!/usr/bin/env bash
set -euo pipefail

# Reproducibly materializes third_party/llama.cpp at pinned commit d7cb78c
# and applies patches/llama_cpp_track1_g1.patch cleanly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UPSTREAM_SRC="${1:-${LLAMA_CPP_UPSTREAM_SRC:-https://github.com/ggml-org/llama.cpp.git}}"
TARGET_DIR="$REPO_ROOT/third_party/llama.cpp"
PATCH_FILE="$REPO_ROOT/patches/llama_cpp_track1_g1.patch"
PINNED_COMMIT="d7cb78c"

if [[ -d "$TARGET_DIR/.git" ]]; then
  CURRENT_HEAD="$(git -C "$TARGET_DIR" rev-parse --short HEAD || true)"
  echo "third_party/llama.cpp already present at $CURRENT_HEAD"
  exit 0
fi

mkdir -p "$REPO_ROOT/third_party"
git clone "$UPSTREAM_SRC" "$TARGET_DIR"
git -C "$TARGET_DIR" checkout "$PINNED_COMMIT"

if [[ -f "$PATCH_FILE" ]]; then
  git -C "$TARGET_DIR" apply "$PATCH_FILE"
  echo "Applied $PATCH_FILE onto $PINNED_COMMIT"
else
  echo "Warning: patch file $PATCH_FILE not found yet"
fi
