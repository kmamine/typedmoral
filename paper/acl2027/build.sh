#!/usr/bin/env bash
# Build the paper with tectonic (the system TeX Live lacks the Times fonts the ACL style needs).
#   ./build.sh            review version (main.pdf), the one uploaded to OpenReview
#   ./build.sh check      also run aclpubcheck on a final-mode copy
# The review version has line and page numbers in the margins, which aclpubcheck reports as
# margin errors, so the format check runs on a copy built with the "final" option instead.
# The name check is disabled: it uploads the whole PDF to an external service.
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC="${TECTONIC:-$HOME/.conda/envs/typedmoral_kma/bin/tectonic}"
ACLPUBCHECK="${ACLPUBCHECK:-$HOME/.venvs/aclpubcheck/bin/aclpubcheck}"

"$TECTONIC" -X compile main.tex
echo "built main.pdf"

if [[ "${1:-}" == "check" ]]; then
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  cp -r . "$tmp/src"
  sed -i 's/\\usepackage\[review\]{acl}/\\usepackage[final]{acl}/' "$tmp/src/main.tex"
  (cd "$tmp/src" && "$TECTONIC" -X compile main.tex >/dev/null 2>&1)
  mkdir -p check
  "$ACLPUBCHECK" --paper_type long --disable_name_check -o check "$tmp/src/main.pdf"
fi
