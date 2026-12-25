#!/bin/bash
# Sets the image references the deployment repository pins: usage update-pin.sh <checkout> <cuda> <cpu> [<pending>]
# <cuda> and <cpu> are ghcr.io/drmeosch/stt-gateway:<variant>-<short commit>@sha256:<digest> of one build of this
# repository, <pending> the commit of a still open pull request that proposes a build. Edits only the image lines that
# pin a build of this repository and leaves them uncommitted; no change means there is nothing to propose. The logs of
# this repository are public and the deployment repository is not: never print a file name or a line of the checkout.
# Needs GITHUB_REPOSITORY and GH_TOKEN to compare commits.
set -euo pipefail

usage='usage: update-pin.sh <checkout> <cuda> <cpu> [<pending>]'
checkout=${1:?$usage}
cuda=${2:?$usage}
cpu=${3:?$usage}
pending=${4:-}
fail() { echo "::error::$*"; exit 1; }

image='ghcr\.io/drmeosch/stt-gateway'
line="^ *image: $image"
unpinned="$line:(cuda|cpu)-[0-9a-f]{7}$"
pinned="$line:(cuda|cpu)-[0-9a-f]{7}@sha256:[0-9a-f]{64}$"

[[ $cuda =~ ^$image:cuda-([0-9a-f]{7})@sha256:[0-9a-f]{64}$ ]] || fail "$cuda is not a pinned cuda reference"
tag=${BASH_REMATCH[1]}
[[ $cpu =~ ^$image:cpu-$tag@sha256:[0-9a-f]{64}$ ]] || fail "$cpu is not a pinned cpu reference of build $tag"

lines=$(git -C "$checkout" grep -hE "${line}[:@]" -- '*.yml' '*.yaml') || fail "no image line to update"
# Until a person has made the first switch, every line names a build by its tag alone. Anything else is a surprise.
if ! grep -qvE "$unpinned" <<< "$lines"; then
  echo "::notice::the deployment does not pin this image by digest yet, nothing to update"
  exit 0
fi
! grep -qvE "$pinned" <<< "$lines" || fail "an image line does not pin a build by its digest"
found=$(git -C "$checkout" grep -lE "$pinned" -- '*.yml' '*.yaml')
mapfile -t files <<< "$found"
cd "$checkout"

# Running an old workflow run again must not move the deployment or the open pull request back
builds() { sed -nE "\\#$pinned#s#.*-([0-9a-f]{7})@.*#\\1#p" "$@" | sort -u; }
stop_if() { # statuses of $tag against a pinned build (read from stdin) that leave nothing to do
  while read -r current; do
    status=$(gh api "repos/$GITHUB_REPOSITORY/compare/$current...$tag" --jq .status)
    [[ $status =~ ^(ahead|identical|behind)$ ]] || fail "cannot order the builds $current and $tag: $status"
    if [[ $status =~ ^($1)$ ]]; then
      echo "::notice::build $current is already pinned or proposed, $tag is $status"
      exit 0
    fi
  done
}
stop_if 'identical|behind' < <(builds -- "${files[@]}")
if [[ -n $pending ]]; then
  proposed=$(git grep -hE "$pinned" "$pending" -- '*.yml' '*.yaml') || fail "the open pull request pins no build"
  # The same build goes on: an earlier run may have failed before it switched auto-merge on
  stop_if behind < <(builds <<< "$proposed")
fi

for reference in "$cuda" "$cpu"; do
  variant=${reference#*:}
  variant=${variant%%-*}
  sed -i -E "\\#$line:$variant-#s#ghcr\\.io/.*#$reference#" -- "${files[@]}"
done
