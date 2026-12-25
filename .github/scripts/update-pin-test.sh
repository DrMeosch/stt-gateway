#!/bin/bash
# Test of update-pin.sh against a made-up deployment checkout and a stand-in for gh.
set -euo pipefail

script=$(cd "$(dirname "$0")" && pwd)/update-pin.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

# GitHub's compare/<base>...<head> gives the status of head against base: $COMPARE for the deployed build aaaaaaa,
# $PENDING_COMPARE for the proposed build ccccccc, and no answer to any other request
mkdir "$work/bin"
cat > "$work/bin/gh" <<'EOF'
#!/bin/sh
case "$1 $2" in
  "api repos/example/example/compare/aaaaaaa...bbbbbbb") echo "$COMPARE" ;;
  "api repos/example/example/compare/ccccccc...bbbbbbb") echo "$PENDING_COMPARE" ;;
  *) exit 1 ;;
esac
EOF
chmod +x "$work/bin/gh"

image=ghcr.io/drmeosch/stt-gateway
ref() { echo "$image:$1-$2@sha256:$(printf "${2:0:1}%.0s" {1..64})"; } # variant build
new_cuda=$(ref cuda bbbbbbb) new_cpu=$(ref cpu bbbbbbb)
old_cuda=$(ref cuda aaaaaaa) old_cpu=$(ref cpu aaaaaaa)
gpu=$work/repo/gpu/compose.yml
small=$work/repo/small/compose.yml
# Another image and a mention of this one, which must never change
other=$work/repo/other.yml
git init -q "$work/repo"
mkdir -p "$work/repo/gpu" "$work/repo/small"
printf '    image: ghcr.io/drmeosch/stt-gateway-other:cuda-aaaaaaa\n    # see %s\n' "$old_cuda" > "$other"
untouched=$(cat "$other")

write() { # cuda-line cpu-line
  printf 'services:\n  stt:\n    image: %s\n' "$1" > "$gpu"
  printf 'services:\n  stt:\n    image: %s\n' "$2" > "$small"
  git -C "$work/repo" add -A
}
run() { # cuda-line cpu-line compare-status [pending-ref pending-status]; prints the output, keeps the exit status
  write "$1" "$2"
  PATH=$work/bin:$PATH COMPARE=$3 PENDING_COMPARE=${5:-} GITHUB_REPOSITORY=example/example \
    "$script" "$work/repo" "$new_cuda" "$new_cpu" "${4:-}" 2>&1
}
pinned() { sed -n 's/^    image: //p' "$gpu" "$small" | tr '\n' ' '; }
quiet() { [[ $1 != *.yml* ]] || fail "the output names a file of the checkout: $1"; }

out=$(run "$old_cuda" "$old_cpu" ahead) || fail "a newer build was refused: $out"
quiet "$out"
[[ $(pinned) == "$new_cuda $new_cpu " ]] || fail "a newer build was not set: $(pinned)"
[[ $(cat "$other") == "$untouched" ]] || fail "another file changed"

for status in behind identical; do
  out=$(run "$old_cuda" "$old_cpu" "$status") || fail "$status is an error: $out"
  quiet "$out"
  [[ $(pinned) == "$old_cuda $old_cpu " ]] || fail "the reference changed although the status is $status"
done

out=$(run "$old_cuda" "$old_cpu" diverged) && fail "diverged builds were accepted"
quiet "$out"

write "$(ref cuda ccccccc)" "$(ref cpu ccccccc)"
git -C "$work/repo" -c user.name=test -c user.email=test@example.com commit -qm pending
git -C "$work/repo" tag pending

out=$(run "$old_cuda" "$old_cpu" ahead pending behind) || fail "a newer pending build is an error: $out"
quiet "$out"
[[ $(pinned) == "$old_cuda $old_cpu " ]] || fail "an older build replaces the pending one"

for status in ahead identical; do
  out=$(run "$old_cuda" "$old_cpu" ahead pending "$status") || fail "pending $status is an error: $out"
  quiet "$out"
  [[ $(pinned) == "$new_cuda $new_cpu " ]] || fail "the build was not set although the pending status is $status"
done

out=$(run "$image:cuda-aaaaaaa" "$image:cpu-aaaaaaa" ahead) || fail "lines without a digest are an error: $out"
quiet "$out"
[[ $out == *::notice::* ]] || fail "the missing first switch is not announced: $out"
[[ $(pinned) == "$image:cuda-aaaaaaa $image:cpu-aaaaaaa " ]] || fail "the first switch was made automatically"

for unexpected in "$image:latest" "$image:cpu-aaaaaaa"; do
  out=$(run "$old_cuda" "$unexpected" ahead) && fail "the line $unexpected was accepted beside a pinned one"
  quiet "$out"
  [[ $(pinned) == "$old_cuda $unexpected " ]] || fail "a line changed beside $unexpected"
done

out=$(run ghcr.io/example/a:1 ghcr.io/example/b:1 ahead) && fail "a checkout without the image was accepted"
quiet "$out"
echo "ok: update-pin.sh"
