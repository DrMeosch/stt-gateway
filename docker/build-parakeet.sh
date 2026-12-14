#!/bin/sh
# Builds parakeet-server from the parakeet.cpp source in $1 into the directory $3, for the variant $2:
#   cuda  one binary for NVIDIA Maxwell GPUs (compute capability 5.0 and 5.2) with CUDA 12
#   cpu   arm64 only: two binaries (ARMv8.2 with dot product, and plain ARMv8), and a parakeet-server script that
#         starts the faster one the CPU can run
set -eu
src=$1 variant=$2 out=$3

build() { # <name> [cmake options...]
  name=$1
  shift
  cmake -S "$src" -B "/tmp/build-$name" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_CCACHE=OFF \
    -DPARAKEET_BUILD_CLI=OFF \
    -DPARAKEET_BUILD_SERVER=ON \
    -DPARAKEET_BUILD_TESTS=OFF \
    -DPARAKEET_WITH_CED=OFF \
    -DPARAKEET_WITH_VOICEDETECT=OFF \
    "$@"
  cmake --build "/tmp/build-$name" --target parakeet-server -j"$(nproc)"
  install -D -m 0755 "/tmp/build-$name/examples/server/parakeet-server" "$out/$name"
  rm -rf "/tmp/build-$name"
}

case "$variant-$(uname -m)" in
  cuda-x86_64)
    # GGML_CUDA_NO_VMM drops the link to the driver library, which the build container does not have.
    build parakeet-server -DPARAKEET_GGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON "-DCMAKE_CUDA_ARCHITECTURES=50-real;52-real"
    ;;
  cpu-aarch64)
    build parakeet-server-dotprod -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod
    build parakeet-server-armv8
    cat > "$out/parakeet-server" <<'SCRIPT'
#!/bin/sh
# The dot-product build is about twice as fast; CPUs without the instructions run the plain ARMv8 build.
if grep -qw asimddp /proc/cpuinfo; then
  exec "$(dirname "$0")/parakeet-server-dotprod" "$@"
fi
exec "$(dirname "$0")/parakeet-server-armv8" "$@"
SCRIPT
    chmod 0755 "$out/parakeet-server"
    ;;
  *)
    echo "no $variant build for $(uname -m)" >&2
    exit 1
    ;;
esac
