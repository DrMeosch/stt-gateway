#!/bin/sh
# Builds the transcribe.cpp library from the source in $1 into the directory $3, for the variant $2, and copies its
# Python binding next to it:
#   $3/lib/      libtranscribe.so, the ggml libraries and the ggml backend modules: one CPU module per instruction
#                set level (ggml picks the best one the CPU runs, on x86-64 and on arm64), and for the variant cuda
#                the CUDA module for NVIDIA Maxwell GPUs (compute capability 5.0 and 5.2) with CUDA 12. Where the
#                CUDA module finds no GPU or no driver, the CPU modules run the models.
#   $3/python/   the transcribe_cpp package (ctypes, no compiled code), the binding of this same source
set -eu
src=$1 variant=$2 out=$3

if [ "$(uname -m)" = aarch64 ]; then
  # The newest arm64 CPU modules use SME, which GCC knows from version 14 on (Ubuntu 24.04's default is 13).
  export CC=gcc-14 CXX=g++-14
fi

case "$variant" in
  cuda)
    # GGML_CUDA_NO_VMM drops the link to the driver library, which the build container does not have: the module
    # loads without a driver, and then reports no GPU.
    set -- -DTRANSCRIBE_CUDA=ON -DGGML_CUDA_NO_VMM=ON "-DCMAKE_CUDA_ARCHITECTURES=50-real;52-real"
    ;;
  cpu)
    set --
    ;;
  *)
    echo "unknown variant $variant" >&2
    exit 1
    ;;
esac

cmake -S "$src" -B /tmp/build-transcribe \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$out" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DTRANSCRIBE_BUILD_SHARED=ON \
  -DTRANSCRIBE_GGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CCACHE=OFF \
  -DTRANSCRIBE_BUILD_TESTS=OFF \
  -DTRANSCRIBE_BUILD_EXAMPLES=OFF \
  -DTRANSCRIBE_BUILD_TOOLS=OFF \
  "$@"
cmake --build /tmp/build-transcribe -j"$(nproc)"
# Stripped, so that the same source gives the same files: nvcc leaves the names of its temporary files, which contain
# process ids, in the symbol table.
cmake --install /tmp/build-transcribe --strip
rm -rf /tmp/build-transcribe "$out/include" "$out/lib/cmake" "$out/lib/pkgconfig"
mkdir -p "$out/python"
cp -R "$src/bindings/python/src/transcribe_cpp" "$out/python/"
