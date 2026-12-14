#!/bin/sh
# Builds the ffmpeg program of the images from the FFmpeg source tarball $1 into the prefix $2: decoding audio only,
# under the LGPL 2.1 or later (no --enable-gpl, no --enable-version3, no --enable-nonfree; the only external libraries
# are zlib and libspeex, both under permissive licences), reading local files and pipes only (no network, no other
# protocol, no playlist demuxer).
#
# What it can read: the containers and audio codecs below. What it can write: raw 16-bit PCM (the gateway's
# output), and FLAC from the lavfi sources anullsrc and sine, which the tests and the smoke test use to make audio.
# Video streams in an upload are skipped (the gateway passes -vn), so no video decoder is built. The raw video
# demuxers h264, hevc, m4v and mpegvideo only let MPEG-PS and MPEG-TS probe a video stream as video; without them
# such a stream can be taken for MP3 audio and picked instead of the real audio stream.
set -eu
tarball=$1 prefix=$2

# Containers.
demuxers="aac ac3 aiff amr amrnb amrwb ape asf au avi caf dts dtshd eac3 flac flv g722 g723_1 g726 g726le g729 gsm
  h264 hevc ilbc m4v matroska mlp mov mp3 mpc mpc8 mpegps mpegts mpegvideo mxf ogg qcp rm tak truehd tta voc w64 wav
  wv xwma"
# Audio codecs: the common lossy and lossless ones, telephone and voice codecs, and PCM and ADPCM in WAV, AIFF and CAF.
decoders="aac aac_fixed aac_latm ac3 ac3_fixed alac als amrnb amrwb ape atrac3 atrac3p cook dca eac3 evrc flac
  g723_1 g729 gsm gsm_ms ilbc mlp mp1 mp1float mp2 mp2float mp3 mp3float mpc7 mpc8 nellymoser opus qcelp qdm2
  ra_144 ra_288 sipr tak truehd tta vorbis wavpack wmalossless wmapro wmav1 wmav2 wmavoice
  pcm_alaw pcm_mulaw pcm_f32be pcm_f32le pcm_f64be pcm_f64le pcm_s8 pcm_u8 pcm_s16be pcm_s16le pcm_s24be pcm_s24le
  pcm_s32be pcm_s32le pcm_u16be pcm_u16le pcm_u24be pcm_u24le pcm_u32be pcm_u32le pcm_s16be_planar pcm_s16le_planar
  pcm_s24le_planar pcm_s32le_planar
  adpcm_g722 adpcm_g726 adpcm_g726le adpcm_ima_qt adpcm_ima_wav adpcm_ms adpcm_swf adpcm_yamaha
  libspeex"
parsers="aac aac_latm ac3 amr cook dca flac g723_1 g729 gsm mlp mpegaudio opus sipr tak vorbis xma"
filters="aformat anull aresample atrim anullsrc sine"

list() { # <option> <names...>: --enable-<option>=a,b,c
  option=$1
  shift
  printf -- '--enable-%s=%s' "$option" "$(echo "$*" | tr -s ' \n' ',' | sed 's/^,//; s/,$//')"
}

mkdir -p /tmp/ffmpeg
tar -xJf "$tarball" -C /tmp/ffmpeg --strip-components=1
cd /tmp/ffmpeg
./configure \
  --prefix="$prefix" \
  --toolchain=hardened \
  --disable-autodetect \
  --enable-zlib \
  --enable-libspeex \
  --disable-everything \
  --disable-doc \
  --disable-debug \
  --disable-programs \
  --enable-ffmpeg \
  --disable-network \
  --disable-swscale \
  --enable-protocol=file,pipe \
  "$(list demuxer "$demuxers")" \
  "$(list decoder "$decoders")" \
  "$(list parser "$parsers")" \
  "$(list filter "$filters")" \
  --enable-indev=lavfi \
  --enable-encoder=pcm_s16le,flac \
  --enable-muxer=pcm_s16le,flac
# Refuse a configuration that is not LGPL 2.1 or later.
for option in GPL VERSION3 NONFREE; do
  grep -qx "#define CONFIG_$option 0" config.h || {
    echo "ffmpeg is configured with $option" >&2
    exit 1
  }
done
make -j"$(nproc)"
make install
cd /
rm -rf /tmp/ffmpeg
