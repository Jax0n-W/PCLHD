#!/usr/bin/env bash
# Populate the pinned Hugging Face snapshots without changing the baseline.
set -eo pipefail
if [[ -r /etc/network_turbo ]]; then
    source /etc/network_turbo
fi
set -u
root="${1:-/root/autodl-tmp/wjj/fm-probe-runtime/models}"
export HF_ENDPOINT=https://hf-mirror.com

download() {
    local model="$1" revision="$2" directory asset
    shift 2
    directory="$root/${model##*/}"
    mkdir -p "$directory"
    curl -fLsS --connect-timeout 12 --retry 2 --max-time 45 \
        "$HF_ENDPOINT/api/models/$model/revision/$revision?blobs=true" -o "$directory/hub.json.partial"
    mv "$directory/hub.json.partial" "$directory/hub.json"
    for asset in "$@"; do
        if [[ ! -s "$directory/$asset" ]]; then
            printf 'Downloading %s/%s\n' "$model" "$asset"
            curl -fLsS --connect-timeout 12 --retry 2 --max-time 900 \
                "$HF_ENDPOINT/$model/resolve/$revision/$asset" -o "$directory/$asset.partial"
            mv "$directory/$asset.partial" "$directory/$asset"
        fi
    done
}

download openai/clip-vit-base-patch16 57c216476eefef5ab752ec549e440a49ae4ae5f3 \
    config.json preprocessor_config.json tokenizer.json tokenizer_config.json \
    special_tokens_map.json vocab.json merges.txt pytorch_model.bin
download facebook/dinov2-base f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
    config.json preprocessor_config.json model.safetensors
