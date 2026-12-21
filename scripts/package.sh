#!/usr/bin/env bash
# 配布用 zip を作る。
#   scripts/package.sh <mac|windows> <実行ファイル> <出力 zip> [同梱する追加ファイル...]
set -euo pipefail
platform="$1"; exe="$2"; out="$3"; shift 3
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d)/facesort"
mkdir -p "$stage/写真" "$stage/顔" "$stage/ライセンス"

if [ "$platform" = windows ]; then
  cp "$exe" "$stage/facesort.exe"
else
  cp "$exe" "$stage/facesort"
  chmod 755 "$stage/facesort"
fi
for f in "$@"; do cp "$f" "$stage/"; done

cp "$root/dist/設定.toml" "$stage/設定.toml"
cp "$root/dist/ライセンス/"* "$stage/ライセンス/"
[ -f "$root/target/licenses.html" ] && cp "$root/target/licenses.html" "$stage/ライセンス/Rustライブラリ.html"

# 使い方.txt: BOM 付き UTF-8・CRLF（Windows のメモ帳と Mac のテキストエディットの両方で文字化けしない）
{
  printf '\xef\xbb\xbf'
  cat "$root/dist/使い方_${platform}_head.txt" "$root/dist/使い方_common.txt"
} | sed 's/$/\r/' > "$stage/使い方.txt"
# 設定.toml も Windows のメモ帳向けに CRLF
sed -i.bak 's/$/\r/' "$stage/設定.toml" && rm "$stage/設定.toml.bak"

rm -f "$out"
out_abs="$(cd "$(dirname "$out")" && pwd)/$(basename "$out")"
if [ "$platform" = windows ]; then
  (cd "$(dirname "$stage")" && 7z a -tzip -mcu=on "$out_abs" facesort >/dev/null)
else
  # 実行権限を保ったまま zip にする
  (cd "$(dirname "$stage")" && zip -qry "$out_abs" facesort)
fi
echo "作成: $out"
(cd "$(dirname "$stage")" && find facesort | sort)
