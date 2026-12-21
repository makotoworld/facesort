//! 設定.toml の読み込み。
//!
//! 配布する 設定.toml は正しい TOML（キーを "" で囲む）だが、スタッフが手で直したときに
//! 引用符を消してしまっても動くよう、`キー = 数値` の行だけを読む寛容なパーサにしている。

use anyhow::{Result, bail};
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone)]
pub struct Config {
    /// この値以上なら「その人が写っている」
    pub match_threshold: f32,
    /// この値以上・match_threshold 未満なら「要確認」
    pub review_threshold: f32,
    /// 顔の幅 / 写真の幅 がこれ未満の顔は無視
    pub min_face_ratio: f32,
    /// YuNet の確信度
    pub detect_threshold: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self { match_threshold: 0.363, review_threshold: 0.275, min_face_ratio: 0.02, detect_threshold: 0.9 }
    }
}

/// 設定ファイルが無ければ既定値。書き方の誤りは、行番号つきの日本語メッセージでエラーにする。
pub fn load(path: &Path) -> Result<(Config, bool)> {
    let mut cfg = Config::default();
    let text = match std::fs::read(path) {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((cfg, false)),
        Err(e) => bail!("設定.toml を読めませんでした: {e}"),
    };
    for (no, raw) in text.lines().enumerate() {
        let lineno = no + 1;
        // 全角の ＝ や数字も受け付ける（NFKC）
        let line: String = raw.trim_start_matches('\u{feff}').nfkc().collect();
        let line = strip_comment(&line).trim().to_string();
        if line.is_empty() || line.starts_with('[') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            bail!("設定.toml の {lineno} 行目が読めません: 「{}」\n  「名前 = 数字」の形で書いてください。", raw.trim());
        };
        let key = k.trim().trim_matches(|c| c == '"' || c == '\'').trim();
        let val = v.trim().trim_matches(|c| c == '"' || c == '\'').trim();
        let num: f32 = match val.parse() {
            Ok(n) => n,
            Err(_) => bail!("設定.toml の {lineno} 行目「{key}」の値「{val}」が数字ではありません。"),
        };
        match key {
            "あり閾値" => cfg.match_threshold = num,
            "要確認下限" => cfg.review_threshold = num,
            "最小顔サイズ" => cfg.min_face_ratio = num,
            "検出しきい値" => cfg.detect_threshold = num,
            _ => bail!(
                "設定.toml の {lineno} 行目「{key}」は知らない設定名です。\n  使える名前: あり閾値, 要確認下限, 最小顔サイズ, 検出しきい値"
            ),
        }
    }
    validate(&cfg)?;
    Ok((cfg, true))
}

fn strip_comment(s: &str) -> &str {
    // 値に # は出てこないので、最初の # 以降をコメントとして捨てる
    match s.find('#') {
        Some(i) => &s[..i],
        None => s,
    }
}

fn validate(c: &Config) -> Result<()> {
    if !(-1.0..=1.0).contains(&c.match_threshold) || !(-1.0..=1.0).contains(&c.review_threshold) {
        bail!("設定.toml: あり閾値・要確認下限 は -1〜1 の範囲で指定してください（既定 0.363 / 0.275）。");
    }
    if c.review_threshold > c.match_threshold {
        bail!(
            "設定.toml: 要確認下限（{}）が あり閾値（{}）より大きくなっています。要確認下限は あり閾値 以下にしてください。",
            c.review_threshold,
            c.match_threshold
        );
    }
    if !(0.0..1.0).contains(&c.min_face_ratio) {
        bail!("設定.toml: 最小顔サイズ は 0〜1 未満で指定してください（既定 0.02 = 写真の幅の2%）。");
    }
    if !(0.3..1.0).contains(&c.detect_threshold) {
        bail!("設定.toml: 検出しきい値 は 0.3〜1 未満で指定してください（既定 0.9）。");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<Config> {
        let dir = std::env::temp_dir().join(format!("facesort-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("{}.toml", s.len()));
        std::fs::write(&p, s).unwrap();
        load(&p).map(|x| x.0)
    }

    #[test]
    fn quoted_and_unquoted_and_fullwidth() {
        let c = parse("# comment\n\"あり閾値\" = 0.4 # x\n要確認下限＝０．３\n").unwrap();
        assert_eq!(c.match_threshold, 0.4);
        assert_eq!(c.review_threshold, 0.3);
        assert_eq!(c.min_face_ratio, 0.02);
    }

    #[test]
    fn rejects_bad() {
        assert!(parse("あり閾値 = abc\n").is_err());
        assert!(parse("ありしきい値 = 0.3\n").is_err());
        assert!(parse("あり閾値 = 0.2\n要確認下限 = 0.3\n").is_err());
    }
}
