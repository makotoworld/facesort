//! 画像の読み込み（JPEG / PNG / HEIC）。向きを正しくした RGB 画像を返す。
//!
//! - JPEG / PNG: EXIF の Orientation を適用する。
//! - HEIC: 向きは HEIF の irot / imir が正なので、デコーダにそれを適用させ、EXIF は使わない
//!   （iPhone の HEIC は EXIF にも Orientation を持つため、両方適用すると二重に回ってしまう）。

use anyhow::{Context, Result, anyhow};
use image::{ImageDecoder, ImageReader, RgbImage};
use std::io::Cursor;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Jpeg,
    Png,
    Heic,
}

pub fn kind_of(path: &Path) -> Option<Kind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" | "jpe" => Some(Kind::Jpeg),
        "png" => Some(Kind::Png),
        "heic" | "heif" | "hif" => Some(Kind::Heic),
        _ => None,
    }
}

pub fn load(path: &Path) -> Result<RgbImage> {
    let bytes = std::fs::read(path).context("ファイルを読めません")?;
    // 拡張子と中身が違うこともあるので、HEIC は中身（ftyp）でも判定する
    if is_heif(&bytes) {
        return load_heic(&bytes);
    }
    let reader = ImageReader::new(Cursor::new(&bytes)).with_guessed_format().context("画像の形式が分かりません")?;
    let mut decoder = reader.into_decoder().context("画像を開けません")?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder).context("画像のデコードに失敗しました")?;
    img.apply_orientation(orientation);
    Ok(img.into_rgb8())
}

fn is_heif(b: &[u8]) -> bool {
    if b.len() < 12 || &b[4..8] != b"ftyp" {
        return false;
    }
    matches!(&b[8..12], b"heic" | b"heix" | b"heim" | b"heis" | b"hevc" | b"hevx" | b"mif1" | b"msf1")
}

fn load_heic(bytes: &[u8]) -> Result<RgbImage> {
    let opts = heic_rs::DecodeOptions { apply_transforms: true, ..heic_rs::DecodeOptions::default() };
    match heic_rs::decode(bytes, &opts) {
        Ok(img) if img.layout == heic_rs::PixelLayout::Rgb8 => {
            RgbImage::from_raw(img.width, img.height, img.data).ok_or_else(|| anyhow!("HEIC の画素数が合いません"))
        }
        first => {
            // heic-rs が読めない場合は heif-oxide で再挑戦
            let img = heif_oxide::decode_bytes(bytes).map_err(|e| {
                let first = match first {
                    Err(e1) => e1.to_string(),
                    Ok(_) => "unexpected layout".into(),
                };
                anyhow!("HEIC を読めませんでした（{first} / {e}）")
            })?;
            let rgba = img.to_rgba8();
            let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            RgbImage::from_raw(img.width, img.height, rgb).ok_or_else(|| anyhow!("HEIC の画素数が合いません"))
        }
    }
}
