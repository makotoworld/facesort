//! 顔検出（YuNet）と顔の特徴ベクトル（SFace）。
//!
//! 前処理・後処理は OpenCV の FaceDetectorYN / FaceRecognizerSF（objdetect モジュール）と
//! 同じ計算にしてある。そうしないと SFace の推奨閾値（0.363 など）が意味を持たないため。

use anyhow::{Context, Result};
use image::RgbImage;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

pub static YUNET_ONNX: &[u8] = include_bytes!("../models/face_detection_yunet_2026may.onnx");
pub static SFACE_ONNX: &[u8] = include_bytes!("../models/face_recognition_sface_2021dec.onnx");

/// キャッシュの互換性を判断する版。モデル・前処理・検出方法を変えたら上げる。
pub const PIPELINE_VERSION: &str = "yunet-2026may/sface-2021dec/ms320-640-1280/v1";

/// 検出のときに残す最低スコア。設定の 検出しきい値 はこれ以上なので、照合時に絞り込める。
pub const DETECT_FLOOR: f32 = 0.3;
const NMS_IOU: f32 = 0.3;
/// YuNet を走らせる画像の長辺。YuNet は 10〜300px 程度の顔が得意なので、
/// 大きい顔（近くで撮った写真）から小さい顔（集合写真）まで拾えるよう複数の大きさで検出する。
const DETECT_SIZES: [u32; 3] = [320, 640, 1280];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Face {
    /// 元画像（向き補正後）の座標での外接矩形 x, y, w, h
    pub bbox: [f32; 4],
    pub score: f32,
    /// 右目, 左目, 鼻, 右口角, 左口角 (x, y)
    pub landmarks: [f32; 10],
    /// L2 正規化済みの 128 次元ベクトル
    pub embedding: Vec<f32>,
}

/// モデルは1組だけ持ち、推論は ONNX Runtime 内部のスレッドで並列化する。
/// 画像の読み込み・縮小・切り出しはロックの外で行うので、複数の写真を同時に処理できる。
/// （スレッドごとにモデルを持つと、メモリを 2GB 以上使ってしまったため）
pub struct Models {
    yunet: Mutex<Session>,
    sface: Mutex<Session>,
}

impl Models {
    pub fn new(env: &ort::environment::Environment, threads: usize) -> Result<Self> {
        let build = |bytes: &[u8]| -> Result<Session> {
            let e = |e: ort::Error<_>| anyhow::anyhow!("{e}");
            Ok(Session::builder(env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(e)?
                .with_intra_threads(threads)
                .map_err(e)?
                // 入力の大きさが写真ごとに変わるので、メモリ配置の使い回しはしない
                .with_memory_pattern(false)
                .map_err(e)?
                .commit_from_memory(bytes)?)
        };
        Ok(Self {
            yunet: Mutex::new(build(YUNET_ONNX).context("顔検出モデルの読み込みに失敗")?),
            sface: Mutex::new(build(SFACE_ONNX).context("顔照合モデルの読み込みに失敗")?),
        })
    }

    /// 画像からすべての顔を検出し、特徴ベクトルまで計算する。
    pub fn analyze(&self, img: &RgbImage) -> Result<Vec<Face>> {
        let (w, h) = img.dimensions();
        let long = w.max(h);
        // 縮小した画像（倍率 f と画像）。f = 1.0 は元画像。
        let mut levels: Vec<(f32, RgbImage)> = Vec::new();
        let mut used_original = false;
        for &target in &DETECT_SIZES {
            if long <= target {
                used_original = true;
                break;
            }
            let f = target as f32 / long as f32;
            let nw = ((w as f32 * f).round() as u32).max(1);
            let nh = ((h as f32 * f).round() as u32).max(1);
            levels.push((f, image::imageops::thumbnail(img, nw, nh)));
        }

        let mut dets: Vec<Det> = Vec::new();
        for (f, lv) in &levels {
            for d in self.detect(lv)? {
                dets.push(d.unscale(*f));
            }
        }
        if used_original {
            dets.extend(self.detect(img)?);
        }
        let dets = nms(dets);

        let mut faces = Vec::with_capacity(dets.len());
        for d in dets {
            // 照合用の切り出しは、顔がテンプレート（112px）の 1〜2 倍程度になる画像から行う
            // （大きな顔を一気に 112px に縮めると、ぼけずに画素が飛ぶため）。
            let scale = similarity(&d.landmarks).scale();
            let want = (2.0 * scale).min(1.0);
            let src: (f32, &RgbImage) = levels
                .iter()
                .filter(|(f, _)| *f >= want)
                .map(|(f, i)| (*f, i))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or((1.0, img));
            let lm = if src.0 == 1.0 { d.landmarks } else { scale_points(&d.landmarks, src.0) };
            let crop = warp_affine_112(src.1, &similarity(&lm));
            let embedding = self.embed(&crop)?;
            faces.push(Face { bbox: d.bbox, score: d.score, landmarks: d.landmarks, embedding });
        }
        Ok(faces)
    }

    fn detect(&self, img: &RgbImage) -> Result<Vec<Det>> {
        let (w, h) = img.dimensions();
        let pw = w.div_ceil(32) * 32;
        let ph = h.div_ceil(32) * 32;
        let (pw_, ph_) = (pw as usize, ph as usize);
        // OpenCV: blobFromImage(padded BGR image) → NCHW, BGR, 0〜255, 平均引き算なし。余白は 0。
        let mut data = vec![0f32; 3 * pw_ * ph_];
        let plane = pw_ * ph_;
        for (x, y, p) in img.enumerate_pixels() {
            let i = y as usize * pw_ + x as usize;
            data[i] = p[2] as f32;
            data[plane + i] = p[1] as f32;
            data[2 * plane + i] = p[0] as f32;
        }
        let input = TensorRef::from_array_view(([1usize, 3, ph_, pw_], &data[..]))?;
        let mut session = self.yunet.lock().unwrap();
        let out = session.run(ort::inputs!["input" => input])?;

        let mut dets = Vec::new();
        for stride in [8usize, 16, 32] {
            let get = |name: &str| -> Result<&[f32]> {
                Ok(out[format!("{name}_{stride}").as_str()].try_extract_tensor::<f32>()?.1)
            };
            let (cls, obj, bbox, kps) = (get("cls")?, get("obj")?, get("bbox")?, get("kps")?);
            let cols = pw_ / stride;
            let rows = ph_ / stride;
            let s = stride as f32;
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                    if score < DETECT_FLOOR {
                        continue;
                    }
                    let cx = (c as f32 + bbox[idx * 4]) * s;
                    let cy = (r as f32 + bbox[idx * 4 + 1]) * s;
                    let bw = bbox[idx * 4 + 2].exp() * s;
                    let bh = bbox[idx * 4 + 3].exp() * s;
                    let mut lm = [0f32; 10];
                    for n in 0..5 {
                        lm[2 * n] = (kps[idx * 10 + 2 * n] + c as f32) * s;
                        lm[2 * n + 1] = (kps[idx * 10 + 2 * n + 1] + r as f32) * s;
                    }
                    dets.push(Det { bbox: [cx - bw / 2.0, cy - bh / 2.0, bw, bh], score, landmarks: lm });
                }
            }
        }
        Ok(nms(dets))
    }

    fn embed(&self, crop: &RgbImage) -> Result<Vec<f32>> {
        // OpenCV: blobFromImage(aligned, 1, 112x112, 0, swapRB=true) → RGB, 0〜255
        let mut data = vec![0f32; 3 * 112 * 112];
        let plane = 112 * 112;
        for (x, y, p) in crop.enumerate_pixels() {
            let i = y as usize * 112 + x as usize;
            data[i] = p[0] as f32;
            data[plane + i] = p[1] as f32;
            data[2 * plane + i] = p[2] as f32;
        }
        let input = TensorRef::from_array_view(([1usize, 3, 112, 112], &data[..]))?;
        let mut session = self.sface.lock().unwrap();
        let out = session.run(ort::inputs!["data" => input])?;
        let v = out["fc1"].try_extract_tensor::<f32>()?.1.to_vec();
        drop(out);
        drop(session);
        Ok(normalize(v))
    }
}

pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug)]
struct Det {
    bbox: [f32; 4],
    score: f32,
    landmarks: [f32; 10],
}

impl Det {
    /// 縮小画像（倍率 f）上の座標を元画像の座標に戻す（画素中心を合わせる）
    fn unscale(self, f: f32) -> Det {
        let p = |v: f32| (v + 0.5) / f - 0.5;
        let mut lm = self.landmarks;
        for v in lm.iter_mut() {
            *v = p(*v);
        }
        Det { bbox: [p(self.bbox[0]), p(self.bbox[1]), self.bbox[2] / f, self.bbox[3] / f], score: self.score, landmarks: lm }
    }
}

fn scale_points(lm: &[f32; 10], f: f32) -> [f32; 10] {
    let mut o = *lm;
    for v in o.iter_mut() {
        *v = (*v + 0.5) * f - 0.5;
    }
    o
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let uni = a[2] * a[3] + b[2] * b[3] - inter;
    if uni <= 0.0 { 0.0 } else { inter / uni }
}

fn nms(mut dets: Vec<Det>) -> Vec<Det> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Det> = Vec::new();
    for d in dets {
        if keep.iter().all(|k| iou(&k.bbox, &d.bbox) <= NMS_IOU) {
            keep.push(d);
        }
    }
    keep
}

/// 相似変換 dst = A * src + t（A = [[a, -b], [b, a]]）
#[derive(Clone, Copy, Debug)]
pub struct Similarity {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
}

impl Similarity {
    fn scale(&self) -> f32 {
        (self.a * self.a + self.b * self.b).sqrt() as f32
    }
}

/// ArcFace 系の 112x112 テンプレート（OpenCV FaceRecognizerSF と同じ値）
const TEMPLATE: [[f64; 2]; 5] =
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

/// 5点ランドマークからテンプレートへの相似変換（最小二乗）。
/// OpenCV の getSimilarityTransformMatrix（Umeyama 法）と同じ解になる。
pub fn similarity(lm: &[f32; 10]) -> Similarity {
    let src: Vec<(f64, f64)> = (0..5).map(|i| (lm[2 * i] as f64, lm[2 * i + 1] as f64)).collect();
    let (sx, sy) = src.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / 5.0, a.1 + p.1 / 5.0));
    let (dx, dy) = TEMPLATE.iter().fold((0.0, 0.0), |a, p| (a.0 + p[0] / 5.0, a.1 + p[1] / 5.0));
    let (mut num_re, mut num_im, mut den) = (0.0, 0.0, 0.0);
    for (i, p) in src.iter().enumerate() {
        let (px, py) = (p.0 - sx, p.1 - sy);
        let (qx, qy) = (TEMPLATE[i][0] - dx, TEMPLATE[i][1] - dy);
        // conj(P) * Q
        num_re += px * qx + py * qy;
        num_im += px * qy - py * qx;
        den += px * px + py * py;
    }
    let (a, b) = if den > 0.0 { (num_re / den, num_im / den) } else { (1.0, 0.0) };
    Similarity { a, b, tx: dx - (a * sx - b * sy), ty: dy - (b * sx + a * sy) }
}

/// OpenCV warpAffine(INTER_LINEAR, BORDER_CONSTANT=0) 相当で 112x112 を切り出す
pub fn warp_affine_112(img: &RgbImage, m: &Similarity) -> RgbImage {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let det = m.a * m.a + m.b * m.b;
    // 逆変換: src = A^-1 (dst - t)
    let (ia, ib) = (m.a / det, -m.b / det);
    let raw = img.as_raw();
    let mut out = RgbImage::new(112, 112);
    for y in 0..112u32 {
        for x in 0..112u32 {
            let (u, v) = (x as f64 - m.tx, y as f64 - m.ty);
            let sx = ia * u - ib * v;
            let sy = ib * u + ia * v;
            let x0 = sx.floor();
            let y0 = sy.floor();
            let (fx, fy) = (sx - x0, sy - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let mut px = [0f64; 3];
            for (dy_, wy) in [(0i64, 1.0 - fy), (1, fy)] {
                for (dx_, wx) in [(0i64, 1.0 - fx), (1, fx)] {
                    let (xx, yy) = (x0 + dx_, y0 + dy_);
                    if xx < 0 || yy < 0 || xx >= w || yy >= h {
                        continue;
                    }
                    let i = ((yy * w + xx) * 3) as usize;
                    for c in 0..3 {
                        px[c] += raw[i + c] as f64 * wx * wy;
                    }
                }
            }
            out.put_pixel(x, y, image::Rgb([px[0].round() as u8, px[1].round() as u8, px[2].round() as u8]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_maps_template_to_itself() {
        let mut lm = [0f32; 10];
        for i in 0..5 {
            // テンプレートを 2 倍して (10, 20) ずらした点
            lm[2 * i] = (TEMPLATE[i][0] * 2.0 + 10.0) as f32;
            lm[2 * i + 1] = (TEMPLATE[i][1] * 2.0 + 20.0) as f32;
        }
        let m = similarity(&lm);
        assert!((m.a - 0.5).abs() < 1e-6 && m.b.abs() < 1e-6);
        assert!((m.tx + 5.0).abs() < 1e-4 && (m.ty + 10.0).abs() < 1e-4);
    }
}
