//! 写真ごとの判定。
//!
//! - 照合に使う顔: 検出しきい値以上、かつ 幅が 最小顔サイズ×写真の幅 以上（かつ 32px 以上）。
//! - 1つの顔は、一番似ている1人にだけ数える（似た2人の両方に入るのを防ぐ）。
//! - 人ごとに、その人に数えた顔の類似度の最大値で あり / 要確認 を決める。

use crate::config::Config;
use crate::face::{Face, cosine};

/// SFace は顔を 112px に切り出して照合するので、これより小さい顔は信頼できない
pub const MIN_FACE_PX: f32 = 32.0;

pub struct Person {
    pub name: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// 照合に使った顔の数
    pub faces: usize,
    /// どれかの顔と一番似ていた人とその類似度
    pub best: Option<(usize, f32)>,
    /// 「あり」の人（persons の添字）
    pub hits: Vec<usize>,
    /// 「要確認」の人
    pub reviews: Vec<usize>,
}

pub fn usable<'a>(faces: &'a [Face], image_width: u32, cfg: &Config) -> impl Iterator<Item = &'a Face> {
    let min_w = (cfg.min_face_ratio * image_width as f32).max(MIN_FACE_PX);
    let th = cfg.detect_threshold;
    faces.iter().filter(move |f| f.score >= th && f.bbox[2] >= min_w)
}

pub fn judge(faces: &[Face], image_width: u32, persons: &[Person], cfg: &Config) -> Verdict {
    let mut per_person: Vec<Option<f32>> = vec![None; persons.len()];
    let mut best: Option<(usize, f32)> = None;
    let mut n = 0;
    for f in usable(faces, image_width, cfg) {
        n += 1;
        let mut top: Option<(usize, f32)> = None;
        for (j, p) in persons.iter().enumerate() {
            let s = cosine(&f.embedding, &p.embedding);
            if top.is_none_or(|(_, t)| s > t) {
                top = Some((j, s));
            }
        }
        if let Some((j, s)) = top {
            per_person[j] = Some(per_person[j].map_or(s, |v: f32| v.max(s)));
            if best.is_none_or(|(_, b)| s > b) {
                best = Some((j, s));
            }
        }
    }
    let mut hits = Vec::new();
    let mut reviews = Vec::new();
    for (j, s) in per_person.iter().enumerate() {
        match s {
            Some(s) if *s >= cfg.match_threshold => hits.push(j),
            Some(s) if *s >= cfg.review_threshold => reviews.push(j),
            _ => {}
        }
    }
    Verdict { faces: n, best, hits, reviews }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(v: &[f32]) -> Vec<f32> {
        crate::face::normalize(v.to_vec())
    }
    fn face(emb: Vec<f32>, w: f32) -> Face {
        Face { bbox: [0.0, 0.0, w, w], score: 0.95, landmarks: [0.0; 10], embedding: emb }
    }

    #[test]
    fn one_face_counts_for_one_person_only() {
        // 兄と弟がよく似ている（cos 0.8）。写真には兄だけ。
        let ani = unit(&[1.0, 0.0, 0.0]);
        let otouto = unit(&[0.8, 0.6, 0.0]);
        let persons = vec![Person { name: "兄".into(), embedding: ani.clone() }, Person { name: "弟".into(), embedding: otouto }];
        let photo = vec![face(unit(&[0.9, 0.1, 0.42]), 100.0)];
        let v = judge(&photo, 1000, &persons, &Config::default());
        assert_eq!(v.hits, vec![0]);
        assert!(v.reviews.is_empty());
    }

    #[test]
    fn two_faces_two_people() {
        let a = unit(&[1.0, 0.0, 0.0]);
        let b = unit(&[0.0, 1.0, 0.0]);
        let persons = vec![Person { name: "A".into(), embedding: a.clone() }, Person { name: "B".into(), embedding: b.clone() }];
        let v = judge(&[face(a, 100.0), face(b, 100.0)], 1000, &persons, &Config::default());
        assert_eq!(v.hits, vec![0, 1]);
        assert_eq!(v.faces, 2);
    }

    #[test]
    fn review_band_and_small_faces() {
        let a = unit(&[1.0, 0.0]);
        let persons = vec![Person { name: "A".into(), embedding: a }];
        // cos = 0.3 → 要確認
        let f = face(unit(&[0.3, (1.0f32 - 0.09).sqrt()]), 100.0);
        let v = judge(std::slice::from_ref(&f), 1000, &persons, &Config::default());
        assert_eq!(v.reviews, vec![0]);
        // 写真の幅 10000px の 2% = 200px 未満なので無視
        let v = judge(&[f], 10000, &persons, &Config::default());
        assert_eq!(v.faces, 0);
    }
}
