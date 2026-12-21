//! 結果/.cache/faces.json に、写真ごとの検出結果（顔の位置と特徴ベクトル）を保存する。
//! 写真の サイズ・更新日時 とパイプラインの版が同じなら推論をやり直さない。

use crate::face::{DETECT_FLOOR, Face, PIPELINE_VERSION};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub size: u64,
    pub mtime_ns: u128,
    pub width: u32,
    pub height: u32,
    pub faces: Vec<Face>,
}

#[derive(Serialize, Deserialize)]
struct File {
    version: String,
    detect_floor: f32,
    entries: HashMap<String, Entry>,
}

#[derive(Serialize)]
struct FileRef<'a> {
    version: &'a str,
    detect_floor: f32,
    entries: &'a HashMap<String, Entry>,
}

pub struct Cache {
    path: PathBuf,
    entries: HashMap<String, Entry>,
}

pub fn stamp(path: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(path).ok()?;
    let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some((m.len(), t))
}

impl Cache {
    pub fn open(dir: &Path) -> Self {
        let path = dir.join("faces.json");
        let entries = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<File>(&b).ok())
            .filter(|f| f.version == PIPELINE_VERSION && f.detect_floor == DETECT_FLOOR)
            .map(|f| f.entries)
            .unwrap_or_default();
        Self { path, entries }
    }

    pub fn get(&self, key: &str, stamp: (u64, u128)) -> Option<&Entry> {
        self.entries.get(key).filter(|e| e.size == stamp.0 && e.mtime_ns == stamp.1)
    }

    pub fn insert(&mut self, key: String, e: Entry) {
        self.entries.insert(key, e);
    }

    /// 今回使わなかった写真の分は捨てる
    pub fn retain_keys(&mut self, keys: &std::collections::HashSet<String>) {
        self.entries.retain(|k, _| keys.contains(k));
    }

    /// 書きかけで止まっても壊れないよう、一時ファイルに書いてから置き換える
    pub fn save(&self) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let f = FileRef { version: PIPELINE_VERSION, detect_floor: DETECT_FLOOR, entries: &self.entries };
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&f)?)?;
        std::fs::rename(&tmp, &self.path)
    }
}
