//! facesort — 写真を、写っている人ごとのフォルダに仕分ける（すべてこのパソコンの中で処理）。

mod cache;
mod config;
mod face;
mod imgload;
mod judge;

use anyhow::{Context, Result, bail};
use cache::{Cache, Entry};
use config::Config;
use face::Models;
use judge::{Person, Verdict};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use unicode_normalization::UnicodeNormalization;

const PHOTO_DIR: &str = "写真";
const FACE_DIR: &str = "顔";
const RESULT_DIR: &str = "結果";
const CACHE_DIR: &str = ".cache";
const SETTINGS: &str = "設定.toml";
const NO_FACE: &str = "顔なし";
const REVIEW_SUFFIX: &str = "_要確認";

struct Args {
    base: Option<PathBuf>,
    /// テスト・自動実行用: 最後に Enter を待たず、結果フォルダも開かない
    batch: bool,
}

fn parse_args() -> Args {
    let mut a = Args { base: None, batch: false };
    for s in std::env::args_os().skip(1) {
        if s == "--batch" {
            a.batch = true;
        } else {
            a.base = Some(PathBuf::from(s));
        }
    }
    a
}

fn main() {
    let args = parse_args();
    std::panic::set_hook(Box::new(|info| {
        eprintln!("\n予期しないエラーが起きました: {info}");
    }));
    let batch = args.batch;
    let result = std::panic::catch_unwind(move || run(args));
    let code = match result {
        Ok(Ok(Outcome::Done(dir))) => {
            if !batch {
                ask_open(&dir);
            }
            0
        }
        Ok(Ok(Outcome::Stopped)) => {
            pause(batch);
            1
        }
        Ok(Err(e)) => {
            eprintln!("\nエラー: {e:#}");
            pause(batch);
            1
        }
        Err(_) => {
            pause(batch);
            2
        }
    };
    std::process::exit(code);
}

enum Outcome {
    Done(PathBuf),
    /// 入力が足りないなどで、案内を出して止めた
    Stopped,
}

fn pause(batch: bool) {
    if batch {
        return;
    }
    print!("\nEnter キーを押すと閉じます。");
    let _ = std::io::stdout().flush();
    let _ = std::io::stdin().lock().read_line(&mut String::new());
}

fn ask_open(dir: &Path) {
    print!("\n結果フォルダを開きますか？  Enter = 開いて閉じる ／ n を入力して Enter = 開かずに閉じる: ");
    let _ = std::io::stdout().flush();
    let mut s = String::new();
    if std::io::stdin().lock().read_line(&mut s).unwrap_or(0) == 0 {
        return;
    }
    let s: String = s.trim().nfkc().collect::<String>().to_lowercase();
    if s == "n" || s == "no" || s == "いいえ" {
        return;
    }
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).status();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).status();
}

fn base_dir(args: &Args) -> Result<PathBuf> {
    if let Some(b) = &args.base {
        return Ok(b.clone());
    }
    let exe = std::env::current_exe().context("実行ファイルの場所が分かりません")?;
    // Windows の canonicalize は \\?\C:\… 形式を返し、エクスプローラーで開けないので macOS だけで使う
    #[cfg(not(windows))]
    let exe = exe.canonicalize().unwrap_or(exe);
    Ok(exe.parent().context("実行ファイルの場所が分かりません")?.to_path_buf())
}

/// 表示・CSV・キャッシュのキーに使う、"/" 区切り・NFC の相対パス
fn rel_key(root: &Path, p: &Path) -> String {
    let rel = p.strip_prefix(root).unwrap_or(p);
    rel.components().map(|c| c.as_os_str().to_string_lossy().nfc().collect::<String>()).collect::<Vec<_>>().join("/")
}

fn is_hidden(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.') || n.starts_with('~'))
}

/// 対象の画像ファイルを集める。recursive=false なら直下だけ。
fn list_images(dir: &Path, recursive: bool) -> Result<(Vec<PathBuf>, usize)> {
    let mut out = Vec::new();
    let mut skipped = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let rd = std::fs::read_dir(&d).with_context(|| format!("フォルダを読めません: {}", d.display()))?;
        for ent in rd {
            let ent = ent?;
            let p = ent.path();
            if is_hidden(&p) {
                continue;
            }
            let ft = ent.file_type()?;
            if ft.is_dir() {
                if recursive {
                    stack.push(p);
                }
            } else if imgload::kind_of(&p).is_some() {
                out.push(p);
            } else if ft.is_file() {
                skipped += 1;
            }
        }
    }
    out.sort();
    Ok((out, skipped))
}

/// 「山田太郎_2」→「山田太郎」
fn person_name(path: &Path) -> String {
    let stem: String = path.file_stem().map(|s| s.to_string_lossy().nfc().collect()).unwrap_or_default();
    let trimmed = stem.trim_end_matches(|c: char| c.is_ascii_digit() || ('０'..='９').contains(&c));
    if trimmed.len() < stem.len() {
        if let Some(t) = trimmed.strip_suffix('_').or_else(|| trimmed.strip_suffix('＿')) {
            if !t.trim().is_empty() {
                return t.trim().to_string();
            }
        }
    }
    stem.trim().to_string()
}

/// Windows でも使えるフォルダ名にする
fn safe_dir_name(s: &str) -> String {
    let t: String = s.chars().map(|c| if r#"<>:"/\|?*"#.contains(c) || c.is_control() { '_' } else { c }).collect();
    let t = t.trim_end_matches(['.', ' ']).to_string();
    if t.is_empty() { "_".into() } else { t }
}

/// 端末での表示幅（全角 = 2）
fn width(s: &str) -> usize {
    s.chars().map(|c| if (c as u32) >= 0x1100 { 2 } else { 1 }).sum()
}
fn pad(s: &str, w: usize) -> String {
    format!("{s}{}", " ".repeat(w.saturating_sub(width(s))))
}

/// 推論エンジン。すべてキャッシュで済む再実行では、モデルを読み込まない。
struct Engine {
    threads: usize,
    inner: std::sync::OnceLock<Result<(ort::environment::Environment, Models), String>>,
}

impl Engine {
    fn new(threads: usize) -> Self {
        Self { threads, inner: std::sync::OnceLock::new() }
    }

    fn analyze(&self, img: &image::RgbImage) -> Result<Vec<face::Face>> {
        let inner = self.inner.get_or_init(|| {
            (|| -> Result<_> {
                // ONNX Runtime の利用統計（Windows の ETW テレメトリ）を明示的に無効にする
                let env = ort::init()
                    .with_name("facesort")
                    .with_telemetry(false)
                    .build()
                    .context("推論エンジンの初期化に失敗しました")?;
                let models = Models::new(&env, self.threads)?;
                Ok((env, models))
            })()
            .map_err(|e| format!("{e:#}"))
        });
        match inner {
            Ok((_, m)) => m.analyze(img),
            Err(e) => bail!("{e}"),
        }
    }
}

/// files の各画像を（キャッシュがあればそれを使って）解析する。
fn analyze_all(
    files: &[(String, PathBuf)],
    cache: &Mutex<Cache>,
    engine: &Engine,
    label: &str,
) -> Vec<Result<Entry, String>> {
    let total = files.len();
    let done = AtomicUsize::new(0);
    let last_save = Mutex::new(Instant::now());
    let print_lock = Mutex::new(());
    let show = |n: usize| {
        let _g = print_lock.lock().unwrap();
        print!("\r  {label}… {n} / {total} 枚   ");
        let _ = std::io::stdout().flush();
    };
    show(0);
    let results: Vec<Result<Entry, String>> = files
        .par_iter()
        .map(|(key, path)| {
            let r = (|| -> Result<Entry> {
                let st = cache::stamp(path).context("ファイルの情報を読めません")?;
                if let Some(e) = cache.lock().unwrap().get(key, st) {
                    return Ok(e.clone());
                }
                let img = imgload::load(path)?;
                let faces = engine.analyze(&img)?;
                let e = Entry { size: st.0, mtime_ns: st.1, width: img.width(), height: img.height(), faces };
                cache.lock().unwrap().insert(key.clone(), e.clone());
                Ok(e)
            })()
            .map_err(|e| format!("{e:#}"));
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            show(n);
            // 途中で止められても、そこまでの解析が無駄にならないよう時々保存する
            if let Ok(mut t) = last_save.try_lock() {
                if t.elapsed() > Duration::from_secs(30) {
                    if let Ok(c) = cache.try_lock() {
                        let _ = c.save();
                    }
                    *t = Instant::now();
                }
            }
            r
        })
        .collect();
    println!();
    results
}

fn print_missing(what: &str, dir: &Path) {
    println!();
    if what == PHOTO_DIR {
        println!("「{PHOTO_DIR}」フォルダに写真がありません。");
        println!("  仕分けたい写真（JPEG / PNG / HEIC）を、次のフォルダに入れてください。サブフォルダに分けて入れても大丈夫です。");
    } else {
        println!("「{FACE_DIR}」フォルダに顔写真がありません。");
        println!("  仕分けたい人の顔写真を、1人1枚以上、次のフォルダに入れてください。");
        println!("  ・ファイル名をその人の氏名にします（例: 山田太郎.jpg）");
        println!("  ・同じ人の写真を何枚か入れると精度が上がります（例: 山田太郎_2.jpg, 山田太郎_3.jpg）");
        println!("  ・1枚に1人だけ、正面に近い顔が大きく写っている写真を選んでください");
    }
    println!("  → {}", dir.display());
}

fn run(args: Args) -> Result<Outcome> {
    let started = Instant::now();
    println!("facesort {} — 写真を人ごとに仕分けます（ネットには接続しません）", env!("CARGO_PKG_VERSION"));
    let base = base_dir(&args)?;
    let photo_dir = base.join(PHOTO_DIR);
    let face_dir = base.join(FACE_DIR);
    let result_dir = base.join(RESULT_DIR);

    if !photo_dir.is_dir() || !face_dir.is_dir() {
        println!();
        println!("「{PHOTO_DIR}」「{FACE_DIR}」フォルダが見つかりません。");
        println!("  facesort と同じ場所に、この2つのフォルダが必要です。");
        println!("  zip のまま開いている場合は、先に zip を展開（Windows は「すべて展開」）してから実行してください。");
        println!("  → 探した場所: {}", base.display());
        return Ok(Outcome::Stopped);
    }
    let (face_files, _) = list_images(&face_dir, false)?;
    let (photo_files, skipped) = list_images(&photo_dir, true)?;
    if face_files.is_empty() || photo_files.is_empty() {
        if photo_files.is_empty() {
            print_missing(PHOTO_DIR, &photo_dir);
        }
        if face_files.is_empty() {
            print_missing(FACE_DIR, &face_dir);
        }
        return Ok(Outcome::Stopped);
    }

    let (cfg, has_settings) = config::load(&base.join(SETTINGS))?;
    println!(
        "設定{}: あり閾値 {} / 要確認下限 {} / 最小顔サイズ {} / 検出しきい値 {}",
        if has_settings { "" } else { "（設定.toml が無いので既定値）" },
        cfg.match_threshold,
        cfg.review_threshold,
        cfg.min_face_ratio,
        cfg.detect_threshold
    );

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    let engine = Engine::new(threads);
    let cache = Mutex::new(Cache::open(&result_dir.join(CACHE_DIR)));

    // ---- 顔の登録 ----
    println!();
    let face_items: Vec<(String, PathBuf)> =
        face_files.iter().map(|p| (format!("{FACE_DIR}/{}", rel_key(&face_dir, p)), p.clone())).collect();
    let face_results = analyze_all(&face_items, &cache, &engine, "顔写真を読み込んでいます");
    let (persons, warnings) = register(&face_items, &face_results, &cfg);
    let mut counts: Vec<(String, usize)> = persons.iter().map(|(n, v)| (n.clone(), v.len())).collect();
    counts.sort();
    println!(
        "顔の登録: {}人（{}）",
        counts.len(),
        counts.iter().map(|(n, c)| format!("{n} {c}枚")).collect::<Vec<_>>().join(", ")
    );
    for w in &warnings {
        println!("  ⚠ {w}");
    }
    let persons: Vec<Person> = counts
        .iter()
        .map(|(name, _)| {
            let vs = &persons[name];
            let mut mean = vec![0f32; vs[0].len()];
            for v in vs {
                mean.iter_mut().zip(v).for_each(|(m, x)| *m += x);
            }
            Person { name: name.clone(), embedding: face::normalize(mean) }
        })
        .collect();
    if persons.is_empty() {
        println!();
        println!("使える顔写真が1枚もありませんでした。上の ⚠ を見て、「{FACE_DIR}」フォルダの写真を入れ替えてください。");
        println!("  1枚に1人だけ、顔が大きく写っている写真を使ってください。");
        return Ok(Outcome::Stopped);
    }

    // ---- 写真の解析 ----
    println!();
    if skipped > 0 {
        println!("（写真フォルダの、画像ではないファイル {skipped} 個は対象外です）");
    }
    let photo_items: Vec<(String, PathBuf)> =
        photo_files.iter().map(|p| (format!("{PHOTO_DIR}/{}", rel_key(&photo_dir, p)), p.clone())).collect();
    let photo_results = analyze_all(&photo_items, &cache, &engine, "写真を調べています");

    {
        let mut c = cache.lock().unwrap();
        let keys: HashSet<String> = face_items.iter().chain(&photo_items).map(|(k, _)| k.clone()).collect();
        c.retain_keys(&keys);
        if let Err(e) = c.save() {
            println!("  ⚠ キャッシュを保存できませんでした（次回は最初から解析します）: {e}");
        }
    }

    // ---- 判定と出力 ----
    let verdicts: Vec<Result<Verdict, String>> = photo_results
        .iter()
        .map(|r| r.as_ref().map(|e| judge::judge(&e.faces, e.width, &persons, &cfg)).map_err(|s| s.clone()))
        .collect();
    write_results(&result_dir, &photo_dir, &photo_items, &verdicts, &persons)?;

    // ---- まとめ ----
    let elapsed = started.elapsed().as_secs();
    println!();
    println!("完了しました（{}枚・{}分{}秒）", photo_items.len(), elapsed / 60, elapsed % 60);
    let w = persons.iter().map(|p| width(&p.name)).max().unwrap_or(0).max(8) + 2;
    for (j, p) in persons.iter().enumerate() {
        let hit = verdicts.iter().filter(|v| v.as_ref().is_ok_and(|v| v.hits.contains(&j))).count();
        let rev = verdicts.iter().filter(|v| v.as_ref().is_ok_and(|v| v.reviews.contains(&j))).count();
        let rev = if rev > 0 { format!("（要確認 {rev}枚）") } else { String::new() };
        println!("  {}{:>4}枚{rev}", pad(&p.name, w), hit);
    }
    let noface = verdicts.iter().filter(|v| v.as_ref().is_ok_and(|v| v.faces == 0)).count();
    let none = verdicts
        .iter()
        .filter(|v| v.as_ref().is_ok_and(|v| v.faces > 0 && v.hits.is_empty() && v.reviews.is_empty()))
        .count();
    println!("  {}{:>4}枚", pad(NO_FACE, w), noface);
    println!("  {}{:>4}枚（顔はあるが登録した人ではない写真。report.csv で確認できます）", pad("該当なし", w), none);
    let bad: Vec<(&String, &String)> =
        photo_items.iter().zip(&verdicts).filter_map(|((k, _), v)| v.as_ref().err().map(|e| (k, e))).collect();
    if !bad.is_empty() {
        println!("  ⚠ 読めなかった写真 {}枚:", bad.len());
        for (k, e) in bad.iter().take(20) {
            println!("     {k}: {e}");
        }
        if bad.len() > 20 {
            println!("     …ほか {}枚（report.csv を見てください）", bad.len() - 20);
        }
    }
    println!();
    println!("結果: {}", result_dir.display());
    Ok(Outcome::Done(result_dir))
}

/// 顔/ の写真から、人ごとの特徴ベクトルを集める。顔が 0 個・2 個以上の写真は使わない。
fn register(
    items: &[(String, PathBuf)],
    results: &[Result<Entry, String>],
    cfg: &Config,
) -> (HashMap<String, Vec<Vec<f32>>>, Vec<String>) {
    let mut persons: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
    let mut warnings = Vec::new();
    for ((key, path), r) in items.iter().zip(results) {
        match r {
            Err(e) => warnings.push(format!("{key} … 読めませんでした（{e}）")),
            Ok(e) => {
                let faces: Vec<&face::Face> = judge::usable(&e.faces, e.width, cfg).collect();
                match faces.len() {
                    1 => persons.entry(person_name(path)).or_default().push(faces[0].embedding.clone()),
                    0 => warnings.push(format!("{key} … 顔が見つからないため使いませんでした")),
                    n => warnings.push(format!(
                        "{key} … 顔が{n}つ写っているため使いませんでした（1人だけの写真にしてください）"
                    )),
                }
            }
        }
    }
    (persons, warnings)
}

fn clear_results(result_dir: &Path) -> Result<()> {
    if !result_dir.exists() {
        std::fs::create_dir_all(result_dir).context("結果フォルダを作れません")?;
        return Ok(());
    }
    if !result_dir.is_dir() {
        bail!("「{RESULT_DIR}」という名前のファイルがあるため、結果フォルダを作れません。");
    }
    // 前回の結果（コピー）を消して作り直す。.cache は残す。結果/ の外には触れない。
    for ent in std::fs::read_dir(result_dir)? {
        let ent = ent?;
        if ent.file_name() == CACHE_DIR {
            continue;
        }
        let p = ent.path();
        let r = if ent.file_type()?.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
        r.with_context(|| {
            format!("前回の結果を消せませんでした: {}\n  Excel などで開いているファイルがあれば閉じてください。", p.display())
        })?;
    }
    Ok(())
}

fn copy_into(src: &Path, dir: &Path, name: &str) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let dest = dir.join(name);
    std::fs::copy(src, &dest).with_context(|| format!("コピーできませんでした: {}", dest.display()))?;
    // 撮影順に並べやすいよう、更新日時を元の写真に合わせる
    if let Ok(t) = std::fs::metadata(src).and_then(|m| m.modified()) {
        if let Ok(f) = std::fs::File::options().write(true).open(&dest) {
            let _ = f.set_modified(t);
        }
    }
    Ok(())
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

fn write_results(
    result_dir: &Path,
    photo_dir: &Path,
    items: &[(String, PathBuf)],
    verdicts: &[Result<Verdict, String>],
    persons: &[Person],
) -> Result<()> {
    clear_results(result_dir)?;

    // 結果フォルダの中では平らに並べる。サブフォルダ違いで同じ名前があるときだけ、
    // 「サブフォルダ名_ファイル名」にする（大文字小文字の違いも同じ名前とみなす）。
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (_, p) in items {
        let n: String = p.file_name().unwrap_or_default().to_string_lossy().nfc().collect::<String>().to_lowercase();
        *seen.entry(n).or_default() += 1;
    }
    let dest_name = |p: &Path| -> String {
        let n: String = p.file_name().unwrap_or_default().to_string_lossy().nfc().collect();
        if seen[&n.to_lowercase()] > 1 { safe_dir_name(&rel_key(photo_dir, p).replace('/', "_")) } else { n }
    };

    let dirs: Vec<String> = persons.iter().map(|p| safe_dir_name(&p.name)).collect();
    for d in &dirs {
        std::fs::create_dir_all(result_dir.join(d))?;
    }
    std::fs::create_dir_all(result_dir.join(NO_FACE))?;

    let mut csv = String::from("\u{feff}ファイル名,判定,顔の数,一番近かった人,類似度\r\n");
    for ((key, path), v) in items.iter().zip(verdicts) {
        let rel = key.strip_prefix(&format!("{PHOTO_DIR}/")).unwrap_or(key);
        let name = dest_name(path);
        let (judgement, nfaces, best_name, best_sim) = match v {
            Err(e) => (format!("読めない（{e}）"), String::new(), String::new(), String::new()),
            Ok(v) => {
                if v.faces == 0 {
                    copy_into(path, &result_dir.join(NO_FACE), &name)?;
                }
                for &j in &v.hits {
                    copy_into(path, &result_dir.join(&dirs[j]), &name)?;
                }
                for &j in &v.reviews {
                    copy_into(path, &result_dir.join(format!("{}{REVIEW_SUFFIX}", dirs[j])), &name)?;
                }
                let names = |ix: &[usize]| ix.iter().map(|&j| persons[j].name.as_str()).collect::<Vec<_>>().join(", ");
                let mut parts = Vec::new();
                if !v.hits.is_empty() {
                    parts.push(format!("あり: {}", names(&v.hits)));
                }
                if !v.reviews.is_empty() {
                    parts.push(format!("要確認: {}", names(&v.reviews)));
                }
                let j = if v.faces == 0 {
                    NO_FACE.to_string()
                } else if parts.is_empty() {
                    "該当なし".to_string()
                } else {
                    parts.join(" / ")
                };
                let (bn, bs) = match v.best {
                    Some((p, s)) => (persons[p].name.clone(), format!("{s:.3}")),
                    None => (String::new(), String::new()),
                };
                (j, v.faces.to_string(), bn, bs)
            }
        };
        csv.push_str(
            &[rel, &judgement, &nfaces, &best_name, &best_sim].iter().map(|s| csv_field(s)).collect::<Vec<_>>().join(","),
        );
        csv.push_str("\r\n");
    }
    std::fs::write(result_dir.join("report.csv"), csv).context("report.csv を書けませんでした")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(person_name(Path::new("顔/山田太郎.jpg")), "山田太郎");
        assert_eq!(person_name(Path::new("顔/山田太郎_2.jpg")), "山田太郎");
        assert_eq!(person_name(Path::new("顔/山田太郎＿３.HEIC")), "山田太郎");
        assert_eq!(person_name(Path::new("顔/R2_D2.jpg")), "R2_D2");
        assert_eq!(person_name(Path::new("顔/_2.jpg")), "_2");
        assert_eq!(person_name(Path::new("顔/田中2.jpg")), "田中2");
    }

    #[test]
    fn csv_quotes() {
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("x\"y"), "\"x\"\"y\"");
        assert_eq!(csv_field("あり: A"), "あり: A");
    }
}
