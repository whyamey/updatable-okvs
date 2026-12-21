//! Workload, parameters and replay of the MKSE design runs, shared by
//! `uokvs_bench design` and other benchmarks built on `MkseLog` (moved here
//! from `src/bin/uokvs_bench.rs` unchanged).

use crate::mkse_log::{Action, DocLayout, LogCfg, MkseLog, Policy};
use crate::uokvs::{Discipline, Evict, Params, UpdateMode};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

mod history;

// ------------------------------------------------------------------ args

pub struct Args(pub HashMap<String, String>);
impl Args {
    pub fn parse(v: &[String]) -> Self {
        let mut m = HashMap::new();
        let mut i = 0;
        while i < v.len() {
            if let Some(k) = v[i].strip_prefix("--") {
                if i + 1 < v.len() && !v[i + 1].starts_with("--") {
                    m.insert(k.to_string(), v[i + 1].clone());
                    i += 2;
                } else {
                    m.insert(k.to_string(), "true".into());
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        Args(m)
    }
    pub fn s(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    pub fn u(&self, k: &str, d: usize) -> usize {
        self.0.get(k).map(|x| parse_num(x) as usize).unwrap_or(d)
    }
    pub fn f(&self, k: &str, d: f64) -> f64 {
        self.0.get(k).map(|x| x.parse().unwrap()).unwrap_or(d)
    }
    pub fn b(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
    pub fn list(&self, k: &str, d: &str) -> Vec<usize> {
        self.s(k, d).split(',').filter(|x| !x.is_empty()).map(|x| parse_num(x) as usize).collect()
    }
}

pub fn parse_num(x: &str) -> f64 {
    x.replace('_', "").parse::<f64>().unwrap_or_else(|_| panic!("bad number {x}"))
}

pub fn evict_of(s: &str) -> Evict {
    match s {
        "rw" => Evict::Rw,
        "bfs" => Evict::Bfs,
        _ => panic!("--evict rw|bfs"),
    }
}
pub fn disc_of(s: &str) -> Discipline {
    match s {
        "paper" => Discipline::Paper,
        "legacy" => Discipline::Legacy,
        "noinv" => Discipline::NoInvalidation,
        _ => panic!("--disc paper|legacy|noinv"),
    }
}
pub fn mode_of(s: &str) -> UpdateMode {
    match s {
        "inval" => UpdateMode::Invalidation,
        "inplace" => UpdateMode::InPlace,
        _ => panic!("--update-mode inval|inplace"),
    }
}

// ------------------------------------------------------------------ data

/// keyword -> ids, sorted by id within a keyword; ids are the file names.
pub fn load_data(dir: &str) -> (Vec<(String, Vec<u32>)>, HashMap<u32, usize>) {
    let buf = std::fs::read_to_string(Path::new(dir).join("keyword_file_map.json")).expect("keyword_file_map.json");
    let v: sonic_rs::Value = sonic_rs::from_str(&buf).expect("json");
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    let mut mm = Vec::new();
    let mut ids_seen = HashSet::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj.iter() {
            let mut ids: Vec<u32> = val
                .as_array()
                .map(|arr| arr.iter().filter_map(|x| x.as_str().and_then(|s| s.parse().ok())).collect())
                .unwrap_or_default();
            ids.sort_unstable();
            ids.dedup();
            ids_seen.extend(ids.iter().copied());
            mm.push((k.to_string(), ids));
        }
    }
    mm.sort_by(|a, b| a.0.cmp(&b.0));
    // document lengths from the files themselves, if present
    let mut lens = HashMap::new();
    for id in ids_seen {
        if let Ok(md) = std::fs::metadata(Path::new(dir).join(id.to_string())) {
            lens.insert(id, md.len() as usize);
        }
    }
    (mm, lens)
}

/// Zipf-like synthetic multimap: `kw` keywords over `docs` documents with
/// `per_doc` keywords per document on average.
pub fn synthetic(kw: usize, docs: usize, per_doc: usize, rng: &mut StdRng) -> (Vec<(String, Vec<u32>)>, usize) {
    let weights: Vec<f64> = (1..=kw).map(|r| 1.0 / r as f64).collect();
    let total: f64 = weights.iter().sum();
    let cdf: Vec<f64> = weights.iter().scan(0.0, |acc, w| { *acc += w / total; Some(*acc) }).collect();
    let mut mm: Vec<Vec<u32>> = vec![vec![]; kw];
    for d in 1..=docs as u32 {
        let k = rng.gen_range(1..=2 * per_doc);
        let mut chosen = HashSet::new();
        for _ in 0..k {
            let u: f64 = rng.gen();
            let i = cdf.partition_point(|&c| c < u).min(kw - 1);
            if chosen.insert(i) {
                mm[i].push(d);
            }
        }
    }
    (mm.into_iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(i, v)| (format!("w{i}"), v)).collect(), docs)
}

// ------------------------------------------------------------------ workload

pub struct Workload {
    pub mm_full: Vec<(String, Vec<u32>)>,
    pub lens: HashMap<u32, usize>,
    pub docs: Vec<u32>,
    pub doc_kw: HashMap<u32, Vec<String>>,
    pub nb: usize,
    pub default_len: usize,
    /// `--trace`: a timestamped event log replayed in order (see `load_trace`)
    pub trace: Option<Trace>,
}

// ------------------------------------------------------------------ traces

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceOp {
    Ins,
    Edit,
    Del,
}

/// One event of a trace. Keywords are indices into `Trace::names`.
#[derive(Clone, Debug)]
pub struct TraceEvent {
    pub t: i64,
    pub op: TraceOp,
    pub doc: u32,
    pub owner: u32,
    pub len: usize,
    pub add: Vec<u32>,
    pub rem: Vec<u32>,
}

pub struct Trace {
    /// For full-history runs the trace stays on disk. Only the dictionary
    /// sizing statistics, and live state at the cutoff are retained.
    pub history: Option<history::History>,
    pub names: Vec<String>,
    pub events: Vec<TraceEvent>,
    /// events applied at setup (the rest are replayed)
    pub setup_events: usize,
    /// keyword -> documents after the setup events
    pub setup_mm: Vec<(String, Vec<u32>)>,
    /// document -> keyword indices after the setup events
    pub setup_kws: HashMap<u32, Vec<u32>>,
    /// document chunks written by the replayed events (new documents and new versions)
    pub replay_doc_bytes: Vec<usize>,
    /// every document the trace creates, at its largest length (sizes the
    /// version records of a log snapshot)
    pub max_len: HashMap<u32, usize>,
}

/// Read a trace: tab-separated lines `t op doc owner len added removed`, with
/// op one of ins / edit / del, `added` and `removed` comma-separated keywords
/// (an insert lists all its keywords; a delete none: all current postings of
/// the document get tombstones); lines starting with '#' are comments. Events
/// must be in time order. The first `build_frac` of the events (or those with
/// t <= `build_until`) form the setup state.
///
/// The resulting workload: `docs`/`lens`/`doc_kw` describe the setup state;
/// `mm_full` holds, per keyword, one entry per posting the whole trace appends
/// (it sizes ValMap; `all_kw` comes from it).
pub fn load_trace(path: &str, build_frac: f64, build_until: Option<i64>, max_events: usize, default_len: usize) -> Workload {
    use std::io::BufRead;
    // A bounded evaluation may read a prefix of a multi-terabyte history.
    let text = std::io::BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("trace {path}: {e}")));
    let mut names: Vec<String> = Vec::new();
    let mut ix: HashMap<String, u32> = HashMap::new();
    let mut intern = |w: &str, names: &mut Vec<String>| -> u32 {
        if let Some(&i) = ix.get(w) {
            return i;
        }
        let i = names.len() as u32;
        names.push(w.to_string());
        ix.insert(w.to_string(), i);
        i
    };
    let mut events = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.unwrap_or_else(|e| panic!("trace {path}: {e}"));
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 5, "trace {path} line {}: expected t op doc owner len [added removed]", ln + 1);
        let op = match f[1] {
            "ins" => TraceOp::Ins,
            "edit" => TraceOp::Edit,
            "del" => TraceOp::Del,
            x => panic!("trace {path} line {}: unknown op {x}", ln + 1),
        };
        let list = |k: usize, names: &mut Vec<String>, intern: &mut dyn FnMut(&str, &mut Vec<String>) -> u32| -> Vec<u32> {
            f.get(k).map(|x| x.split(',').filter(|w| !w.is_empty()).map(|w| intern(w, names)).collect()).unwrap_or_default()
        };
        let add = list(5, &mut names, &mut intern);
        let rem = list(6, &mut names, &mut intern);
        events.push(TraceEvent {
            t: f[0].parse().expect("trace time"),
            op,
            doc: f[2].parse().expect("trace doc"),
            owner: f[3].parse().unwrap_or(0),
            len: f[4].parse().expect("trace len"),
            add,
            rem,
        });
        if max_events > 0 && events.len() >= max_events {
            break;
        }
    }
    for w in events.windows(2) {
        assert!(w[0].t <= w[1].t, "trace {path}: events are not in time order");
    }
    let setup_events = match build_until {
        Some(tu) => events.partition_point(|e| e.t <= tu),
        None => (build_frac * events.len() as f64) as usize,
    };
    // run the whole trace on plain sets: the setup state, and every posting appended
    let mut cur: HashMap<u32, (usize, Vec<u32>)> = HashMap::new();
    let mut appends: Vec<Vec<u32>> = vec![Vec::new(); names.len()];
    let mut setup_kws = HashMap::new();
    let mut setup_lens = HashMap::new();
    let mut replay_doc_bytes = Vec::new();
    let mut max_len: HashMap<u32, usize> = HashMap::new();
    for (i, e) in events.iter().enumerate() {
        if e.op != TraceOp::Del {
            let l = max_len.entry(e.doc).or_insert(0);
            *l = (*l).max(e.len);
        }
        if i == setup_events {
            for (&d, (l, ws)) in &cur {
                setup_kws.insert(d, ws.clone());
                setup_lens.insert(d, *l);
            }
        }
        let alive = cur.contains_key(&e.doc);
        match (e.op, alive) {
            (TraceOp::Del, false) => {}
            (TraceOp::Del, true) => {
                let (_, ws) = cur.remove(&e.doc).unwrap();
                for w in ws {
                    appends[w as usize].push(e.doc);
                }
            }
            (_, false) => {
                let mut ws = Vec::new();
                for &w in &e.add {
                    if !ws.contains(&w) {
                        ws.push(w);
                        appends[w as usize].push(e.doc);
                    }
                }
                if !ws.is_empty() {
                    cur.insert(e.doc, (e.len, ws));
                    if i >= setup_events {
                        replay_doc_bytes.push(e.len);
                    }
                }
            }
            (_, true) => {
                let st = cur.get_mut(&e.doc).unwrap();
                st.0 = e.len;
                for &w in &e.add {
                    if !st.1.contains(&w) {
                        st.1.push(w);
                        appends[w as usize].push(e.doc);
                    }
                }
                for &w in &e.rem {
                    if let Some(p) = st.1.iter().position(|&x| x == w) {
                        st.1.swap_remove(p);
                        appends[w as usize].push(e.doc);
                    }
                }
                if i >= setup_events {
                    replay_doc_bytes.push(e.len);
                }
            }
        }
    }
    if setup_events == events.len() {
        for (&d, (l, ws)) in &cur {
            setup_kws.insert(d, ws.clone());
            setup_lens.insert(d, *l);
        }
    }
    let mut setup_mm: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&d, ws) in &setup_kws {
        for &w in ws {
            setup_mm.entry(w).or_default().push(d);
        }
    }
    let mut setup_mm: Vec<(String, Vec<u32>)> = setup_mm
        .into_iter()
        .map(|(w, mut ids)| {
            ids.sort_unstable();
            (names[w as usize].clone(), ids)
        })
        .collect();
    setup_mm.sort_by(|a, b| a.0.cmp(&b.0));
    let mut mm_full: Vec<(String, Vec<u32>)> =
        appends.into_iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(w, v)| (names[w].clone(), v)).collect();
    mm_full.sort_by(|a, b| a.0.cmp(&b.0));
    let mut docs: Vec<u32> = setup_kws.keys().copied().collect();
    docs.sort_unstable();
    let doc_kw = setup_kws.iter().map(|(&d, ws)| (d, ws.iter().map(|&w| names[w as usize].clone()).collect())).collect();
    let nb = docs.len();
    Workload {
        mm_full,
        lens: setup_lens,
        docs,
        doc_kw,
        nb,
        default_len,
        trace: Some(Trace { names, events, setup_events, setup_mm, setup_kws, replay_doc_bytes, max_len, history: None }),
    }
}

pub fn workload(a: &Args, rng: &mut StdRng) -> Workload {
    if a.b("trace") {
        assert!(a.u("scale", 1) <= 1, "--scale is not supported with --trace");
        if a.b("stream-trace") {
            return history::load(a);
        }
        let bu = if a.b("build-until") { Some(a.s("build-until", "0").parse::<i64>().expect("--build-until")) } else { None };
        return load_trace(&a.s("trace", ""), a.f("build-frac", 0.8), bu, a.u("max-events", 0), a.u("default-doc-len", 4096));
    }
    let (mm_full, lens) = if a.b("data") {
        load_data(&a.s("data", ""))
    } else {
        let sp = a.list("synthetic", "20000,100000,40");
        let (mm, _) = synthetic(sp[0], sp[1], sp[2], rng);
        (mm, HashMap::new())
    };
    let mut doc_kw: HashMap<u32, Vec<String>> = HashMap::new();
    for (w, ids) in &mm_full {
        for &id in ids {
            doc_kw.entry(id).or_default().push(w.clone());
        }
    }
    let mut docs: Vec<u32> = doc_kw.keys().copied().collect();
    docs.sort_unstable();
    if a.s("order", "fileid") == "random" {
        docs.shuffle(rng);
    }
    let maxd = a.u("max-docs", 0);
    if maxd > 0 && docs.len() > maxd {
        docs.truncate(maxd);
    }
    let keep: HashSet<u32> = docs.iter().copied().collect();
    let mm_full: Vec<(String, Vec<u32>)> = mm_full
        .into_iter()
        .map(|(w, ids)| (w, ids.into_iter().filter(|i| keep.contains(i)).collect::<Vec<_>>()))
        .filter(|(_, v)| !v.is_empty())
        .collect();
    doc_kw.retain(|d, _| keep.contains(d));
    let nb = (a.f("build-frac", 0.8) * docs.len() as f64) as usize;
    let wl = Workload { mm_full, lens, docs, doc_kw, nb, default_len: a.u("default-doc-len", 4096), trace: None };
    let shared = match a.s("scale-mode", "disjoint").as_str() {
        "disjoint" => false,
        "shared" => true,
        x => panic!("--scale-mode shared|disjoint, got {x}"),
    };
    scale_workload(wl, a.u("scale", 1).max(1), shared)
}

/// `--scale k`: k copies of the corpus. Copy c renames document id to
/// `id + c * (max id + 1)`. `--scale-mode disjoint` (default) also renames
/// keyword w to `w~c` (copy 0 keeps the original names), so keywords,
/// postings, documents and DocMap chunks grow k-fold with the same
/// per-keyword statistics (vocabulary linear in the corpus: the worst case).
/// `--scale-mode shared` keeps the keywords: kappa stays fixed and every
/// keyword's volume (and so its chunks, and mu) grows k-fold. The document order
/// interleaves the copies round-robin (d1 of every copy, then d2, ...), so
/// the setup holds all copies of the first `nb` documents and the replay
/// interleaves the k operation streams: each keyword sees appends at the same
/// rate per original document, and appends per original document scale by k.
pub fn scale_workload(wl: Workload, k: usize, shared: bool) -> Workload {
    if k == 1 {
        return wl;
    }
    let off = wl.docs.iter().copied().max().unwrap_or(0) as u64 + 1;
    assert!(off * k as u64 <= u32::MAX as u64, "--scale {k}: document ids do not fit in u32");
    let cid = |id: u32, c: usize| (id as u64 + c as u64 * off) as u32;
    let cname = |w: &str, c: usize| if c == 0 || shared { w.to_string() } else { format!("{w}~{c}") };
    let mut mm_full = Vec::with_capacity(if shared { wl.mm_full.len() } else { wl.mm_full.len() * k });
    if shared {
        // one list per keyword: every copy's ids, ascending
        for (w, ids) in &wl.mm_full {
            mm_full.push((w.clone(), (0..k).flat_map(|c| ids.iter().map(move |&i| cid(i, c))).collect::<Vec<_>>()));
        }
    } else {
        for c in 0..k {
            for (w, ids) in &wl.mm_full {
                mm_full.push((cname(w, c), ids.iter().map(|&i| cid(i, c)).collect::<Vec<_>>()));
            }
        }
    }
    let names: HashSet<&str> = mm_full.iter().map(|(w, _)| w.as_str()).collect();
    assert_eq!(names.len(), mm_full.len(), "--scale: a renamed keyword collides with an existing one");
    let mut lens = HashMap::with_capacity(wl.lens.len() * k);
    for (&id, &l) in &wl.lens {
        for c in 0..k {
            lens.insert(cid(id, c), l);
        }
    }
    // setup: all copies of the first nb documents. Replay: round-robin over the
    // copies; in shared mode copy c replays the original stream rotated by
    // c R / k, so the k copies of one document are not adjacent and a window of
    // A appends sees as many distinct documents (and so keywords) as at k = 1,
    // drawn from k parts of the corpus (with adjacent copies a window would hold
    // only A / k distinct documents and shrink kappa_A)
    let (setup, replay) = wl.docs.split_at(wl.nb);
    let r = replay.len().max(1);
    let mut docs: Vec<u32> = setup.iter().flat_map(|&d| (0..k).map(move |c| cid(d, c))).collect();
    for i in 0..replay.len() {
        for c in 0..k {
            let j = if shared { (i + c * r / k) % r } else { i };
            docs.push(cid(replay[j], c));
        }
    }
    let mut doc_kw = HashMap::with_capacity(wl.doc_kw.len() * k);
    for (&d, ws) in &wl.doc_kw {
        for c in 0..k {
            doc_kw.insert(cid(d, c), ws.iter().map(|w| cname(w, c)).collect::<Vec<_>>());
        }
    }
    Workload { mm_full, lens, docs, doc_kw, nb: wl.nb * k, default_len: wl.default_len, trace: None }
}

pub fn log_cfg(a: &Args, wl: &Workload) -> LogCfg {
    let bucket = a.u("bucket-bytes", 8192);
    let pb = a.u("posting-bytes", 40);
    let slot_over = crate::uokvs::NONCE + crate::uokvs::META + crate::uokvs::CHECK;
    let val_len = bucket - slot_over;
    let c = val_len / pb;
    let evict = evict_of(&a.s("evict", "bfs"));
    // design default: BFS with alpha = 20 (with sigma = 16; Theorem intro-bfs)
    let alpha = a.u("alpha", 20);
    // ValMap: canonical chunks of the full dataset, inflated by --mu-factor
    // a trace's mm_full already holds every posting it appends (tombstones included)
    let del = if wl.trace.is_some() { 0.0 } else { a.f("del-frac", 0.02) + a.f("docdel-frac", 0.002) * 40.0 };
    let chunks: usize = wl
        .mm_full
        .iter()
        .map(|(_, ids)| ((ids.len() as f64 * (1.0 + del)).ceil() as usize + c - 1) / c)
        .sum();
    let history = wl.trace.as_ref().and_then(|tr| tr.history.as_ref());
    let chunks = if let Some(h) = history {
        // A rebuild folds tombstones. Between rebuilds allow one extra
        // posting per append, and one partial chunk per keyword.
        let period = a.u("val-every", a.u("major-every", 1_000_000));
        let extra = if period == 0 { h.writes } else { period.min(h.writes) };
        wl.mm_full.len() + (h.peak_postings + extra).div_ceil(c)
    } else { chunks };
    let mu_of = |mf: f64| ((mf * chunks as f64).ceil() as usize).max(64);
    let mu_val = match a.s("val-mu", "auto").as_str() {
        "auto" => mu_of(a.f("mu-factor", if history.is_some() { 2.25 } else { 2.0 })),
        x => parse_num(x) as usize,
    };
    // public ValMap rebuild size: ceil(0.46 mu) of the reuse-mode table (keep
    // mode, --no-reuse, takes mu at --reuse-mu-factor, default 2.0, so its
    // larger table absorbs the fillers and superseded chunks of an epoch)
    let val_cap = match a.s("val-cap", "auto").as_str() {
        "auto" => {
            let mu_r = if a.b("no-reuse") { mu_of(a.f("reuse-mu-factor", 2.0)) } else { mu_val };
            (a.f("val-cap-frac", 0.46) * mu_r as f64).ceil() as usize
        }
        x => parse_num(x) as usize,
    };
    let doc_row = a.u("doc-row", 1024);
    let doc_chunks: usize = wl
        .docs
        .iter()
        .map(|d| ((wl.lens.get(d).copied().unwrap_or(wl.default_len) + doc_row - 1) / doc_row).max(1))
        .sum();
    let mut edits = a.f("upd-frac", 0.02) * wl.doc_kw.values().map(|v| v.len()).sum::<usize>() as f64 * (1.0 - a.f("build-frac", 0.8));
    let mut avg = doc_chunks as f64 / wl.docs.len().max(1) as f64;
    if let Some(tr) = &wl.trace {
        // the chunks of every document and version the replay writes
        edits = tr.replay_doc_bytes.iter().map(|&l| ((l + doc_row - 1) / doc_row).max(1)).sum::<usize>() as f64;
        avg = 1.0;
    }
    if let Some(h) = history {
        // The measured peak already includes every document at the cutoff.
        // Count just the additional rows beyond the base once.
        edits = h.peak_rows.checked_sub(doc_chunks).expect("base exceeds measured peak") as f64;
    }
    let mut doc_rows = ((doc_chunks as f64 + edits * avg) * (1.0 + a.f("doc-spare", 0.2))).ceil() as usize + 64;
    // public cap on live DocMap chunks at a repack / rebuild: the expected
    // content (all documents of the data set + edits) without the spare rows,
    // so a repack leaves doc_rows - doc_live_cap ~ doc-spare * doc_live_cap + 64
    // never-written rows
    let doc_live_cap = match a.s("doc-live-cap", "auto").as_str() {
        "auto" => (doc_chunks as f64 + edits * avg).ceil() as usize,
        x => parse_num(x) as usize,
    };
    if history.is_some() {
        // Repacking leaves exactly doc_rows - doc_live_cap virgin rows.
        // Even the largest revision must fit immediately after a repack.
        let largest = wl.trace.as_ref().unwrap().max_len.values().max().copied().unwrap_or(0).div_ceil(doc_row);
        doc_rows = doc_rows.max(doc_live_cap.checked_add(largest.max(1)).expect("DocMap row overflow"));
        assert!(doc_rows <= u32::MAX as usize, "DocMap needs more than 32-bit row indices");
    }
    let stateless = a.b("stateless");
    let policy = match a.s("policy", "batched").as_str() {
        // stateless clients: every batch commits everything pending (theta = 1),
        // so the pending stash stays below 2B and VolMap is refreshed per batch
        "batched" if stateless => {
            let b = a.u("b", 100);
            let k = match a.s("k", "auto").as_str() {
                "auto" => b + b / 8,
                x => parse_num(x) as usize,
            };
            Policy::Batched { b, k, theta: a.u("theta", 1).max(1), age: usize::MAX / 4 }
        }
        "batched" => {
            // recommended schedule: large batches, flush a keyword once a full chunk is pending
            let b = a.u("b", 10_000);
            let theta = a.u("theta", c).max(1);
            let k = match a.s("k", "auto").as_str() {
                "auto" => (3 * b + 2 * theta - 1) / (2 * theta) + 2,
                // dry run: batches serve all due work (k_measure); K is a placeholder
                "measure" => 1,
                x => parse_num(x) as usize,
            };
            // log budget: --age in batches, or --age-appends A (= A / B batches;
            // every posting is then committed within A appends unless K overflows)
            let age = match (a.s("age-appends", "").as_str(), a.s("age", "inf").as_str()) {
                ("", "inf") => usize::MAX / 4,
                ("", x) => parse_num(x) as usize,
                (x, _) => {
                    let ap = parse_num(x) as usize;
                    assert!(ap >= b && ap % b == 0, "--age-appends {ap} must be a positive multiple of --b {b}");
                    ap / b
                }
            };
            Policy::Batched { b, k, theta, age }
        }
        "perop" => Policy::Batched { b: 1, k: 1, theta: a.u("theta", c / 2).max(1), age: usize::MAX / 4 },
        "rebuild" => Policy::Rebuild { r: a.u("r", 100_000) },
        x => panic!("--policy batched|perop|rebuild, got {x}"),
    };
    let doc_layout = match a.s("doc-layout", if stateless { "fixed" } else { "rows" }).as_str() {
        "rows" => DocLayout::Rows,
        "cuckoo" => DocLayout::Cuckoo,
        "fixed" => DocLayout::Fixed,
        x => panic!("--doc-layout rows|cuckoo|fixed, got {x}"),
    };
    assert!(!stateless || doc_layout == DocLayout::Fixed, "--stateless needs --doc-layout fixed (clients keep no version records)");
    let pend_pad = match &policy {
        Policy::Batched { b, .. } => 2 * b,
        _ => 0,
    };
    // public number of version records in a log snapshot: those of every
    // document of the data set at its original length, plus --ver-spare
    // (default 10%) headroom for edits, plus 64
    let record_body = a.u("record-body", pb.max(40));
    let rpr = ((record_body - 8) / 4).max(1);
    let ver_cap = match a.s("ver-cap", "auto").as_str() {
        "auto" => {
            let recs: usize = match doc_layout {
                // a trace: every document it ever creates, at its largest length
                DocLayout::Rows if wl.trace.is_some() => wl.trace.as_ref().unwrap().max_len.values()
                    .map(|&l| {
                        let n = ((l + doc_row - 1) / doc_row).max(1);
                        (n + rpr - 1) / rpr
                    })
                    .sum(),
                DocLayout::Rows => wl
                    .docs
                    .iter()
                    .map(|d| {
                        let n = ((wl.lens.get(d).copied().unwrap_or(wl.default_len) + doc_row - 1) / doc_row).max(1);
                        (n + rpr - 1) / rpr
                    })
                    .sum(),
                DocLayout::Cuckoo if wl.trace.is_some() => wl.trace.as_ref().unwrap().max_len.len(),
                DocLayout::Cuckoo => wl.docs.len(),
                DocLayout::Fixed => 0,
            };
            if recs == 0 { 0 } else { (recs as f64 * (1.0 + a.f("ver-spare", 0.1))).ceil() as usize + 64 }
        }
        x => parse_num(x) as usize,
    };
    // fixed DocMap layout: version-map slots per epoch (one per edit or
    // removal): 1.2 x the expected edits and removals between scheduled rebuilds
    // E_V (ValMap rebuild period): --major-every, or its alias --val-every
    let major_every = a.u("val-every", a.u("major-every", 1_000_000));
    let val_every = match policy {
        Policy::Rebuild { r } => r,
        Policy::Batched { .. } => major_every,
    };
    // E_L (log compaction period): default E_V, i.e. every log compaction is a
    // ValMap rebuild (10^6 by default; 0 = never)
    let log_every = match a.s("log-every", "auto").as_str() {
        "auto" => val_every,
        x => parse_num(x) as usize,
    };
    assert!(
        val_every == 0 || log_every == 0 || val_every % log_every == 0,
        "--major-every (E_V = {val_every}) must be a multiple of --log-every (E_L = {log_every})"
    );
    let coupled = log_every == 0 || log_every == val_every;
    // P̂, posting records in every log snapshot. auto: 0 when every log
    // compaction is a ValMap rebuild (nothing is pending then); otherwise
    // E_V, the safe public bound (pending postings <= appends since the last
    // ValMap rebuild < E_V), which is large: give --pend-cap N, e.g. from a
    // dry run with --pend-cap measure (eval_all.sh does that).
    let (pend_cap, pend_measure) = match a.s("pend-cap", "auto").as_str() {
        "auto" if coupled => (0, false),
        "auto" if val_every > 0 => (val_every, false),
        "auto" => panic!("--log-every {log_every} without ValMap rebuilds (--major-every 0) needs --pend-cap N (or --pend-cap measure for a dry run)"),
        "measure" => (0, true),
        x => (parse_num(x) as usize, false),
    };
    let vmap_pad = match a.s("vmap-pad", "auto").as_str() {
        "auto" => {
            let e = if major_every > 0 { major_every } else { 1_000_000 };
            (1.2 * (a.f("upd-frac", 0.02) + a.f("docdel-frac", 0.002)) * e as f64).ceil() as usize + 64
        }
        x => parse_num(x) as usize,
    };
    let k_measure = matches!(policy, Policy::Batched { .. }) && a.s("k", "auto") == "measure";
    let tparams = |mu: usize, val_len: usize, sigma: usize| Params {
        mu,
        p: 1,
        s: a.u("s", 4),
        alpha,
        sigma,
        evict,
        disc: disc_of(&a.s("disc", "paper")),
        bfs_max_branch: a.u("branch", 2),
        bfs_max_depth: a.u("depth", 64),
        val_len,
    };
    LogCfg {
        val: tparams(mu_val, val_len, a.u("sigma", 16)),
        posting_bytes: pb,
        policy,
        major_every,
        log_every,
        pend_cap,
        pend_measure,
        k_measure,
        // --age-appends: phased deadlines; --age (batches): the unphased rule
        age_phased: a.b("age-appends"),
        doc_layout,
        doc: tparams(((a.f("doc-mu-factor", 2.0) * (doc_chunks as f64 + edits * avg)).ceil() as usize).max(64), doc_row, a.u("doc-sigma", 64)),
        doc_row_bytes: doc_row,
        doc_rows,
        record_body,
        kw_pad: wl.mm_full.len(),
        reuse_freed: !a.b("no-reuse"),
        stateless,
        pend_pad,
        val_cap,
        doc_live_cap,
        doc_repack_below: a.u("doc-repack-below", 0),
        ver_cap,
        vmap_pad,
    }
}

// ------------------------------------------------------------------ replay

/// Operation mix and sampling of the replay (`design` flags).
pub struct ReplayOpts {
    pub del_frac: f64,
    pub upd_frac: f64,
    pub docdel_frac: f64,
    pub search_every: usize,
    pub snap_every: usize,
    /// stop after this many log appends (0 = replay everything)
    pub max_appends: usize,
}

impl ReplayOpts {
    pub fn from_args(a: &Args) -> Self {
        ReplayOpts {
            del_frac: a.f("del-frac", 0.02),
            upd_frac: a.f("upd-frac", 0.02),
            docdel_frac: a.f("docdel-frac", 0.002),
            search_every: a.u("search-every", 5000),
            snap_every: a.u("snap-every", 5000),
            max_appends: a.u("max-appends", 0),
        }
    }
}

/// Reference multimap and document sets the replay keeps next to the structure.
pub struct ReplayState {
    pub refmm: HashMap<String, Vec<u32>>,
    pub live_docs: Vec<u32>,
    pub deleted: HashSet<u32>,
}

impl ReplayState {
    /// The state after setup with the first `wl.nb` documents.
    pub fn after_setup(wl: &Workload, mm_build: &[(String, Vec<u32>)]) -> Self {
        ReplayState { refmm: mm_build.iter().cloned().collect(), live_docs: wl.docs[..wl.nb].to_vec(), deleted: HashSet::new() }
    }
}

/// What the replay reports to its caller.
pub enum Event<'a> {
    /// one owner action and the owner's time for it
    Action { act: Action, owner_ms: f64 },
    /// a sampling point for searches (the reference multimap is current)
    Search { refmm: &'a HashMap<String, Vec<u32>> },
    /// a sampling point for state snapshots
    Snap,
}

/// The setup multimap (documents `wl.docs[..wl.nb]`) and all keywords.
pub fn setup_multimap(wl: &Workload) -> (Vec<(String, Vec<u32>)>, Vec<String>) {
    if let Some(tr) = &wl.trace {
        return (tr.setup_mm.clone(), wl.mm_full.iter().map(|(w, _)| w.clone()).collect());
    }
    let build: HashSet<u32> = wl.docs[..wl.nb].iter().copied().collect();
    let mm_build: Vec<(String, Vec<u32>)> = wl
        .mm_full
        .iter()
        .map(|(w, ids)| (w.clone(), ids.iter().copied().filter(|i| build.contains(i)).collect::<Vec<_>>()))
        .filter(|(_, v)| !v.is_empty())
        .collect();
    let all_kw: Vec<String> = wl.mm_full.iter().map(|(w, _)| w.clone()).collect();
    (mm_build, all_kw)
}

/// Replay the documents after setup: every keyword of a document is one
/// insert, followed with probability `del_frac` by a posting delete of a
/// random keyword, `upd_frac` by a document edit, `docdel_frac` by a document
/// removal. Emits a snapshot and a search point before the replay, every
/// `snap_every` / `search_every` appends, and at the end (the search only if
/// the structure did not halt). Returns the replay time in seconds (without
/// the final snapshot and search).
pub fn replay<F>(
    m: &mut MkseLog,
    wl: &Workload,
    all_kw: &[String],
    o: &ReplayOpts,
    st: &mut ReplayState,
    rng: &mut StdRng,
    mut f: F,
) -> f64
where
    F: FnMut(Event, &mut MkseLog, &mut StdRng),
{
    if let Some(tr) = &wl.trace {
        return replay_trace(m, tr, o, st, rng, f);
    }
    f(Event::Snap, m, rng);
    if !m.halted {
        f(Event::Search { refmm: &st.refmm }, m, rng);
    }
    let t_replay = Instant::now();
    let (mut last_snap, mut last_search) = (0usize, 0usize);
    // a structure that halted already at setup (stash overflow of its Encode) replays nothing
    let replay_docs = if m.halted { &wl.docs[..0] } else { &wl.docs[wl.nb..] };
    'replay: for &d in replay_docs {
        let len = wl.lens.get(&d).copied().unwrap_or(wl.default_len);
        for w in wl.doc_kw[&d].clone() {
            if o.max_appends > 0 && m.total_appends >= o.max_appends {
                st.live_docs.push(d);
                break 'replay;
            }
            let t = Instant::now();
            let act = m.insert(&w, d, len, rng);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            f(Event::Action { act, owner_ms: ms }, m, rng);
            if m.halted {
                break 'replay;
            }
            st.refmm.entry(w).or_default().push(d);
            let r: f64 = rng.gen();
            if r < o.del_frac {
                let w2 = &all_kw[rng.gen_range(0..all_kw.len())];
                if let Some(list) = st.refmm.get_mut(w2) {
                    if !list.is_empty() {
                        let id = list.remove(rng.gen_range(0..list.len()));
                        let t = Instant::now();
                        let act = m.delete_posting(w2, id, rng);
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        f(Event::Action { act, owner_ms: ms }, m, rng);
                        if m.halted {
                            break 'replay;
                        }
                    }
                }
            } else if r < o.del_frac + o.upd_frac && !st.live_docs.is_empty() {
                let id = *st.live_docs.choose(rng).unwrap();
                let base = wl.lens.get(&id).copied().unwrap_or(wl.default_len) as f64;
                let nl = (base * rng.gen_range(0.5..1.5)).max(1.0) as usize;
                let t = Instant::now();
                let act = m.update_doc(id, nl, rng);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                f(Event::Action { act, owner_ms: ms }, m, rng);
                if m.halted {
                    break 'replay;
                }
            } else if r < o.del_frac + o.upd_frac + o.docdel_frac && !st.live_docs.is_empty() {
                let k = rng.gen_range(0..st.live_docs.len());
                let id = st.live_docs.swap_remove(k);
                let t = Instant::now();
                let act = m.delete_doc(id, rng);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                f(Event::Action { act, owner_ms: ms }, m, rng);
                if m.halted {
                    break 'replay;
                }
                st.deleted.insert(id);
                // the reference lists holding id are those of its keywords (setup
                // and replay postings both come from doc_kw); scanning every list
                // would cost O(all postings) per removal, quadratic under --scale
                for w in &wl.doc_kw[&id] {
                    if let Some(list) = st.refmm.get_mut(w) {
                        list.retain(|x| *x != id);
                    }
                }
            }
            if m.total_appends - last_snap >= o.snap_every {
                last_snap = m.total_appends;
                f(Event::Snap, m, rng);
            }
            if m.total_appends - last_search >= o.search_every {
                last_search = m.total_appends;
                f(Event::Search { refmm: &st.refmm }, m, rng);
            }
        }
        st.live_docs.push(d);
    }
    let replay_s = t_replay.elapsed().as_secs_f64();
    f(Event::Snap, m, rng);
    if !m.halted {
        f(Event::Search { refmm: &st.refmm }, m, rng);
    }
    replay_s
}

/// Replay the events of a trace after its setup prefix, in order: an insert
/// adds every keyword (a document already alive is treated as an edit); an
/// edit writes a new version of the document, then inserts its added keywords
/// and deletes its removed ones; a delete removes the document (its postings
/// get tombstones). Search and snapshot points as in `replay`.
fn replay_trace<F>(m: &mut MkseLog, tr: &Trace, o: &ReplayOpts, st: &mut ReplayState, rng: &mut StdRng, mut f: F) -> f64
where
    F: FnMut(Event, &mut MkseLog, &mut StdRng),
{
    f(Event::Snap, m, rng);
    if !m.halted {
        f(Event::Search { refmm: &st.refmm }, m, rng);
    }
    let t_replay = Instant::now();
    let (mut last_snap, mut last_search) = (0usize, 0usize);
    let mut cur: HashMap<u32, Vec<u32>> = tr.setup_kws.clone();
    // position of each document in its keyword's reference list (O(1) removal)
    let mut pos: HashMap<(u32, u32), usize> = HashMap::new();
    let widx: HashMap<&str, u32> = tr.names.iter().enumerate().map(|(i, w)| (w.as_str(), i as u32)).collect();
    for (w, ids) in &st.refmm {
        let wi = widx[w.as_str()];
        for (k, &d) in ids.iter().enumerate() {
            pos.insert((wi, d), k);
        }
    }
    let ref_add = |st: &mut ReplayState, pos: &mut HashMap<(u32, u32), usize>, wi: u32, d: u32| {
        let list = st.refmm.entry(tr.names[wi as usize].clone()).or_default();
        pos.insert((wi, d), list.len());
        list.push(d);
    };
    let ref_rem = |st: &mut ReplayState, pos: &mut HashMap<(u32, u32), usize>, wi: u32, d: u32| {
        if let Some(k) = pos.remove(&(wi, d)) {
            let list = st.refmm.get_mut(&tr.names[wi as usize]).unwrap();
            list.swap_remove(k);
            if k < list.len() {
                pos.insert((wi, list[k]), k);
            }
        }
    };
    macro_rules! act {
        ($e:expr) => {{
            let t = Instant::now();
            let act = $e;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            f(Event::Action { act, owner_ms: ms }, m, rng);
            if m.halted {
                break;
            }
        }};
    }
    use std::borrow::Cow;
    let events: Box<dyn Iterator<Item = Cow<'_, TraceEvent>> + '_> = match &tr.history {
        Some(h) => Box::new(h.iter(&tr.names).map(Cow::Owned)),
        None => Box::new(tr.events[tr.setup_events..].iter().map(Cow::Borrowed)),
    };
    let mut processed = 0;
    for e in events {
        if o.max_appends > 0 && m.total_appends >= o.max_appends {
            break;
        }
        if m.halted { break; }
        processed += 1;
        let alive = cur.contains_key(&e.doc);
        match (e.op, alive) {
            (TraceOp::Del, false) => {}
            (TraceOp::Del, true) => {
                act!(m.delete_doc(e.doc, rng));
                for w in cur.remove(&e.doc).unwrap() {
                    ref_rem(st, &mut pos, w, e.doc);
                }
                st.deleted.insert(e.doc);
            }
            (_, false) => {
                let mut ws: Vec<u32> = Vec::new();
                for &w in &e.add {
                    if ws.contains(&w) {
                        continue;
                    }
                    act!(m.insert(&tr.names[w as usize], e.doc, e.len, rng));
                    ws.push(w);
                    ref_add(st, &mut pos, w, e.doc);
                }
                if m.halted {
                    break;
                }
                if !ws.is_empty() {
                    cur.insert(e.doc, ws);
                    st.live_docs.push(e.doc);
                    st.deleted.remove(&e.doc);
                }
            }
            (_, true) => {
                act!(m.update_doc(e.doc, e.len, rng));
                for &w in &e.add {
                    if cur[&e.doc].contains(&w) {
                        continue;
                    }
                    act!(m.insert(&tr.names[w as usize], e.doc, e.len, rng));
                    cur.get_mut(&e.doc).unwrap().push(w);
                    ref_add(st, &mut pos, w, e.doc);
                }
                if m.halted {
                    break;
                }
                for &w in &e.rem {
                    let Some(p) = cur[&e.doc].iter().position(|&x| x == w) else { continue };
                    act!(m.delete_posting(&tr.names[w as usize], e.doc, rng));
                    cur.get_mut(&e.doc).unwrap().swap_remove(p);
                    ref_rem(st, &mut pos, w, e.doc);
                }
                if m.halted {
                    break;
                }
            }
        }
        if m.total_appends - last_snap >= o.snap_every {
            last_snap = m.total_appends;
            f(Event::Snap, m, rng);
        }
        if m.total_appends - last_search >= o.search_every {
            last_search = m.total_appends;
            f(Event::Search { refmm: &st.refmm }, m, rng);
        }
    }
    let replay_s = t_replay.elapsed().as_secs_f64();
    if let Some(h) = &tr.history {
        let suffix = h.events - tr.setup_events;
        eprintln!("history replayed {processed}/{suffix} events, halted={}", m.halted);
        assert!(!m.halted && (o.max_appends > 0 || processed == suffix), "incomplete history replay");
    }
    f(Event::Snap, m, rng);
    if !m.halted {
        f(Event::Search { refmm: &st.refmm }, m, rng);
    }
    replay_s
}
