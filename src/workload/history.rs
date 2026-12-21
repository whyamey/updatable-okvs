//! Materialize the live state at an event-count cutoff, then replay
//! the sorted TSV from disk, without retaining a copy of every revision.
use super::{Args, Trace, TraceEvent, TraceOp, Workload};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Seek, SeekFrom};

pub struct History {
    path: String,
    replay_offset: u64,
    pub events: usize,
    pub peak_rows: usize,
    pub peak_postings: usize,
    pub writes: usize,
}

fn events<'a>(
    path: &'a str,
    input: impl BufRead + 'a,
    mut keyword: impl FnMut(&str) -> u32 + 'a,
) -> impl Iterator<Item = TraceEvent> + 'a {
    let mut last = i64::MIN;
    input.lines().enumerate().filter_map(move |(i, line)| {
        let line = line.expect("read trace");
        if line.starts_with('#') || line.is_empty() {
            return None;
        }
        let n = i + 1;
        let mut cols = line.split('\t');
        let t = cols.next().unwrap().parse().expect("trace timestamp");
        assert!(t >= last, "trace {path} line {n} is out of order");
        last = t;
        let op = match cols.next() {
            Some("ins") => TraceOp::Ins,
            Some("edit") => TraceOp::Edit,
            Some("del") => TraceOp::Del,
            _ => panic!("bad operation in {path} line {n}"),
        };
        let doc = cols.next().expect("doc").parse().expect("trace doc");
        let owner = cols.next().expect("owner").parse().expect("trace owner");
        let len = cols.next().expect("len").parse().expect("trace len");
        let mut list = |x: Option<&str>| {
            x.unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .map(&mut keyword)
                .collect()
        };
        let add = list(cols.next());
        let rem = list(cols.next());
        assert!(
            cols.next().is_none(),
            "unexpected fields in {path} line {n}"
        );
        Some(TraceEvent {
            t,
            op,
            doc,
            owner,
            len,
            add,
            rem,
        })
    })
}

fn reader(path: &str) -> BufReader<std::fs::File> {
    BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("trace {path}: {e}")))
}

pub fn load(a: &Args) -> Workload {
    let fraction = a.f("build-frac", 0.8);
    assert!(
        (0.0..=1.0).contains(&fraction) && !a.b("build-until") && a.u("max-events", 0) == 0,
        "--stream-trace takes the complete trace and --build-frac between 0 and 1"
    );
    assert!(
        a.s("doc-layout", "rows") == "rows" && !a.b("stateless"),
        "streamed histories use DocMap rows"
    );
    let path = a.s("trace", "");
    let row = a.u("doc-row", 1024);
    let mut info = History {
        path: path.clone(),
        replay_offset: 0,
        events: 0,
        peak_rows: 0,
        peak_postings: 0,
        writes: 0,
    };
    let mut names = Vec::new();
    let mut dictionary = HashMap::new();
    let mut current = HashMap::<u32, (usize, usize)>::new();
    let mut max_len = HashMap::new();
    let (mut rows, mut postings) = (0usize, 0usize);
    for e in events(&path, reader(&path), |word| {
        if let Some(&wi) = dictionary.get(word) {
            return wi;
        }
        let wi = names.len() as u32;
        dictionary.insert(word.to_owned(), wi);
        names.push(word.to_owned());
        wi
    }) {
        info.events += 1;
        // The Wikimedia importer emits set differences and a deletion
        // before an article can be inserted again, including across shards.
        let prior = current.remove(&e.doc);
        assert_eq!(
            prior.is_none(),
            e.op == TraceOp::Ins,
            "invalid page transition for {} at event {}",
            e.doc,
            info.events
        );
        let (old_rows, old_count) = prior.unwrap_or_default();
        rows -= old_rows;
        postings -= old_count;
        if e.op == TraceOp::Del {
            info.writes += old_count;
            continue;
        }
        let chunks = e.len.div_ceil(row).max(1);
        assert!(
            chunks <= u16::MAX as usize,
            "article {} exceeds DocMap chunk count",
            e.doc
        );
        let count = old_count
            .checked_sub(e.rem.len())
            .expect("invalid keyword removals")
            + e.add.len();
        assert!(e.op != TraceOp::Ins || count > 0, "empty insert");
        info.writes += e.add.len() + e.rem.len();
        // The replay adds before removing, so include the transient peak.
        info.peak_postings = info.peak_postings.max(postings + old_count + e.add.len());
        current.insert(e.doc, (chunks, count));
        rows += chunks;
        postings += count;
        info.peak_rows = info.peak_rows.max(rows);
        let max = max_len.entry(e.doc).or_insert(0usize);
        *max = (*max).max(e.len);
    }
    assert!(info.events > 0 && !names.is_empty(), "empty history {path}");
    drop(current);
    // Count actual events, excluding comments and blank lines. A byte offset
    // avoids reprocessing the prefix during either dry or measured replay.
    let setup_events = (fraction * info.events as f64).floor() as usize;
    let mut input = reader(&path);
    let mut setup_kws = HashMap::<u32, Vec<u32>>::new();
    let mut lens = HashMap::new();
    for e in events(&path, &mut input, |word| dictionary[word]).take(setup_events) {
        if e.op == TraceOp::Del {
            setup_kws.remove(&e.doc).expect("delete of missing page");
            lens.remove(&e.doc);
        } else {
            lens.insert(e.doc, e.len);
            let words = setup_kws.entry(e.doc).or_default();
            if !e.rem.is_empty() {
                let remove: std::collections::HashSet<_> = e.rem.into_iter().collect();
                let before = words.len();
                words.retain(|w| !remove.contains(w));
                assert_eq!(
                    before - words.len(),
                    remove.len(),
                    "invalid keyword removals"
                );
            }
            words.extend(e.add);
        }
    }
    info.replay_offset = input.stream_position().expect("trace position");
    drop(dictionary);
    let mut docs: Vec<_> = setup_kws.keys().copied().collect();
    docs.sort_unstable();
    let mut by_word = HashMap::<u32, Vec<u32>>::new();
    for &id in &docs {
        for &w in &setup_kws[&id] {
            by_word.entry(w).or_default().push(id);
        }
    }
    let mut setup_mm: Vec<_> = by_word
        .into_iter()
        .map(|(w, ids)| (names[w as usize].clone(), ids))
        .collect();
    setup_mm.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    eprintln!(
        "history split base_events={setup_events} replay_events={} base_articles={}",
        info.events - setup_events,
        docs.len()
    );
    eprintln!(
        "history {path} events={} articles={} peak_rows={} peak_postings={}",
        info.events,
        max_len.len(),
        info.peak_rows,
        info.peak_postings
    );
    let mut mm_full: Vec<_> = names.iter().cloned().map(|w| (w, vec![])).collect();
    mm_full.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    Workload {
        mm_full,
        lens,
        nb: docs.len(),
        docs,
        doc_kw: HashMap::new(),
        default_len: a.u("default-doc-len", 4096),
        trace: Some(Trace {
            names,
            events: vec![],
            setup_events,
            setup_mm,
            setup_kws,
            replay_doc_bytes: vec![],
            max_len,
            history: Some(info),
        }),
    }
}

impl History {
    pub fn iter<'a>(&'a self, names: &'a [String]) -> impl Iterator<Item = TraceEvent> + 'a {
        let ix: HashMap<_, _> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i as u32))
            .collect();
        let mut input = reader(&self.path);
        input
            .seek(SeekFrom::Start(self.replay_offset))
            .expect("seek to history cutoff");
        events(&self.path, input, move |w| ix[w])
    }
}
