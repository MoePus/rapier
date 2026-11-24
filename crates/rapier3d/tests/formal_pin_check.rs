// Formal source pin: formal/RapierVerify/SourcePin.lean sha256:da3b3951e27dccf655eba0d40df8c9125cdd7634466410679f2c4f5f3d08cbe4
use std::{collections::BTreeMap, fs, path::Path};

fn sha256(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut data = input.to_vec();
    data.push(0x80);
    data.resize((data.len() + 8).next_multiple_of(64) - 8, 0);
    data.extend_from_slice(&(input.len() as u64 * 8).to_be_bytes());

    for block in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (slot, bytes) in w.iter_mut().zip(block.chunks_exact(4)) {
            *slot = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut work = state;
        for (k, w) in K.into_iter().zip(w) {
            let [a, b, c, d, e, f, g, h] = work;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(k)
                .wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            work = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (h, v) in state.iter_mut().zip(work) {
            *h = h.wrapping_add(v);
        }
    }
    state.iter().map(|h| format!("{h:08x}")).collect()
}

const FORMAL_SPEC: &str = "// Formal source pin:";
const TLA_SOURCE: &str = r"\* Formal source pin:";
const RUST_SOURCE: &str = "-- Rust-Source:";

fn headers<'a>(source: &'a str, marker: &str) -> (&'a str, &'a str) {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let mut body = source;
    while body.starts_with(marker) {
        body = body.split_once('\n').map_or("", |(_, rest)| rest);
    }
    source.split_at(source.len() - body.len())
}

fn block_comment_len(source: &[u8], open: &[u8], close: &[u8]) -> usize {
    let (mut i, mut depth) = (2, 1);
    while i < source.len() {
        if source[i..].starts_with(close) {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else if source[i..].starts_with(open) {
            depth += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    panic!("unterminated block comment");
}

fn token(source: &str, lean: bool) -> &str {
    if lean && source.starts_with('«') {
        return &source
            [..source.find('»').expect("unterminated quoted identifier") + '»'.len_utf8()];
    }
    if !lean && source.as_bytes()[0].is_ascii_digit() {
        let bytes = source.as_bytes();
        let mut i = 0;
        while bytes
            .get(i)
            .is_some_and(|b| b.is_ascii_digit() || *b == b'_')
        {
            i += 1;
        }
        if bytes.get(i) == Some(&b'.')
            && !source[i + 1..].starts_with(|c: char| c == '.' || c == '_' || c.is_alphabetic())
        {
            i += 1;
            while bytes
                .get(i)
                .is_some_and(|b| b.is_ascii_digit() || *b == b'_')
            {
                i += 1;
            }
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            i += 1;
            if matches!(bytes.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
        }
        let end = source[i..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(source.len() - i);
        return &source[..i + end];
    }
    let bare = if lean {
        source
    } else {
        source.strip_prefix(['b', 'c']).unwrap_or(source)
    };
    if let Some(raw) = bare.strip_prefix('r') {
        let hashes = raw.len() - raw.trim_start_matches('#').len();
        if let Some(body) = raw[hashes..].strip_prefix('"') {
            let close = format!("\"{}", &raw[..hashes]);
            let end = body.find(&close).expect("unterminated raw string") + close.len();
            return &source[..source.len() - body.len() + end];
        }
    }
    let mut chars = bare.char_indices();
    let quote = chars.next().map(|(_, c)| c);
    // An apostrophe before an identifier can introduce a Rust lifetime.
    let character = quote == Some('\'')
        && chars
            .clone()
            .next()
            .is_some_and(|(i, c)| c == '\\' || bare[i + c.len_utf8()..].starts_with('\''));
    if quote == Some('"') || character {
        while let Some((i, c)) = chars.next() {
            if c == '\\' {
                chars.next();
            } else if Some(c) == quote {
                return &source[..source.len() - bare.len() + i + 1];
            }
        }
        panic!("unterminated literal");
    }
    let first = source.chars().next().unwrap();
    if first.is_alphanumeric() || first == '_' {
        let end = source.find(|c: char| !(c.is_alphanumeric() || c == '_' || lean && c == '\''));
        return &source[..end.unwrap_or(source.len())];
    }
    &source[..first.len_utf8()]
}

fn needs_space(left: &str, right: &str, lean: bool) -> bool {
    let (a, b) = (
        left.chars().next_back().unwrap(),
        right.chars().next().unwrap(),
    );
    let word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '\'');
    if (word(a) || lean && a == '»') && (word(b) || lean && b == '«')
        || !lean && (a == '"' || a == '#') && word(b)
    {
        return true;
    }
    if matches!(left, "r" | "br" | "cr") && matches!(b, '#' | '"')
        || !lean && matches!(left, "b" | "c") && b == '"'
    {
        return true;
    }
    let pair = [left.as_bytes()[left.len() - 1], right.as_bytes()[0]];
    match &pair {
        b"->" | b"=>" | b"==" | b"!=" | b"<=" | b">=" | b"+=" | b"-=" | b"*=" | b"/=" | b"%="
        | b"^=" | b"&=" | b"|=" | b".=" | b"::" | b".." | b"<<" | b">>" | b"&&" | b"||" | b"//"
        | b"/*" | b"*/" | b"--" | b"##" | b"#\"" => true,
        b":=" | b"/-" | b"-/" | b"<-" | b"<|" | b"|>" | b"<;" | b";>" | b"<$" | b"$>" | b"<*"
        | b"*>" | b"++" => lean,
        _ => false,
    }
}

fn normalize(source: &str, lean: bool, tla: bool) -> String {
    let source = source.replace("\r\n", "\n");
    let mut rest = source.as_str();
    let (line, open, close) = if tla {
        (r"\*", "(*", "*)")
    } else if lean {
        ("--", "/-", "-/")
    } else {
        ("//", "/*", "*/")
    };
    let mut out = String::new();
    let mut previous = "";
    let mut after_token = rest;
    while !rest.is_empty() {
        let line_doc = !lean
            && !tla
            && (rest.starts_with("//!") || rest.starts_with("///") && !rest.starts_with("////"));
        let block_doc = !lean
            && !tla
            && (rest.starts_with("/*!")
                || rest.starts_with("/**")
                    && !rest.starts_with("/***")
                    && !rest.starts_with("/**/"));
        if rest.starts_with(line) && !line_doc {
            rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
        } else if rest.starts_with(open) && !block_doc {
            rest = &rest[block_comment_len(rest.as_bytes(), open.as_bytes(), close.as_bytes())..];
        } else if rest.starts_with([' ', '\t', '\n', '\r']) {
            rest = rest.trim_start_matches([' ', '\t', '\n', '\r']);
        } else {
            let next = if line_doc {
                &rest[..rest.find('\n').unwrap_or(rest.len())]
            } else if block_doc {
                &rest[..block_comment_len(rest.as_bytes(), open.as_bytes(), close.as_bytes())]
            } else {
                token(rest, lean)
            };
            let gap = &after_token[..after_token.len() - rest.len()];
            if (lean || tla) && (previous.is_empty() || gap.contains('\n')) {
                if !previous.is_empty() {
                    out.push('\n');
                }
                let indent = gap.rsplit('\n').next().unwrap();
                out.extend(indent.chars().map(|c| if c == '\t' { '\t' } else { ' ' }));
            } else if !previous.is_empty() && !gap.is_empty() && needs_space(previous, next, lean) {
                out.push(' ');
            }
            // Mark both ends so tokens on either side cannot extend a float.
            let float = !lean
                && !tla
                && next.as_bytes()[0].is_ascii_digit()
                && next.contains(['.', '+', '-']);
            if float {
                out.push('\0');
            }
            if tla
                && !previous.is_empty()
                && !gap.is_empty()
                && ((previous == r"\" && next.starts_with(char::is_alphabetic))
                    || matches!(
                        (previous, next),
                        ("[", "]")
                            | ("<", ">")
                            | ("/", "\\")
                            | ("\\", "/")
                            | ("~", ">")
                            | ("|", "-")
                    ))
            {
                out.push(' ');
            }
            out.push_str(next);
            if line_doc {
                out.push('\n');
            }
            if float {
                out.push('\0');
            }
            previous = next;
            rest = &rest[next.len()..];
            after_token = rest;
        }
    }
    if (lean || tla) && !previous.is_empty() {
        out.push('\n');
    }
    out
}

fn normalize_rust(source: &str) -> String {
    normalize(headers(source, FORMAL_SPEC).1, false, false)
}

fn normalize_lean(source: &str) -> String {
    normalize(headers(source, RUST_SOURCE).1, true, false)
}

const REQUIRED: &[(&str, &str)] = &[
    (
        "bindings/sable/sable_rapier/src/dispatcher.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/voxel_collider.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/lib.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/marten/src/level.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "src/geometry/broad_phase_bvh/mod.rs",
        "formal/tla/DeferredBvhSchedule.tla",
    ),
    (
        "src/pipeline/physics_pipeline/solve.rs",
        "formal/tla/DeferredBvhSchedule.cfg",
    ),
    (
        "src/geometry/narrow_phase/pair_update.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/geometry/narrow_phase/contacts.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "crates/rapier3d/tests/formal_pin_check.rs",
        "formal/RapierVerify/SourcePin.lean",
    ),
    (
        "src/pipeline/physics_pipeline/solve.rs",
        "formal/RapierVerify/DeferredBvhSchedule.lean",
    ),
    (
        "src/geometry/broad_phase_bvh/mod.rs",
        "formal/RapierVerify/DeferredBvhSchedule.lean",
    ),
    (
        "src/pipeline/physics_pipeline/solve.rs",
        "formal/tla/DeferredBvhSchedule.tla",
    ),
    (
        "src/pipeline/physics_pipeline/mod.rs",
        "formal/tla/DeferredBvhSchedule.tla",
    ),
    (
        "bindings/sable/sable_rapier/src/sparse.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/algo.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/buoyancy.rs",
        "formal/RapierVerify/SparseVoxelIndex.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/hooks.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/staged_island_solver/solve.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/staged_island_solver/worker.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/contact_constraint/contact_with_twist_friction.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/contact_constraint/contact_with_coulomb_friction.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/contact_constraint/contact_constraint_element.rs",
        "formal/RapierVerify/ContactStabilizationReuse.lean",
    ),
    (
        "src/dynamics/solver/joint_constraint/joint_velocity_constraint.rs",
        "formal/RapierVerify/JointRowVelocityFold.lean",
    ),
    (
        "src/dynamics/solver/joint_constraint/joint_constraints_set.rs",
        "formal/RapierVerify/JointRowVelocityFold.lean",
    ),
    (
        "src/dynamics/solver/solver_body.rs",
        "formal/RapierVerify/JointRowVelocityFold.lean",
    ),
    (
        "src/dynamics/solver/staged_island_solver/joints.rs",
        "formal/RapierVerify/JointRowVelocityFold.lean",
    ),
    (
        "src/dynamics/solver/joint_constraint/joint_constraint_builder.rs",
        "formal/RapierVerify/JointRowVelocityFold.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/joints.rs",
        "formal/RapierVerify/JointSyncEpoch.lean",
    ),
    (
        "bindings/sable/sable_rapier/src/rope.rs",
        "formal/RapierVerify/JointSyncEpoch.lean",
    ),
];

fn verify(files: &BTreeMap<String, String>, required: &[(&str, &str)]) -> Result<(), String> {
    let mut digests = BTreeMap::new();
    let mut pins = BTreeMap::new();
    for (path, source) in files {
        let rust = path.ends_with(".rs");
        let tla = path.ends_with(".tla") || path.ends_with(".cfg");
        let marker = if rust {
            FORMAL_SPEC
        } else if tla {
            TLA_SOURCE
        } else {
            RUST_SOURCE
        };
        let (head, body) = headers(source, marker);
        let normalized = normalize(body, !rust && !tla, tla);
        digests.insert(path.as_str(), sha256(normalized.as_bytes()));
        for line in head.lines() {
            let (target, hash) = line[marker.len()..]
                .strip_prefix(' ')
                .and_then(|s| s.rsplit_once(" sha256:"))
                .filter(|(target, hash)| {
                    (if path.ends_with(".rs") {
                        target.ends_with(".lean")
                            || target.ends_with(".tla")
                            || target.ends_with(".cfg")
                    } else {
                        target.ends_with(".rs")
                    }) && !target.contains('\\')
                        && hash.len() == 64
                        && hash
                            .bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                })
                .ok_or_else(|| format!("{path}: invalid pin: {line}"))?;
            if let Some(prior) = pins.insert((path.as_str(), target), hash) {
                if prior != hash {
                    return Err(format!(
                        "{path}: conflicting digests for {target}: {prior}, {hash}"
                    ));
                }
            }
        }
    }
    for (&(from, to), &expected) in &pins {
        let actual = digests.get(to).ok_or_else(|| {
            format!("{from}: missing pinned file {to}, expected sha256:{expected}")
        })?;
        if actual != expected {
            return Err(format!(
                "{from} -> {to}: expected sha256:{expected}, computed sha256:{actual}"
            ));
        }
        if !pins.contains_key(&(to, from)) {
            return Err(format!(
                "{to}: missing return pin to {from}, expected sha256:{}",
                digests[from]
            ));
        }
    }
    for &(from, to) in required {
        if !pins.contains_key(&(from, to)) {
            return Err(format!("missing required pin from {from} to {to}"));
        }
    }
    Ok(())
}

#[test]
fn required_pins_survive_header_removal() {
    let required = [("a.rs", "b.lean")];
    let mut files = BTreeMap::new();
    assert!(
        verify(&files, &required)
            .unwrap_err()
            .contains("missing required pin")
    );
    files.insert("a.rs".into(), "fn f() {}".into());
    files.insert("b.lean".into(), "example : True := trivial".into());
    assert!(
        verify(&files, &required)
            .unwrap_err()
            .contains("missing required pin")
    );
}

#[test]
fn decimal_point_belongs_to_literal() {
    assert_ne!(normalize_rust("1.0"), normalize_rust("1 . 0"));
    assert_ne!(normalize_rust("1.0"), normalize_rust("1. 0"));
    assert_eq!(normalize_rust("1 /* gap */ . 0"), normalize_rust("1 .0"));
    assert_eq!(normalize_rust("( 1.0 )"), normalize_rust("(1.0)"));
    assert_eq!(normalize_rust("0..3"), normalize_rust("0 .. 3"));
}

#[test]
fn repository_pins() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![root.join("src"), root.join("crates"), root.join("formal")];
    if root.join("bindings").try_exists().unwrap() {
        dirs.push(root.join("bindings"));
    }
    let mut files = BTreeMap::new();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                if entry.file_name() != ".lake" {
                    dirs.push(path);
                }
                continue;
            }
            let marker = match path.extension().and_then(|s| s.to_str()) {
                Some("rs") => FORMAL_SPEC,
                Some("lean") => RUST_SOURCE,
                Some("tla" | "cfg") => TLA_SOURCE,
                _ => continue,
            };
            let source =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            if !headers(&source, marker).0.is_empty() {
                let name = path
                    .strip_prefix(&root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace(std::path::MAIN_SEPARATOR, "/");
                files.insert(name, source);
            }
        }
    }
    verify(&files, REQUIRED).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn sha256_vectors() {
    let long = concat!(
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn",
        "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
    );
    for (input, digest) in [
        (
            "",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            long,
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ] {
        assert_eq!(sha256(input.as_bytes()), digest);
    }
}

#[test]
fn rust_trivia_and_token_boundaries() {
    let plain = "let x=1;";
    assert_eq!(
        normalize_rust("// heading\n//// divider\nlet/*a/*b*/c*/x \t=\r\n1 ; // tail"),
        plain
    );
    for (separate, joined) in [
        ("let x", "letx"),
        ("x - -y", "x --y"),
        ("- >", "->"),
        ("= =", "=="),
        ("/ / x", "// x"),
        ("/ *x*/", "/*x*/"),
        ("< <", "<<"),
        ("& &", "&&"),
        ("' a", "'a"),
        ("b \"x\"", "b\"x\""),
        ("\"s\" tag", "\"s\"tag"),
        ("r#\"\"# tag", "r#\"\"#tag"),
    ] {
        assert_ne!(
            normalize_rust(separate),
            normalize_rust(joined),
            "{separate}"
        );
    }
    assert_eq!(normalize_rust("a/*x*/b"), "a b");
    assert_eq!(normalize_rust("a-/*x*/>b"), "a- >b");
}

#[test]
fn multiline_literals_use_normalized_line_endings() {
    for (lean, tla) in [(false, false), (true, false), (false, true)] {
        assert_eq!(
            normalize("\"a\r\n b\"", lean, tla),
            normalize("\"a\n b\"", lean, tla)
        );
        assert_ne!(
            normalize("\"a\r\n b\"", lean, tla),
            normalize("\"a\nb\"", lean, tla)
        );
    }
}

#[test]
fn rust_doc_comments_contribute_to_the_digest() {
    for doc in [
        "/// one",
        "//! one",
        "/** one /* nested */ */",
        "/*! one */",
    ] {
        assert_ne!(
            normalize_rust(doc),
            normalize_rust(&doc.replace("one", "two"))
        );
        assert_ne!(normalize_rust(doc), normalize_rust(""));
    }
    for comment in ["//// one", "/* one */", "/**/", "/*** one */"] {
        assert_eq!(normalize_rust(comment), "");
    }
    assert_ne!(normalize_rust("/// a\nx"), normalize_rust("/// ax\n"));
}

#[test]
fn raw_identifier_requires_adjacent_tokens() {
    let raw = normalize_rust("m!(r#type)");
    for spaced in ["r # type", "r #type", "r# type", "r#/* gap */type"] {
        assert_ne!(raw, normalize_rust(&format!("m!({spaced})")));
    }
}

#[test]
fn rust_literals_and_lifetimes() {
    for lit in [
        r#""// fake \" /*""#,
        r#"b"/* \\ //""#,
        r#"c"// space""#,
        r##"r#"/* fake */"#"##,
        r##"br#"// fake"#"##,
        r###"cr##"x"# // y"##"###,
        r#"r"//""#,
        "'/'",
        "b'/'",
        r"'\''",
        r"b'\x2f'",
        r"'\u{2f}'",
        "'π'",
        "\"x\\\n  //literal\"",
    ] {
        assert_eq!(
            normalize_rust(&format!("( /* outer */ {lit} // end\n )")),
            format!("({lit})")
        );
    }
    assert_eq!(
        normalize_rust("&'a /*x*/ T, &'static str, &'_ T, 'a'"),
        "&'a T,&'static str,&'_ T,'a'"
    );
    assert_ne!(normalize_rust("'a"), normalize_rust("'a'"));
}

#[test]
fn lean_comments_and_layout() {
    let source = "example (x : Nat) : x = x := by\n  rfl\n";
    let decorated = "\r\n/-! docs /- nested -/ -/\r\nexample   (x: Nat) : x=x:=by -- tail\r\n  -- why\r\n\r\n  rfl\r\n";
    assert_eq!(normalize_lean(source), normalize_lean(decorated));
    assert_eq!(normalize_lean(" /-π-/ t"), "       t\n");
    assert_eq!(
        normalize_lean("f/- a\n/-b-/ -/ x\n --tail"),
        "f\n         x\n"
    );
    assert_eq!(normalize_lean(" \t-- nothing\n/- more -/"), "");
    assert_ne!(normalize_lean("\trfl"), normalize_lean(" rfl"));
    assert_ne!(
        normalize_lean("match n with\n| 0 => 1"),
        normalize_lean("match n with\n | 0 => 1")
    );
}

#[test]
fn lean_literals_and_token_boundaries() {
    for lit in [
        r#""-- fake""#,
        r#""/- fake -/""#,
        r#""\" --""#,
        "'a'",
        r"'\n'",
        r"'\''",
        "'λ'",
    ] {
        assert_eq!(
            normalize_lean(&format!("x := {lit} -- end")),
            format!("x:={lit}\n")
        );
    }
    let multiline = "\" -- a\n  /- b -/\n -- c \"";
    assert_eq!(
        normalize_lean(&format!("  {multiline}   ++ s\n    t")),
        format!("  {multiline}++s\n    t\n")
    );
    assert_eq!(normalize_lean("x - /- gap -/ -y"), "x- -y\n");
    assert_eq!(normalize_lean("x --y"), "x\n");
    assert_ne!(normalize_lean("fun x"), normalize_lean("funx"));
    assert_eq!(normalize_lean("f' /- x -/ α β"), "f' α β\n");
    assert_ne!(normalize_lean(": ="), normalize_lean(":="));
    assert_eq!(normalize_lean("def «x--/- y» := 1"), "def «x--/- y»:=1\n");
}

#[test]
fn reciprocal_pins_detect_unilateral_edits() {
    let rust = "fn f() -> u8 { 3 }";
    let lean = "theorem three : 3 = 3 := by\n  rfl";
    let rh = sha256(normalize_rust(rust).as_bytes());
    let lh = sha256(normalize_lean(lean).as_bytes());
    let rs = format!("\u{feff}{FORMAL_SPEC} b.lean sha256:{lh}\r\n{rust}");
    let ls = format!("\u{feff}{RUST_SOURCE} a.rs sha256:{rh}\r\n{lean}");
    let mut files = BTreeMap::from([("a.rs".into(), rs.clone()), ("b.lean".into(), ls.clone())]);
    assert_eq!(verify(&files, &[]), Ok(()));
    for (file, edit, expected) in [
        ("a.rs", rs.replace("{ 3 }", "{ 4 }"), &rh),
        ("b.lean", ls.replace("  rfl", "   rfl"), &lh),
        ("b.lean", ls.replace("  rfl", "  exact rfl"), &lh),
        ("b.lean", ls.replace("3 = 3", "4 = 4"), &lh),
    ] {
        let original = files.insert(file.into(), edit).unwrap();
        let error = verify(&files, &[]).unwrap_err();
        assert!(error.contains(file) && error.contains(expected), "{error}");
        files.insert(file.into(), original);
    }
}

#[test]
fn multiple_headers_and_missing_partners() {
    let rh = sha256(b"fn f(){}");
    let lh = sha256(b"example:True:=by trivial\n");
    let rs = format!(
        "\u{feff}{FORMAL_SPEC} x.lean sha256:{lh}\r\n{FORMAL_SPEC} y.lean sha256:{lh}\nfn f() {{}}"
    );
    let ls = format!(
        "{RUST_SOURCE} a.rs sha256:{rh}\n{RUST_SOURCE} b.rs sha256:{rh}\nexample : True := by trivial"
    );
    let mut files = BTreeMap::from([
        ("a.rs".into(), rs.clone()),
        ("b.rs".into(), rs),
        ("x.lean".into(), ls.clone()),
        ("y.lean".into(), ls.clone()),
    ]);
    assert_eq!(verify(&files, &[]), Ok(()));
    files.insert("y.lean".into(), ls.split_once('\n').unwrap().1.into());
    let error = verify(&files, &[]).unwrap_err();
    assert!(
        error.contains("missing return pin to a.rs") && error.contains(&rh),
        "{error}"
    );
    files.remove("y.lean");
    let error = verify(&files, &[]).unwrap_err();
    assert!(
        error.contains("missing pinned file y.lean") && error.contains(&lh),
        "{error}"
    );
}

#[test]
fn pin_header_syntax() {
    let hash = "a".repeat(64);
    for (path, hex) in [
        ("x.rs", hash.clone()),
        (r"formal\x.lean", hash.clone()),
        ("x.lean", hash.to_uppercase()),
        ("x.lean", hash[1..].into()),
    ] {
        let source = format!("{FORMAL_SPEC} {path} sha256:{hex}");
        assert!(
            verify(&BTreeMap::from([("a.rs".into(), source)]), &[])
                .unwrap_err()
                .contains("invalid pin")
        );
    }
    let header = format!("{FORMAL_SPEC} x.lean sha256:{hash}");
    assert_eq!(
        headers(&format!("{header}\n\n{header}"), FORMAL_SPEC).0,
        format!("{header}\n")
    );
    assert_eq!(normalize_rust(&header), "");
}
