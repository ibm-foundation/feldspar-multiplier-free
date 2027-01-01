//! Rust sum_round_once (variant B: align-once / exact-int-accumulate /
//! round-once) vs the Python generating reference
//! (reference/v3/fspec3/profile.py::sum_round_once →
//! tests/sum_round_once_goldens.tsv), bit for bit, at widths 15/30/62.
//! Own integration-test binary ON PURPOSE: it switches the global
//! val_width, which must never race the width-62 tests in other
//! binaries (cargo runs test binaries sequentially).
use fcs_coded_attn::profile::{set_val_width, sum_round_once};

#[test]
fn python_reference_sum_goldens() {
    let txt = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"), "/tests/sum_round_once_goldens.tsv")).unwrap();
    let mut n = 0;
    for line in txt.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f[0], "sum");
        let p: u32 = f[1].parse().unwrap();
        set_val_width(p).unwrap();
        let terms: Vec<(i128, i32)> = f[2].split(',').map(|t| {
            let (m, e) = t.split_once(':').unwrap();
            (m.parse().unwrap(), e.parse().unwrap())
        }).collect();
        let got = sum_round_once(&terms);
        let (wm, we): (i128, i32) = (f[3].parse().unwrap(), f[4].parse().unwrap());
        assert!(got.m == wm && got.e == we,
            "width {p} line {n}: got ({},{}) want ({wm},{we})", got.m, got.e);
        n += 1;
    }
    set_val_width(62).unwrap();
    assert_eq!(n, 135, "vector count");
}
