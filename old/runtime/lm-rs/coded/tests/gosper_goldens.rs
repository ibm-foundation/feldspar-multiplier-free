//! The Rust Gosper port against the Python Gosper engine's own outputs
//! (reference/gosper/gen_rust_goldens.py → tests/gosper_goldens.tsv):
//! encode digits, G14 sums, unit products — digit-for-digit.
use fcs_coded_attn::gosper::{add, encode, unit_mul, BStr, Twist};

fn digs(s: &str) -> Vec<u8> {
    if s.is_empty() { Vec::new() } else { s.split(',').map(|d| d.parse().unwrap()).collect() }
}
fn q(f: &[&str]) -> [i64; 4] {
    [f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()]
}
/// python strings are LSD-first at low 0 and may carry leading zeros; compare normalized
fn norm(d: Vec<u8>) -> BStr {
    BStr { digs: d, low: 0 }.normalize()
}

#[test]
fn python_engine_goldens() {
    let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gosper_goldens.tsv")).unwrap();
    let tw = Twist::new();
    let (mut n_enc, mut n_add, mut n_mul) = (0, 0, 0);
    for line in txt.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "enc" => {
                let want = norm(digs(f[5]));
                assert_eq!(encode(q(&f[1..5])), want, "enc {line}");
                n_enc += 1;
            }
            "add" => {
                let want = norm(digs(f[9]));
                let got = add(&encode(q(&f[1..5])), &encode(q(&f[5..9])));
                assert_eq!(got, want, "add {line}");
                n_add += 1;
            }
            "mul" => {
                let u: usize = f[1].parse().unwrap();
                let want = norm(digs(f[6]));
                let got = unit_mul(&tw, u, &encode(q(&f[2..6])));
                assert_eq!(got, want, "mul {line}");
                n_mul += 1;
            }
            _ => panic!("unknown golden kind {}", f[0]),
        }
    }
    eprintln!("gosper goldens: {n_enc} enc, {n_add} add, {n_mul} unit-mul cases digit-identical to the Python engine");
    assert!(n_enc >= 300 && n_add >= 300 && n_mul >= 300);
}
