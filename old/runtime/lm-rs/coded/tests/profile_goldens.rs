//! Rust production procedures vs the Python generating reference
//! (reference/v3/fspec3/profile.py → tests/profile_goldens.tsv): Appendix B
//! constants and procedure outputs, bit for bit.
use fcs_coded_attn::profile::{Dy, Tables};
fn dy(m: &str, e: &str) -> Dy {
    Dy { m: m.parse::<i128>().unwrap(), e: -e.parse::<i32>().unwrap() }
}
fn eq(a: &Dy, b: &Dy) -> bool { a.norm() == b.norm() }

#[test]
fn python_reference_goldens() {
    let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/profile_goldens.tsv")).unwrap();
    let t = Tables::new();
    let (mut nc, mut nr, mut ns, mut np) = (0, 0, 0, 0);
    for line in txt.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "c" => { let k: usize = f[1].parse().unwrap(); assert!(eq(&t.c[k - 1], &dy(f[2], f[3])), "c_{k}"); nc += 1; }
            "r" => { let j: usize = f[1].parse().unwrap(); assert!(eq(&t.recip[j], &dy(f[2], f[3])), "recip seed {j}"); nr += 1; }
            "s" => { let j: usize = f[1].parse().unwrap(); assert!(eq(&t.rsqrt[j], &dy(f[2], f[3])), "rsqrt seed {j}"); ns += 1; }
            "recip" | "rsqrt" | "exp2" | "silu2" => {
                let m: i64 = f[1].parse().unwrap(); let e: i64 = f[2].parse().unwrap();
                let x = Dy { m: m as i128, e: e as i32 };
                let want = dy(f[3], f[4]);
                let got = match f[0] { "recip" => t.recip(&x), "rsqrt" => t.rsqrt(&x), "exp2" => t.exp2(&x), _ => t.silu2(&x) };
                assert!(eq(&got, &want), "{} of {m}·2^{e}: got {:?} want {:?}", f[0], got.norm(), want.norm());
                np += 1;
            }
            _ => panic!("unknown golden kind"),
        }
    }
    eprintln!("profile goldens: {nc} constants, {nr}+{ns} seeds, {np} procedure outputs bit-identical to the Python reference");
    assert!(nc == 64 && nr == 256 && ns == 256 && np >= 30);
}
