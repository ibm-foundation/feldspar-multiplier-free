//! Dump exact-argmin encodings of deterministic random vectors, for the
//! codeword-for-codeword cross-check against fspec3.encode.encode_rows
//! (runtime/lm-rs/coded/xcheck_fspec3.py). Not a test by itself.
use fcs_coded_attn::*;

fn main() {
    let n_per_class: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545F4914F6CDD1D)
    };
    for cls in ["C0-", "C0", "C1", "C2", "C3"] {
        let enc = Encoder::new(rate_class(cls).unwrap()).unwrap();
        for _ in 0..n_per_class {
            let nch = 1 + (next() % 8) as usize;
            let ex = (next() % 17) as i32 - 10;
            let x: Vec<f32> = (0..4 * nch)
                .map(|_| {
                    let r = next();
                    if r & 15 == 0 {
                        0.0
                    } else {
                        (((r >> 4) % 2001) as i64 - 1000) as f32 * (2.0f32).powi(ex) / 37.0
                    }
                })
                .collect();
            let mut out = vec![Chunk::ZERO; nch];
            let e = enc.encode(&x, &mut out);
            let xs: Vec<String> = x.iter().map(|v| format!("{:.17e}", *v as f64)).collect();
            let ss: Vec<String> = out
                .iter()
                .map(|c| {
                    if c.sym.zero != 0 {
                        "Z".to_string()
                    } else {
                        let d: String =
                            (0..c.sym.tt as usize).map(|k| char::from(b'0' + c.sym.d[k])).collect();
                        format!("{},{},{},{}", c.sym.o, c.sym.t, c.sym.u, d)
                    }
                })
                .collect();
            println!("{cls}\t{e}\t{}\t{}", xs.join(" "), ss.join(" "));
        }
    }
}
