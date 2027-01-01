//! Encoder cost, measured: N random head vectors of length DH at CLASS.
//!   cargo run --release --example enc_bench [N] [DH] [CLASS]
use fcs_coded_attn::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let dh: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let cls = a.get(3).cloned().unwrap_or_else(|| "C2".into());
    let enc = Encoder::new(rate_class(&cls).unwrap()).unwrap();
    let mut s: u64 = 0x1234_5678_9ABC_DEF1;
    let mut xs = Vec::new();
    for _ in 0..n {
        let v: Vec<f32> = (0..dh)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / 8388608.0 - 1.0
            })
            .collect();
        xs.push(v);
    }
    let mut out = vec![Chunk::ZERO; dh / 4];
    let t0 = std::time::Instant::now();
    let mut acc = 0i64;
    for v in &xs {
        acc += enc.encode(v, &mut out) as i64;
    }
    let dt = t0.elapsed();
    println!(
        "{n} vectors of {dh} at {cls} ({} codes): {:.3} ms/vector (checksum {acc})",
        enc.cb.len(),
        dt.as_secs_f64() * 1e3 / n as f64
    );
}
