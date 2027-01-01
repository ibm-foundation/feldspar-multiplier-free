//! Speed of the Gosper string datapath: one GEMV row of D columns
//! (D/4 chunks) with random C2 codewords against ~L-digit activation
//! strings. Prints digit-steps and wall time per row, and the projection
//! for a 3.15 B-weight model. Measured on whatever machine runs it.
use fcs_coded_attn::gosper::*;
use fcs_coded_attn::{value_d, Codebook, rate_class};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2560);
    let ldig: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    let rows: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let tw = Twist::new();
    let cb = Codebook::new(rate_class("C2").unwrap()).unwrap();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    // activations: D/4 chunk strings of ~ldig random digits at low = -ldig+6
    let nch = d / 4;
    let xs: Vec<BStr> = (0..nch).map(|_| {
        let digs: Vec<u8> = (0..ldig).map(|_| (rnd() % 4) as u8).collect();
        BStr { digs, low: -(ldig as i64) + 6 }.normalize()
    }).collect();
    // one row of random codewords with a row exponent
    let chunks: Vec<([i64; 4], i64)> = (0..nch).map(|_| {
        let sym = cb.syms[(rnd() as usize) % cb.len()];
        (value_d(&sym), -8 + sym.o as i64)
    }).collect();
    let t0 = Instant::now();
    let mut y = None;
    for _ in 0..rows {
        y = Some(gemv_row(&tw, &chunks, &xs));
    }
    let dt_ref = t0.elapsed().as_secs_f64() / rows as f64;
    let ctx = GemvCtx::new();
    let t0 = Instant::now();
    let mut y2 = None;
    for _ in 0..rows * 8 {
        y2 = Some(ctx.gemv_row(&chunks, &xs));
    }
    let dt = t0.elapsed().as_secs_f64() / (rows * 8) as f64;
    let (y, y2) = (y.unwrap(), y2.unwrap());
    let low = y.low.min(y2.low);
    assert_eq!(y.value_at(low), y2.value_at(low), "fast row != reference row");
    println!("reference (allocating) row: {:.3} ms; fast (one accumulator, one carry chain): {:.3} ms  [{:.0}x]", dt_ref * 1e3, dt * 1e3, dt_ref / dt);
    println!("row: D={d} ({nch} chunks), act strings ~{ldig} digits, C2 codewords: {:.3} ms/row; result {} digits, carry max norm² {}",
             dt * 1e3, y.digs.len(), max_carry_norm2());
    let weights_3b = 3.15e9f64;
    let rows_3b = weights_3b / d as f64;
    println!("projection (single thread, this machine): 3.15 B weights = {:.0} rows of {d} -> {:.0} s/token; ÷64 threads -> {:.1} s/token",
             rows_3b, rows_3b * dt, rows_3b * dt / 64.0);
}
