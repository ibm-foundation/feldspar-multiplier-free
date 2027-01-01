//! The narrow-width i64 glue sum must be bit-identical to the i128
//! sum_round_once wherever narrow_glue_i64() holds (val_width <= 15).
//! Pure arithmetic — laptop-safe, no model.
use fcs_coded_attn::profile::{set_val_width, sum_round_once, sum_round_once_i64, Dy};

struct L(u64);
impl L { fn n(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1); self.0 } }

#[test]
fn i64_equals_i128_at_narrow_width() {
    for p in [8u32, 12, 15] {
        set_val_width(p).unwrap();
        let mut r = L(0xABCDEF ^ p as u64);
        for _ in 0..20000 {
            let n = 1 + (r.n() % 512) as usize;   // dot length up to 512
            let mut ti: Vec<(i128, i32)> = Vec::with_capacity(n);
            let mut tj: Vec<(i64, i32)> = Vec::with_capacity(n);
            for _ in 0..n {
                // two width-p balanced mantissas -> product, random exps
                let a = ((r.n() % (1 << p)) as i64) - (1 << (p - 1));
                let b = ((r.n() % (1 << p)) as i64) - (1 << (p - 1));
                let ea = ((r.n() % 61) as i32) - 30;
                let eb = ((r.n() % 61) as i32) - 30;
                let prod = a * b;                  // <= 30 bits at p=15
                ti.push((prod as i128, ea + eb));
                tj.push((prod, ea + eb));
            }
            let want = sum_round_once(&ti);
            let got = sum_round_once_i64(&tj);
            assert!(want.m == got.m && want.e == got.e,
                "width {p}: i128 ({},{}) != i64 ({},{})", want.m, want.e, got.m, got.e);
        }
    }
    let _ = Dy::zero();
    set_val_width(62).unwrap();
}
