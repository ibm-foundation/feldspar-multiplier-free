//! Dump the exact core's dyadic-attention ground truth for the GPU
//! kernel probes: Tables constants + softmax2 / exp2 / recip vectors,
//! produced by the SERVING implementation (never hand-transcribed).
//! Serving config: FC_GLUE_INT=1 (align_once, spec v4.11) set here.
//! Output: plain text on stdout —
//!   CONST w=.. k=..
//!   C i m e / RECIP i m e / RSQRT i m e
//!   EXP2 m_in e_in m_out e_out
//!   ROW n  |  S m e (xn)  |  W m e (xn)   (softmax2 in/out pairs)

use fcs_coded_attn::profile::{Dy, Tables};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo + 1) as u64)) as i64
    }
}

fn dump_dy(tag: &str, d: &Dy) {
    println!("{} {} {}", tag, d.m, d.e);
}

fn main() {
    std::env::set_var("FC_GLUE_INT", "1"); // serving reduce_order=align_once
    // narrow serving width — the banked serving config (D8/v4.11 rows)
    fcs_coded_attn::profile::set_val_width(15).expect("val_width 15");
    let tab = Tables::new();
    println!("CONST w={} nc={} nrecip={} nrsqrt={} val_width={}",
             tab.w, tab.c.len(), tab.recip.len(), tab.rsqrt.len(),
             fcs_coded_attn::profile::val_width());
    for (i, d) in tab.c.iter().enumerate() {
        println!("C {} {} {}", i, d.m, d.e);
    }
    for (i, d) in tab.recip.iter().enumerate() {
        println!("RECIP {} {} {}", i, d.m, d.e);
    }
    for (i, d) in tab.rsqrt.iter().enumerate() {
        println!("RSQRT {} {} {}", i, d.m, d.e);
    }

    let mut rng = Rng(0x2545F4914F6CDD1D);
    // standalone exp2 vectors: arguments in the post-max-subtraction
    // band (<= 0, moderate magnitude) + edges (0, exact integers,
    // single-bit fractions, deep fractions)
    let mut exp2_cases: Vec<Dy> = vec![
        Dy { m: 0, e: 0 },
        Dy { m: -1, e: 0 },
        Dy { m: -1, e: -1 },
        Dy { m: -1, e: -40 },
        Dy { m: -3, e: -1 },
        Dy { m: -((1i128 << 39) + 1), e: -39 },
    ];
    for _ in 0..200 {
        let e = rng.range(-40, -1) as i32;
        let mag = 1i128 << rng.range(1, 45);
        let m = -(rng.range(1, i64::MAX) as i128 % mag + 1);
        exp2_cases.push(Dy { m, e }.renorm());
    }
    for x in &exp2_cases {
        let y = tab.exp2(x);
        println!("EXP2 {} {} {} {}", x.m, x.e, y.m, y.e);
    }

    // softmax2 rows: random dyadic scores + adversarial (max ties,
    // large spread, len 1, all-equal)
    let mut emit_row = |s: &Vec<Dy>| {
        let w = tab.softmax2(s);
        print!("ROW {} |", s.len());
        for d in s { print!(" {} {}", d.m, d.e); }
        print!(" |");
        for d in &w { print!(" {} {}", d.m, d.e); }
        println!();
    };
    for case in 0..4 {
        for _ in 0..30 {
            let n = match case {
                0 => rng.range(2, 64) as usize,
                1 => rng.range(2, 16) as usize,
                2 => 1usize,
                _ => rng.range(2, 8) as usize,
            };
            let mut row: Vec<Dy> = (0..n).map(|_| {
                let e = rng.range(-30, 4) as i32;
                let m = rng.range(-(1i64 << 40), 1i64 << 40) as i128;
                Dy { m, e }.renorm()
            }).collect();
            if case == 1 {
                // force a tie at the max
                let mx = row.iter().copied()
                    .reduce(|a, b| if b.cmp(&a) == std::cmp::Ordering::Greater { b } else { a })
                    .unwrap();
                row[0] = mx;
            }
            if case == 3 {
                let v = row[0];
                for r in row.iter_mut() { *r = v; }
            }
            emit_row(&row);
        }
    }

    // FULL HEAD vectors: q, k[t], v[t] as Dy vectors at val_width;
    // scores = sum_round_once(raw q*k products).shl(ALOG); weights =
    // softmax2(scores); out[d] = sum_round_once(raw w*v products).
    // COMPOSITION CAVEAT (recorded): dot_dy/av_sum are private to the
    // engine crate; this mirrors their glue_int bodies (4 lines around
    // the public sum_round_once) — the port-level parity gate is the
    // end-to-end authority.
    use fcs_coded_attn::profile::sum_round_once;
    const ALOG: i64 = -6;
    let mut dy_rand = |rng: &mut Rng| {
        let e = rng.range(-6, 2) as i32;
        let m = rng.range(-(1 << 15) + 1, (1 << 15) - 1) as i128;
        Dy { m, e }.renorm()
    };
    for _ in 0..12 {
        let dh = 8usize;
        let t_len = rng.range(2, 24) as usize;
        let q: Vec<Dy> = (0..dh).map(|_| dy_rand(&mut rng)).collect();
        let kv: Vec<(Vec<Dy>, Vec<Dy>)> = (0..t_len).map(|_| {
            ((0..dh).map(|_| dy_rand(&mut rng)).collect(),
             (0..dh).map(|_| dy_rand(&mut rng)).collect())
        }).collect();
        let scores: Vec<Dy> = kv.iter().map(|(k, _)| {
            let terms: Vec<(i128, i32)> = q.iter().zip(k)
                .map(|(x, y)| (x.m * y.m, x.e + y.e)).collect();
            sum_round_once(&terms).shl(ALOG)
        }).collect();
        let w = tab.softmax2(&scores);
        let out: Vec<Dy> = (0..dh).map(|d| {
            let terms: Vec<(i128, i32)> = (0..t_len)
                .map(|t| (w[t].m * kv[t].1[d].m, w[t].e + kv[t].1[d].e))
                .collect();
            sum_round_once(&terms)
        }).collect();
        print!("HEAD {} {} {} |", dh, t_len, ALOG);
        for d in &q { print!(" {} {}", d.m, d.e); }
        print!(" |");
        for (k, v) in &kv {
            for d in k { print!(" {} {}", d.m, d.e); }
            for d in v { print!(" {} {}", d.m, d.e); }
        }
        print!(" |");
        for d in &scores { print!(" {} {}", d.m, d.e); }
        print!(" |");
        for d in &w { print!(" {} {}", d.m, d.e); }
        print!(" |");
        for d in &out { print!(" {} {}", d.m, d.e); }
        println!();
    }
}
