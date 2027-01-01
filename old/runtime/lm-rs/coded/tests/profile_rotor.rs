use fcs_coded_attn::profile::{rotor_apply, unit_power, Dy, Tables};
fn dy(m: &str, e: &str) -> Dy { Dy { m: m.parse::<i128>().unwrap(), e: -e.parse::<i32>().unwrap() } }
#[test]
fn rotor_and_softmax_goldens() {
    let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/profile_rotor_goldens.tsv")).unwrap();
    let t = Tables::new();
    for line in txt.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] == "rotor" {
            let (g, p): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
            let ch = [Dy { m: 3, e: -2 }, Dy { m: -5, e: -3 }, Dy { m: 7, e: -1 }, Dy { m: -1, e: -4 }];
            let r = rotor_apply(g, p, &ch);
            for i in 0..4 { assert_eq!(r[i].norm(), dy(f[3 + 2 * i], f[4 + 2 * i]).norm(), "rotor gen {g} p {p} coord {i}"); }
            assert_eq!(unit_power(g, p), f[11].parse::<usize>().unwrap(), "unit_power {g}^{p}");
        } else {
            let sc: Vec<Dy> = f[1].split(',').map(|s| { let (n, d): (&str, &str) = s.split_once('/').unwrap(); Dy { m: n.parse::<i128>().unwrap(), e: -d.parse::<i32>().unwrap() } }).collect();
            let w = t.softmax2(&sc);
            for (i, wi) in w.iter().enumerate() { assert_eq!(wi.norm(), dy(f[2 + 2 * i], f[3 + 2 * i]).norm(), "softmax weight {i} of {}", f[1]); }
        }
    }
}
