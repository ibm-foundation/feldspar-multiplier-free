import torch, codec

def run():
    torch.manual_seed(0)
    # ladder containment
    assert codec.LEVEL_MASKS[0].sum() == 9 and codec.LEVEL_MASKS[1].sum() == 57 and codec.LEVEL_MASKS[2].sum() == codec.NCODES
    assert (codec.LEVEL_MASKS[1] | codec.LEVEL_MASKS[0]).equal(codec.LEVEL_MASKS[1]), "L0 ⊄ L1"
    # truncation is a projection: idempotent, lands in level, identity on level members
    codes = torch.arange(codec.NCODES)
    for L in range(3):
        t = codec.truncate(codes, L)
        assert codec.LEVEL_MASKS[L][t].all(), f"truncate({L}) left level"
        assert codec.truncate(t, L).equal(t), f"truncate({L}) not idempotent"
        members = torch.nonzero(codec.LEVEL_MASKS[L]).squeeze(1)
        assert codec.truncate(members, L).equal(members), f"truncate({L}) moves members"
    # assignment optimality vs brute force on random chunks
    x = torch.randn(512, 4)
    a = codec.assign(x, 2)
    d_all = torch.cdist(x, codec.CB)
    assert (d_all.gather(1, a[:, None]).squeeze(1) <= d_all.min(1).values + 1e-6).all()
    # coarse assignment == fine assignment then truncate? (not required, but measure agreement)
    a0 = codec.assign(x, 0); agr = (codec.truncate(a, 0) == a0).float().mean()
    print(f"codec OK: {codec.NCODES} codes, {codec.bits_per_weight():.3f} bpw, "
          f"L-sizes 9/57/{codec.NCODES}, coarse-assign vs truncate agreement {agr:.2f}")

if __name__ == "__main__":
    run()
