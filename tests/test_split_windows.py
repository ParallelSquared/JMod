"""--split_win template maths against an independent exact calculation.

Builds a two-entry fake library (one heavy-tagged peptide, one CAM peptide) with JMod's
own isotope expansion, places each precursor's M0 at a chosen spot in a 2 Th window, and checks
split_windows.build_templates: per peak, window-A and window-B intensities over the library
intensity must equal P(complement heavy count in [a-k, b-k]) computed by brute-force
convolution of natural abundances; the isolated envelope fractions must equal the precursor
envelope summed over the isolated isotopes.  Also checks build_joint_library's layout.

Run: python tests/test_split_windows.py
"""
import os, sys, types
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyteomics import mass
from src.mass_tags import massTag
import src.iso_functions as iso_f
from src.utils.frag_encoding import encode_frag_names
from src import split_windows as sw

ABUND = {'C': [0.9893, 0.0107], 'H': [0.999885, 0.000115], 'N': [0.99636, 0.00364],
         'O': [0.99757, 0.00038, 0.00205], 'S': [0.9499, 0.0075, 0.0425, 0.0, 0.0001]}
TAGC = {'C': 23, 'H': 30, 'N': 6, 'O': 7}
RES = {'G': (2, 3, 1, 1, 0), 'A': (3, 5, 1, 1, 0), 'S': (3, 5, 1, 2, 0), 'P': (5, 7, 1, 1, 0), 'V': (5, 9, 1, 1, 0),
       'T': (4, 7, 1, 2, 0), 'C': (3, 5, 1, 1, 1), 'L': (6, 11, 1, 1, 0), 'N': (4, 6, 2, 2, 0), 'E': (5, 7, 1, 3, 0),
       'K': (6, 12, 2, 1, 0), 'R': (6, 12, 4, 1, 0)}


def exact_env(comp, n=14):
    v = np.array([1.0])
    for e, c in zip('CHNOS', comp):
        for _ in range(int(c)):
            v = np.convolve(v, ABUND[e])[:n]
    out = np.zeros(n); out[:len(v)] = v
    return out


def residues(seq_spec):
    out = []
    for aa, mods in seq_spec:
        r = np.array(RES[aa], float)
        for m in mods:
            if m == 'tag':
                r += [TAGC['C'], TAGC['H'], TAGC['N'], TAGC['O'], 0]
            if m == 'cam':
                r += [2, 3, 1, 1, 0]
        out.append(r)
    return np.array(out)


tag = massTag(rules='nK', base_mass=502.21759732782, delta=[0.0], channel_names=['0'], name='HeavyTag',
              compositions={'0': mass.Composition(TAGC)})
peps = [
    # (mod_seq, residue spec, z, position of M0 inside its 2 Th window as fraction from the lower edge)
    ('S(HeavyTag-0)GEPLSTLAELNGK(HeavyTag-0)', [('S', ['tag'])] + [(a, []) for a in 'GEPLSTLAELNG'] + [('K', ['tag'])], 2, 0.85),
    ('ELVSC(UniMod:4)LR', [(a, []) for a in 'ELVS'] + [('C', ['cam'])] + [(a, []) for a in 'LR'], 2, 0.60),
    ('S(HeavyTag-0)GEPLSTLAELNGK(HeavyTag-0)', [('S', ['tag'])] + [(a, []) for a in 'GEPLSTLAELNG'] + [('K', ['tag'])], 3, 0.95),
]
H2O = np.array([0, 2, 0, 1, 0])
spec_mz, spec_int, codes, offs, lens, mod_seq, prec_z, mz0s = [], [], [], [], [], [], [], []
o = 0
for ms, spec, z, pos in peps:
    L = len(spec)
    frags = {}
    for k in (2, 4, L - 2):
        frags[f'b{k}_1'] = [200.0 + k, 1.0 + k]
        frags[f'y{k}_1'] = [300.0 + k, 2.0 + k]
    sp, names = iso_f.gen_isotopes_dict(ms, frags, tag, 4)
    spec_mz.append(sp[:, 0]); spec_int.append(sp[:, 1]); codes.append(encode_frag_names(names))
    offs.append(o); lens.append(len(sp)); o += len(sp)
    mod_seq.append(ms); prec_z.append(float(z))
    lo = 800.0 if z == 2 else 700.0
    mz0s.append(lo + 2.0 * pos)

lib = types.SimpleNamespace(
    mod_seq=np.array(mod_seq, dtype=object), prec_z=np.array(prec_z),
    spectrum_mz=np.concatenate(spec_mz), spectrum_int=np.concatenate(spec_int).astype(np.float32),
    frag_names_data=np.concatenate(codes).astype(np.int32),
    spectrum_offsets=np.array(offs, dtype=np.int64), spectrum_lengths=np.array(lens, dtype=np.int32),
    spectrum_perm=None, n_targets=len(peps))
scans = [types.SimpleNamespace(ms1window=np.array([lo, lo + 2.0])) for lo in np.arange(600.0, 1000.0, 2.0)]
rt_mz = np.column_stack([np.zeros(len(peps)), np.array(mz0s), np.full(len(peps), np.nan)])
ctx = sw.build_templates(lib, rt_mz, scans, [], tag, 0.4)
assert ctx is not None

ISO = 1.0033548
worst = 0.0
for e, (ms, spec, z, pos) in enumerate(peps):
    R = residues(spec)
    prec = R.sum(0) + H2O
    Pp = exact_env(prec)
    mz0 = mz0s[e]; lo = np.floor(mz0 / 2) * 2; hi = lo + 2
    jA = int(np.floor((hi - mz0) * z / ISO)); jB_hi = int(np.floor((hi + 2 - mz0) * z / ISO))
    fA, fB = Pp[:jA + 1].sum(), Pp[jA + 1:jB_hi + 1].sum()
    assert abs(ctx.f_A[e] - fA) < 1e-5 and abs(ctx.f_B[e] - fB) < 1e-5, (ms, ctx.f_A[e], fA, ctx.f_B[e], fB)
    assert ctx.has_B[e] == (fB >= 0.4)
    s, L = offs[e], lens[e]
    for p in range(s, s + L):
        c = int(lib.frag_names_data[p])
        t, ix, k = c & 7, (c >> 3) & 0xFF, (c >> 17) & 0xF
        frag = R[:ix].sum(0) if t == 0 else R[::-1][:ix].sum(0) + H2O
        Pc = np.cumsum(exact_env(prec - frag))
        a = Pc[jA - k] if jA - k >= 0 else 0.0
        b = (Pc[jB_hi - k] if jB_hi - k >= 0 else 0.0) - (Pc[jA - k] if jA - k >= 0 else 0.0)
        gotA = ctx.int_A[p] / lib.spectrum_int[p]
        gotB = ctx.int_B[p] / lib.spectrum_int[p]
        worst = max(worst, abs(gotA - a), abs(gotB - b))
        assert abs(gotA - a) < 1e-5 and abs(gotB - b) < 1e-5, (ms, p, k, gotA, a, gotB, b)
    print(f'{ms:42s} z={z} M0 at {pos:.2f} of window: f_A {fA:.3f} f_B {fB:.3f} (J_A={jA}) has_B={bool(ctx.has_B[e])}')
print(f'window factors match exact calculation (max abs diff {worst:.1e})')

# joint library layout: kinds 0..3 for entry 0
cand = np.array([0, 0, 0, 0], dtype=np.int64)
kind = np.array([0, 1, 2, 3], dtype=np.int8)
mz, it, cd, of, ln, tn, tno, tnl = sw.build_joint_library(cand, kind, lib.spectrum_mz, ctx.int_A, ctx.int_B,
                                                          lib.spectrum_offsets, lib.spectrum_lengths, ctx.codes, 10, sw.SCALE, sw.B_FLAG)
nA = int((ctx.int_A[:lens[0]] > 0).sum()); nB = int((ctx.int_B[:lens[0]] > 0).sum())
assert list(ln) == [nA, nA + nB, nB, nA], (list(ln), nA, nB)
seg = lambda i: slice(of[i], of[i] + ln[i])
assert np.all(mz[seg(0)] < 2e4) and np.all(mz[seg(3)] > 2e4)
assert np.all(mz[seg(1)][:nA] < 2e4) and np.all(mz[seg(1)][nA:] > 2e4)
assert np.all((cd[seg(1)][nA:] & sw.B_FLAG) != 0) and np.all((cd[seg(1)][:nA] & sw.B_FLAG) == 0)
assert np.all((cd[seg(2)] & sw.B_FLAG) != 0) and np.all(mz[seg(2)] < 2e4)
for i in range(4):
    top = it[seg(i)][tn[tno[i]:tno[i] + tnl[i]]]
    assert np.all(np.diff(top) <= 0) and tnl[i] == min(10, ln[i])
assert np.allclose(sw.unscale_mz(mz[seg(3)]), mz[seg(0)])
print('build_joint_library layout OK')

# soft (measured) transmission: factors = sum_j tau_j * P_complement(j - k)
trans = (-0.95, 0.10, 1.05, 0.20)
ctx2 = sw.build_templates(lib, rt_mz, scans, [], tag, 0.4, trans=trans)
worst = 0.0
for e, (ms, spec, z, pos) in enumerate(peps):
    R = residues(spec); prec = R.sum(0) + H2O; Pp = exact_env(prec)
    mz0 = mz0s[e]; lo = np.floor(mz0 / 2) * 2
    j = np.arange(len(Pp)); isomz = mz0 + j * ISO / z
    tA = sw.transmission(isomz - (lo + 1.0), trans); tB = sw.transmission(isomz - (lo + 3.0), trans)
    tA[sw.NB:] = 0; tB[sw.NB:] = 0
    assert abs(ctx2.f_A[e] - (tA * Pp).sum()) < 1e-5 and abs(ctx2.f_B[e] - (tB * Pp).sum()) < 1e-5
    s, L = offs[e], lens[e]
    for p in range(s, s + L):
        c = int(lib.frag_names_data[p]); t, ix, k = c & 7, (c >> 3) & 0xFF, (c >> 17) & 0xF
        frag = R[:ix].sum(0) if t == 0 else R[::-1][:ix].sum(0) + H2O
        Pc = exact_env(prec - frag)
        a = sum(tA[jj] * Pc[jj - k] for jj in range(k, sw.NB))
        b = sum(tB[jj] * Pc[jj - k] for jj in range(k, sw.NB))
        worst = max(worst, abs(ctx2.int_A[p] / lib.spectrum_int[p] - a), abs(ctx2.int_B[p] / lib.spectrum_int[p] - b))
    print(f'{ms:42s} z={z}: soft f_A {ctx2.f_A[e]:.3f} f_B {ctx2.f_B[e]:.3f} (box {ctx.f_A[e]:.3f} / {ctx.f_B[e]:.3f})')
assert worst < 1e-5, worst
print(f'soft-transmission factors match (max abs diff {worst:.1e})')


# --split_win reporting: the share of the envelope in the precursor's own window, from a reported row
def test_own_window_share_is_the_templates_f_A():
    grid = sw.window_grid(scans)
    box = sw.own_window_share(list(lib.mod_seq), lib.prec_z, rt_mz[:, 1], tag, grid)
    soft = sw.own_window_share(list(lib.mod_seq), lib.prec_z, rt_mz[:, 1], tag, grid, trans)
    assert np.allclose(box, ctx.f_A, atol=1e-6) and np.allclose(soft, ctx2.f_A, atol=1e-6)
    # a precursor outside every window has no share
    out = sw.own_window_share([lib.mod_seq[1]], [2.0], [100.0], tag, grid)
    assert np.isnan(out[0])
    assert len(sw.own_window_share([], [], [], tag, grid)) == 0


def test_scale_own_window_quant_puts_the_refit_on_the_whole_precursor():
    import pandas as pd
    grid = sw.window_grid(scans)
    df = pd.DataFrame({"seq": list(lib.mod_seq) + [lib.mod_seq[1], lib.mod_seq[1]], "z": list(lib.prec_z) + [2.0, 2.0],
                       "mz": list(rt_mz[:, 1]) + [100.0, rt_mz[1, 1]],
                       "coeff_ChannelUnique": [10.0, 20.0, 30.0, 40.0, 50.0], "coeff": [1.0, 2.0, 3.0, 4.0, 5.0]},
                      index=[7, 3, 9, 1, 0])
    out, n = sw.scale_own_window_quant(df, tag, grid, floor=0.1)
    share = np.array([ctx.f_A[0], ctx.f_A[1], ctx.f_A[2], 1.0, ctx.f_A[1]])      # outside every window: left as it is
    assert ctx.f_A[0] < sw.OWN_SHARE_FLOOR < ctx.f_A[1]                           # entries 0 and 2 are below the default floor
    assert list(out.index) == [7, 3, 9, 1, 0] and n == 4
    assert np.allclose(out[sw.OWN_SHARE_COLUMN], share, atol=1e-6)
    assert np.allclose(out["coeff_ChannelUnique"], df["coeff_ChannelUnique"] / share, rtol=1e-5)
    assert np.allclose(out["coeff"], df["coeff"])                                # the search-time fit is not touched
    assert np.allclose(df["coeff_ChannelUnique"], [10.0, 20.0, 30.0, 40.0, 50.0])   # the input frame is not changed
    # the value times the reported share is the refit's own-window value
    assert np.allclose(out["coeff_ChannelUnique"] * out[sw.OWN_SHARE_COLUMN], df["coeff_ChannelUnique"], rtol=1e-5)
    # a share below the floor is divided by the floor; the default floor is OWN_SHARE_FLOOR
    low, _ = sw.scale_own_window_quant(df, tag, grid, floor=0.5)
    assert np.allclose(low[sw.OWN_SHARE_COLUMN].to_numpy()[[0, 2]], 0.5)
    dflt, _ = sw.scale_own_window_quant(df, tag, grid)
    assert np.allclose(dflt[sw.OWN_SHARE_COLUMN].to_numpy()[[0, 2]], sw.OWN_SHARE_FLOOR)
    assert np.allclose(dflt["coeff_ChannelUnique"].to_numpy()[[0, 2]], np.array([10.0, 30.0]) / sw.OWN_SHARE_FLOOR, rtol=1e-5)
    # in place: the frame passed in is the one returned and holds the scaled values
    own = df.copy()
    got, _ = sw.scale_own_window_quant(own, tag, grid, floor=0.1, inplace=True)
    assert got is own and np.allclose(own["coeff_ChannelUnique"], df["coeff_ChannelUnique"] / share, rtol=1e-5)
    # every own-window refit column is scaled, not only coeff_ChannelUnique
    df5 = df.assign(**{c: df["coeff_ChannelUnique"] for c in sw.OWN_WINDOW_QUANT})
    out5, _ = sw.scale_own_window_quant(df5, tag, grid, floor=0.1)
    for c in sw.OWN_WINDOW_QUANT:
        assert np.allclose(out5[c], df["coeff_ChannelUnique"] / share, rtol=1e-5), c
    # without any of the columns there is nothing to do
    same, n0 = sw.scale_own_window_quant(df.drop(columns=["coeff_ChannelUnique"]), tag, grid)
    assert n0 == 0 and sw.OWN_SHARE_COLUMN not in same.columns


def test_the_reporting_step_scales_before_the_rt_normalization():
    # the windows go from the search to the reporting step through RunState.split_win, and the
    # refits are scaled before the RT normalization so that the _rtnorm columns follow
    from src.models.run_state import RunState
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    fdr = open(os.path.join(root, "fdr_analysis.py")).read()
    run = open(os.path.join(root, "run_jmod.py")).read()
    body = fdr[fdr.index("def process_data("):]
    assert body.index("scale_own_window_quant(") < body.index("fdx_quant = apply_rt_channel_normalization(")
    assert sw.OWN_SHARE_COLUMN in body[body.index("parquet_columns = ["):]
    assert "split_win=runState.split_win" in run and 'runState.split_win = {"grid"' in run
    assert "split_win" in RunState.__slots__


if __name__ == '__main__':
    test_own_window_share_is_the_templates_f_A()
    test_scale_own_window_quant_puts_the_refit_on_the_whole_precursor()
    test_the_reporting_step_scales_before_the_rt_normalization()
    print('own-window share and scaling OK')
