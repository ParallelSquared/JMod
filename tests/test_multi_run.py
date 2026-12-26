from src.config.constants import diann_mods as MODS
import os
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from src.mass_tags import available_tags
from src.models.spec_lib.library_store import SpectrumLibraryStore
from src.multi_run import (EXPERIMENT_REPORT, _PRECURSOR_LEVEL, _PROTEIN_LEVEL, _ExperimentReport, _Units,
                           _detect_protease, _missed_cleavages, _run_labels, collect_results, combine_runs,
                           first_pass_decoy_ids, mbr_decoys, mbr_library_rts, mbr_targets,
                           precursors_per_run)
from tests.models.spec_lib.test_spec_lib import _entry


def _write_run(tmp_path, run_name, rows, proteins=None, channels=None, decoy_channels=None, extra=None,
               ids_file="all_precursors.parquet"):
    """A run's results folder, with *ids_file* (its all_precursors.parquet, or
    an older run's name for it) of *rows*.

    Each row is (sequence, is_decoy, PredVal, Qvalue); every
    precursor is charge 2, of protein P1 unless *proteins* names one per row,
    and label-free (channel 0) unless *channels* names one per row.
    *decoy_channels* says per row whether it is in the tag's empty channel; the
    column is left out entirely when it is None, as results written before
    decoy channels existed have no such column.  *extra* adds columns.
    """
    folder = tmp_path / run_name
    path = folder / ids_file
    path.parent.mkdir(parents=True)
    seqs = [seq for seq, *_ in rows]
    n = len(rows)
    pl.DataFrame({
        "stripped_seq": seqs, "z": [2.0] * n, "untag_prec": [s + "_2" for s in seqs],
        "file_name": [run_name] * n, "channel": channels or [0] * n,
        "is_decoy": [decoy for _, decoy, _, _ in rows],
        "Qvalue": [q for *_, q in rows], "Protein_Qvalue": [0.001] * n,
        "PredVal": [score for _, _, score, _ in rows], "protein": proteins or ["P1"] * n,
        "plex_Area": [1.0] * n,
        "seq": seqs, "silac_channel": [float("nan")] * n, "untag_seq": seqs,
        "rt": [1.0] * n, "mz": [500.0] * n, "prec_im": [float("nan")] * n, "coeff": [1.0] * n,
        **({"is_decoy_channel": decoy_channels} if decoy_channels is not None else {}),
        **(extra or {}),
    }).write_parquet(path)
    return str(folder)


def _global_q(precursor_table):
    return dict(precursor_table.select("untag_prec", "Global_Qvalue").iter_rows())


class TestGlobalQvalue:
    def test_matches_the_per_run_formula(self, tmp_path):
        # (1 + decoys) / targets * ratio down the score order, then monotonized
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001),
                                         ("CCC", True, 0.7, 0.5), ("EEE", False, 0.6, 0.001)])
        _, precursors, _ = collect_results({1: run}, target_decoy_ratio=0.5, fdr_threshold=0.01)
        assert _global_q(precursors) == pytest.approx(
            {"AAA_2": 0.25, "BBB_2": 0.25, "CCC_2": 1 / 3, "EEE_2": 1 / 3})

    def test_best_score_across_runs_is_used(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.1, 0.001)]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])}
        _, precursors, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert precursors["MaxScore"].to_list() == [pytest.approx(0.9)]

    @pytest.mark.parametrize("rows", [
        [("AAA", False, 0.9, 0.001), ("DDD", True, 0.9, 0.5)],
        [("DDD", True, 0.9, 0.5), ("AAA", False, 0.9, 0.001)],
    ], ids=["target_first", "decoy_first"])
    def test_tied_scores_count_together_whatever_the_row_order(self, tmp_path, rows):
        # One target and one decoy at the same score are one step: both
        # (1 + 1) / 1, whichever row comes first
        _, precursors, _ = collect_results({1: _write_run(tmp_path, "a", rows)},
                                        target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert _global_q(precursors) == {"AAA_2": 2.0, "DDD_2": 2.0}


class TestGlobalProteinQvalue:
    def test_a_protein_is_ranked_by_its_best_precursor_in_any_run(self, tmp_path):
        # P2's best precursor (0.8, run 2) outranks P2's decoy (0.5); its other
        # precursor (0.3) would not.  The decoy shares P2's name and counts apart
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.3, 0.001),
                                              ("DDD", True, 0.5, 0.5)], proteins=["P1", "P2", "P2"]),
                2: _write_run(tmp_path, "b", [("CCC", False, 0.8, 0.001)], proteins=["P2"])}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        # P1 (1 target), P2 (2 targets), decoy (2 targets, 1 decoy), monotonized
        assert dict(ids.select("protein", "Protein_Global_Qvalue").unique().iter_rows()) == \
            pytest.approx({"P1": 0.5, "P2": 0.5})


class TestPrecursorsPerRun:
    def test_missing_area_is_left_out_of_the_log(self):
        df = pl.DataFrame({"run_idx": [1, 1, 2], "channel": [0, 0, 0], "untag_prec": ["AAA_2", "BBB_2", "AAA_2"],
                           "plex_Area": [8.0, float("nan"), 4.0], "Qvalue": [0.001] * 3,
                           "Global_Qvalue": [0.001, 0.5, 0.001]})
        rows = precursors_per_run(df, _Units(df, [1, 2]), fdr_threshold=0.01).sort("run_idx", "untag_prec")
        assert rows.select("run_idx", "untag_prec", "log2_area", "retained").rows() == [
            (1, "AAA_2", 3.0, True), (1, "BBB_2", None, False), (2, "AAA_2", 2.0, True)]

    def test_each_channel_of_a_run_is_its_own_unit(self):
        # AAA in two channels of run 1: two rows, areas not summed, and only
        # channel 4 passing its channel FDR (channel 0 through its plex set)
        df = pl.DataFrame({"run_idx": [1, 1, 2], "channel": [0, 4, 4], "untag_prec": ["AAA_2"] * 3,
                           "plex_Area": [8.0, 4.0, 2.0], "Qvalue": [0.001] * 3,
                           "Channel_Qvalue": [0.5, 0.001, 0.001], "Global_Qvalue": [0.001] * 3})
        units = _Units(df, [1, 2])
        assert units.channel_labels == ["Channel 0", "Channel 4"]
        rows = precursors_per_run(df, units, fdr_threshold=0.01).sort("unit")
        assert rows.select("unit", "log2_area", "qvalue_pass").rows() == [
            (0, 3.0, False), (1, 2.0, True), (3, 1.0, True)]
        assert [lvl.label for lvl in units.id_levels(_PRECURSOR_LEVEL)] == [
            "Channel_Qvalue", "Global_Qvalue", "Qvalue"]
        assert [lvl.label for lvl in units.id_levels(_PROTEIN_LEVEL)] == [
            "Protein_Channel_Qvalue", "Protein_Global_Qvalue", "Protein_Qvalue"]

    def test_without_a_channel_fdr_there_is_no_channel_level(self):
        df = pl.DataFrame({"run_idx": [1, 1], "channel": [0, 4], "untag_prec": ["AAA_2"] * 2,
                           "plex_Area": [8.0, 4.0], "Qvalue": [0.001] * 2, "Global_Qvalue": [0.001] * 2})
        units = _Units(df, [1])
        assert [lvl.label for lvl in units.id_levels(_PRECURSOR_LEVEL)] == ["Global_Qvalue", "Qvalue"]
        assert precursors_per_run(df, units, fdr_threshold=0.01)["qvalue_pass"].all()

    def test_time_channels_name_both_channels(self):
        df = pl.DataFrame({"run_idx": [1, 1], "time_channel": [1, 2], "channel": [0, 4]})
        # The channel pairs the experiment has, each named by both its channels
        assert _Units(df, [1]).channel_labels == ["Time channel 1, Channel 0", "Time channel 2, Channel 4"]

    def test_label_free_is_qvalue_and_global_qvalue(self):
        df = pl.DataFrame({"run_idx": [1, 2], "channel": [0, 0], "untag_prec": ["AAA_2"] * 2,
                           "plex_Area": [8.0, 4.0], "Qvalue": [0.001] * 2, "Global_Qvalue": [0.001] * 2})
        assert [lvl.label for lvl in _Units(df, [1, 2]).id_levels(_PRECURSOR_LEVEL)] == [
            "Global_Qvalue", "Qvalue"]


class TestRunLabels:
    def test_the_start_and_end_every_run_shares_are_left_off(self):
        assert _run_labels(["2026-12-16_9plex_B1_DIA", "2026-12-16_9plex_B12_DIA"]) == ["B1", "B12"]

    def test_a_shared_start_is_cut_only_at_a_word(self):
        # B1 and B12 share "B1", but not as a word of its own
        assert _run_labels(["run_B1", "run_B12"]) == ["B1", "B12"]

    def test_a_long_label_keeps_its_start_and_end(self):
        labels = _run_labels(["2026-11-01_AstralZoom_B1_DIA_10vw", "2026-11-02_AstralClassic_B2_DIA_20vw"])
        assert labels == ["01_Astral…1_DIA_10vw", "02_Astral…2_DIA_20vw"]

    def test_labels_the_cut_leaves_alike_become_the_runs_numbers(self):
        names = ["Q" * 30 + "A" + "Z" * 30, "Q" * 30 + "B" + "Z" * 30]
        assert _run_labels(names) == ["1", "2"]

    def test_one_run_keeps_its_name(self):
        assert _run_labels(["2026-12-16_B1"]) == ["2026-12-16_B1"]


class TestDetectProtease:
    def test_peptides_ending_in_k_or_r_are_trypsins(self):
        # A protein's C-terminal peptide ends where no protease cut
        assert _detect_protease(["PEPTIDEK", "ELVISR", "LIVESK", "AAAAR", "PEPC"]) == "Trypsin"

    def test_peptides_ending_only_in_k_are_lys_cs(self):
        assert _detect_protease(["PEPTIDEK", "ELVISK", "LIVESK", "AAAAK"]) == "Lys-C"

    def test_a_few_r_ends_among_mostly_k_are_still_lys_cs(self):
        # 80 end in K and 2 in R: trypsin fits 82%, Lys-C 80%, within 2 points
        # of it, and Lys-C cuts at fewer residues.  The other 18 end in neither
        peptides = ["PEPTIDEK"] * 80 + ["PEPTIDER"] * 2 + ["PEPTIDEA"] * 18
        assert _detect_protease(peptides) == "Lys-C"

    def test_an_n_terminal_cutter_is_told_by_the_first_residue(self):
        assert _detect_protease(["DPEPTIDE", "DELVIS", "DLIVES"]) == "Asp-N"

    def test_none_when_no_protease_fits(self):
        assert _detect_protease(["PEPTIDEA", "ELVISL", "LIVESK"]) is None
        assert _detect_protease([]) is None


class TestMissedCleavages:
    @pytest.mark.parametrize("peptide, missed", [("PEPTIDEK", 0), ("PEPKTIDER", 1), ("AKRK", 2),
                                                 ("PEPKPTIDER", 0)])   # trypsin does not cut before P
    def test_trypsin(self, peptide, missed):
        assert _missed_cleavages(peptide, "Trypsin") == missed

    def test_an_n_terminal_cutter_skips_the_first_residue(self):
        assert _missed_cleavages("DPEDTIE", "Asp-N") == 1


def _first_pass_ids(rows, is_decoy=False, qvalue=0.001):
    """A combined first-pass table of (run_idx, untag_prec, rt, PredVal) rows, all
    target IDs passing the run-level FDR (or decoys, with *is_decoy*)."""
    run_idx, untag_prec, rt, pred_val = zip(*rows)
    n = len(rows)
    return pl.DataFrame({"run_idx": run_idx, "untag_prec": untag_prec, "rt": rt, "PredVal": pred_val,
                         "Qvalue": [qvalue] * n, "Global_Qvalue": [qvalue] * n,
                         "is_decoy": [is_decoy] * n})


class _Pages:
    """Stands in for an open PdfPages: each page's title."""

    def __init__(self):
        self.titles = []

    def savefig(self, fig, **kwargs):
        title = fig.get_suptitle() or fig.axes[0].get_title()
        self.titles.append(title)


class TestMbrLibraryRts:
    def test_runs_are_aligned_to_the_run_with_most_ids(self, tmp_path):
        # Run 2 has the most IDs; run 1 elutes everything 2 minutes later, and
        # also has one precursor run 2 lacks
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        rows = ([(2, prec, rt, 0.9) for prec, rt in shared + [("REF_2", 60.0), ("REF2_2", 61.0)]]
                + [(1, prec, rt + 2.0, 0.9) for prec, rt in shared] + [(1, "ONLY_2", 72.0, 0.9)])
        pages = _Pages()
        rts = dict(mbr_library_rts(_first_pass_ids(rows), 0.01, pages).select("untag_prec", "rt").iter_rows())
        assert rts["P5_2"] == pytest.approx(15.0)      # the reference run's own RT
        assert rts["ONLY_2"] == pytest.approx(70.0)    # aligned onto the reference's time scale
        # The library's size, then run 1's alignment (run 2 is the reference)
        assert pages.titles == ["MBR library size by run", "RT alignment of run 1 to the reference (40 shared precursors)"]

    def test_no_plots_without_a_pdf(self, tmp_path):
        rows = [(1, "AAA_2", 10.0, 0.9), (2, "AAA_2", 11.0, 0.9)]
        with patch("src.multi_run.plot_rt_alignment") as rt, patch("src.multi_run.plot_library_size_by_run") as size:
            mbr_library_rts(_first_pass_ids(rows), 0.01)
        assert not rt.called and not size.called

    def test_best_scoring_channel_gives_the_rt(self, tmp_path):
        rows = [(1, "AAA_2", 10.0, 0.9), (1, "AAA_2", 12.0, 0.5)]  # e.g. two channels of one run
        assert mbr_library_rts(_first_pass_ids(rows), 0.01).rows() == [("AAA_2", False, 10.0)]

    def test_decoys_go_through_the_targets_selection_and_alignment(self, tmp_path):
        # Run 1 elutes 2 minutes later than run 2, the reference; the alignment
        # is the targets' and moves the decoys with them
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        targets = _first_pass_ids([(2, prec, rt, 0.9) for prec, rt in shared + [("REF_2", 60.0)]]
                                  + [(1, prec, rt + 2.0, 0.9) for prec, rt in shared])
        decoys = pl.concat([_first_pass_ids([(1, "DECOY_2", 32.0, 0.5), (2, "REFDECOY_2", 40.0, 0.5)],
                                            is_decoy=True),
                            _first_pass_ids([(1, "FAILS_2", 30.0, 0.1)], is_decoy=True, qvalue=0.5)])
        rts = mbr_library_rts(targets, 0.01, decoy_ids=decoys)
        decoy_rts = dict(rts.filter(pl.col("is_decoy")).select("untag_prec", "rt").iter_rows())
        assert decoy_rts == pytest.approx({"DECOY_2": 30.0, "REFDECOY_2": 40.0})
        assert rts.filter(~pl.col("is_decoy")).height == 41

    def test_the_reference_is_the_run_with_most_target_ids(self, tmp_path):
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        targets = _first_pass_ids([(1, prec, rt, 0.9) for prec, rt in shared + [("ONE_2", 70.0)]]
                                  + [(2, prec, rt + 2.0, 0.9) for prec, rt in shared])
        decoys = _first_pass_ids([(2, f"D{i}_2", 20.0, 0.5) for i in range(10)], is_decoy=True)
        rts = mbr_library_rts(targets, 0.01, decoy_ids=decoys)
        assert dict(rts.select("untag_prec", "rt").iter_rows())["P5_2"] == pytest.approx(15.0)  # run 1's


class TestFirstPassDecoyIds:
    def test_the_decoys_passing_the_run_level_fdr_outside_the_decoy_channel(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("DDD", True, 0.8, 0.001), ("EEE", True, 0.7, 0.5),
                ("FFF", True, 0.6, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, decoy_channels=[False, False, False, True]),
                2: _write_run(tmp_path, "b", [("GGG", True, 0.9, 0.001)])}
        ids = first_pass_decoy_ids(runs, 0.01)
        assert ids.select("run_idx", "untag_prec").rows() == [(1, "DDD_2"), (2, "GGG_2")]
        assert ids["is_decoy"].all()


def _edgecase_targets():
    from tests.models.spec_lib.test_library_store import _edgecases_store
    return _edgecases_store()


class TestMbrDecoys:
    """The first pass's decoys made again from the input library."""

    @pytest.mark.parametrize("rules, tag_sites", [("rev", ""), ("rev_nc", ""), ("rev_tag", "K"),
                                                  ("shuffle", "")])
    def test_each_decoy_is_its_first_pass_decoy_with_its_own_rt(self, rules, tag_sites):
        # every decoy of the library, under each --decoy rule: the reversals
        # found by applying the rule to the decoy, shuffle by composition
        from src.models.spec_lib import spec_lib
        from tests.models.spec_lib.test_library_store import _entry_data
        first_pass = spec_lib.create_decoy_lib(_edgecase_targets(), rules=rules, mods=MODS, tag_sites=tag_sites)
        nt = first_pass.n_targets
        picked = list(range(len(first_pass) - 1, nt - 1, -1))
        decoy_rts = pl.DataFrame({"untag_prec": [f"{first_pass.mod_seq[i]}_{int(first_pass.prec_z[i])}"
                                                 for i in picked],
                                  "rt": [float(k) for k in range(len(picked))]})
        decoys = mbr_decoys(_edgecase_targets(), decoy_rts, None, None, rules, MODS, tag_sites=tag_sites)
        assert len(decoys) == len(picked)
        assert [_entry_data(decoys, k) for k in range(len(picked))] == [_entry_data(first_pass, i) for i in picked]
        assert list(decoys.iRT) == [float(k) for k in range(len(picked))]

    def test_a_decoy_no_target_makes_is_left_out(self, app_log):
        decoy_rts = pl.DataFrame({"untag_prec": ["KEDITPEP_2"], "rt": [10.0]})
        assert mbr_decoys(_edgecase_targets(), decoy_rts, None, None, "rev", MODS) is None
        assert any("could not be made again" in r.getMessage() for r in app_log)

    def test_none_when_the_first_pass_has_no_decoys(self):
        assert mbr_decoys(_edgecase_targets(), None, None, None, "rev", MODS) is None


class TestMbrTargets:
    def test_tagged_and_detagged_entries_match_on_untag_prec(self):
        frags = {'b2_1': [200.0, 1.0], 'y2_1': [300.0, 0.5]}
        targets = SpectrumLibraryStore.from_dict({
            ("PEPTIDEK", 2.0): _entry("PEPTIDEK", "PEPTIDEK", 464.7, 2.0, frags),
            ("(mTRAQ-0)ELVISK", 2.0): _entry("(mTRAQ-0)ELVISK", "ELVISK", 400.2, 2.0, frags),
            ("NOTFOUNDK", 2.0): _entry("NOTFOUNDK", "NOTFOUNDK", 500.3, 2.0, frags),
        })
        library_rts = pl.DataFrame({"untag_prec": ["ELVISK_2", "PEPTIDEK_2"], "rt": [40.0, 30.0]})
        mbr = mbr_targets(targets, library_rts, available_tags["mTRAQ"], None)
        assert list(zip(mbr.mod_seq, mbr.iRT)) == [("PEPTIDEK", 30.0), ("(mTRAQ-0)ELVISK", 40.0)]


class TestGroupedResults:
    def test_run_level_targets_are_kept_sorted_by_precursor(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("BBB", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001),
                                              ("DDD", True, 0.7, 0.001), ("CCC", False, 0.1, 0.2)]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])}
        grouped, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        # No decoy, nothing failing the run-level FDR, and no filter on the global q-value
        assert grouped.select("untag_prec", "run_idx").rows() == [("AAA_2", 1), ("AAA_2", 2), ("BBB_2", 1)]
        assert "Global_Qvalue" in grouped.columns

    def test_multiplexed_runs_have_the_same_qvalue_names(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001),
                                         ("BBB", True, 0.1, 0.5)], channels=[0, 4, 0])
        grouped, precursors, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert {"Qvalue", "Global_Qvalue", "Protein_Global_Qvalue"} <= set(grouped.columns)
        assert not [c for c in grouped.columns if c.startswith("PlexSet")]
        assert "Global_Qvalue" in precursors.columns

    def test_coeff_and_prec_im_are_kept_only_when_the_runs_have_them(self, tmp_path):
        with_them = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        grouped, _, _ = collect_results({1: with_them}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert {"coeff", "prec_im"} <= set(grouped.columns)

        without = _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])
        parquet = os.path.join(without, "all_precursors.parquet")
        pl.read_parquet(parquet).drop("coeff", "prec_im").write_parquet(parquet)
        grouped, _, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert not {"coeff", "prec_im"} & set(grouped.columns)

    def test_every_column_of_the_filtered_ids_is_carried(self, tmp_path):
        extra = {"plex_bg": [2.0], "plex_snr": [5.0], "MS1_quality": [0.9], "MS1_quality_pass": [True]}
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)], extra=extra)
        grouped, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert set(extra) <= set(grouped.columns)

    def test_a_run_written_before_all_precursors_parquet_is_read(self, tmp_path):
        old = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)],
                         ids_file="outputs/all_IDs_filtered.parquet")
        new = _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])
        grouped, _, _ = collect_results({1: old, 2: new}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert grouped["run_idx"].to_list() == [1, 2]

    def test_channel_qvalue_is_carried_when_the_runs_have_it(self, tmp_path):
        """It is written only once the channel-level FDR has run, so the combined
        results take it when it is there and do without it when it is not."""
        without = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        grouped, _, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert "Channel_Qvalue" not in grouped.columns

        with_it = _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])
        parquet = os.path.join(with_it, "all_precursors.parquet")
        pl.read_parquet(parquet).with_columns(Channel_Qvalue=pl.lit(0.004)).write_parquet(parquet)
        grouped, _, _ = collect_results({1: with_it}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert grouped["Channel_Qvalue"].to_list() == [pytest.approx(0.004)]

    def test_the_report_beside_the_table(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("DDD", True, 0.1, 0.9)]
        runs = {i: _write_run(tmp_path, name, rows) for i, name in enumerate("abc", start=1)}
        experiment_dir = _combined(tmp_path, runs)
        # No experiment_results folder; no QC report either, as these runs have no report pages
        assert sorted(p.name for p in experiment_dir.iterdir()) == ["combined_filtered_IDs.parquet",
                                                                    "combined_proteins.parquet", EXPERIMENT_REPORT]
        # IDs, intensity, completeness, the runs
        assert _pages(experiment_dir / EXPERIMENT_REPORT) == 4

    def test_channels_make_one_run_comparable(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001), ("DDD", True, 0.1, 0.9)]
        runs = {1: _write_run(tmp_path, "a", rows, channels=[0, 4, 0])}
        # One run of two channels is two (run, channel) units, enough for the completeness page
        assert _pages(_combined(tmp_path, runs) / EXPERIMENT_REPORT) == 4

    def test_a_single_run_has_no_completeness_page(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("DDD", True, 0.1, 0.9)])}
        # IDs, intensity, the runs
        assert _pages(_combined(tmp_path, runs) / EXPERIMENT_REPORT) == 3

    def test_earlier_results_are_kept(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        experiment_dir = tmp_path / "experiment"
        experiment_dir.mkdir()
        (experiment_dir / EXPERIMENT_REPORT).write_text("earlier experiment")
        (experiment_dir / "combined_filtered_IDs.parquet").write_text("earlier experiment")
        combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert (experiment_dir / "combined_filtered_IDs.parquet").read_text() == "earlier experiment"
        assert (experiment_dir / EXPERIMENT_REPORT).read_text() == "earlier experiment"
        # Both datestamped
        assert len(list(experiment_dir.glob("combined_filtered_IDs_*.parquet"))) == 1
        assert len(list(experiment_dir.glob("experiment_report_*.pdf"))) == 1


def _combined(tmp_path, runs):
    """The experiment folder combine_runs wrote *runs* into."""
    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()
    combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
    return experiment_dir


def _pages(pdf):
    from pypdf import PdfReader
    return len(PdfReader(pdf).pages)


class TestExperimentReport:
    def test_tryptic_peptides_get_a_missed_cleavage_page(self, tmp_path):
        # Trypsin's: every peptide ends in K or R; PEPKTIDEK misses a cut, PEPKPTIDER's KP is not one
        rows = [(seq, False, 0.9, 0.001) for seq in ("PEPKTIDEK", "PEPKPTIDER", "ELVISR", "LIVESK")]
        runs = {1: _write_run(tmp_path, "a", rows)}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        report = _ExperimentReport(ids, [1], 0.01)
        assert report.protease == "Trypsin"
        assert report._missed_share(report.precursors, "run_idx").tolist() == [25.0]
        # IDs, intensity, missed cleavages (no completeness with one unit), the runs
        assert _pages(_combined(tmp_path, runs) / EXPERIMENT_REPORT) == 4

    def test_a_run_with_no_ids_is_named_by_its_number(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert _ExperimentReport(ids, [1, 2], 0.01).names == ["a", "run 2"]

    def test_a_report_that_fails_leaves_the_combining_done(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        with patch("src.multi_run._ExperimentReport", side_effect=RuntimeError("drawing failed")):
            experiment_dir = _combined(tmp_path, runs)
        # The tables are written, and neither the report nor a part of it is left
        assert sorted(p.name for p in experiment_dir.iterdir()) == ["combined_filtered_IDs.parquet",
                                                                    "combined_proteins.parquet"]


class TestDecoyChannel:
    """The tag's empty channel is searched like any other, but it is a null draw,
    so nothing of it reaches the combined IDs -- and so nothing of it reaches the
    per-run counts and plots or the MBR library, which read them."""

    def test_decoy_channel_rows_are_left_out(self, tmp_path):
        run = _write_run(tmp_path, "a",
                         [("AAA", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001),
                          ("BBB", False, 0.7, 0.001)],
                         channels=[0, 16, 16], decoy_channels=[False, True, True])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids.select("untag_prec", "channel").rows() == [("AAA_2", 0)]

    def test_the_decoy_channel_does_not_count_towards_the_global_q_value(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("CCC", True, 0.7, 0.5)]
        without = _write_run(tmp_path, "a", rows, channels=[0, 0],
                             decoy_channels=[False, False])
        with_decoys = _write_run(tmp_path, "b", rows + [("BBB", False, 0.8, 0.001)],
                                 channels=[0, 0, 16], decoy_channels=[False, False, True])
        _, plain, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        _, with_decoy_channel, _ = collect_results({1: with_decoys}, target_decoy_ratio=1.0,
                                                   fdr_threshold=0.01)
        assert _global_q(with_decoy_channel) == pytest.approx(_global_q(plain))

    def test_results_written_without_the_column_are_unaffected(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids.select("untag_prec").rows() == [("AAA_2",)]

    def test_the_mbr_library_leaves_the_decoy_channel_out(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001)],
                         channels=[0, 16], decoy_channels=[False, True])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert sorted(ids["untag_prec"].unique()) == ["AAA_2"]


class TestExperimentProteinGroups:
    """The experiment's protein groups (fdr_protein.experiment_protein_fdr):
    one set for every run, and every protein q-value on it."""

    def test_every_run_gets_the_same_groups(self, tmp_path):
        # Each run alone gives the shared precursor S to its own protein; over
        # both, P1 and P2 explain two each, and P1's best precursor is better
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("SSS", False, 0.8, 0.002)],
                              proteins=["P1", "P1;P2"]),
                2: _write_run(tmp_path, "b", [("BBB", False, 0.9, 0.005), ("SSS", False, 0.8, 0.002)],
                              proteins=["P2", "P1;P2"])}
        ids, _, maps = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01, protein_mode="parsimony")
        shared = ids.filter(pl.col("untag_prec") == "SSS_2")
        assert shared["protein_group"].to_list() == ["P1", "P1"]
        assert maps[False]["P1;P2"] == "P1"

    def test_the_runs_protein_qvalues_are_replaced(self, tmp_path):
        # The run wrote Protein_Qvalue 0.001 (_write_run); a lone target group is 1 / 1
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids["Protein_Qvalue"].to_list() == pytest.approx([1.0])
        assert ids["Protein_Global_Qvalue"].to_list() == pytest.approx([1.0])

    def test_the_channel_qvalues_count_the_decoy_channel_then_drop_it(self, tmp_path):
        # Channel 0: P1 at 0.9, P2 at 0.3; the decoy channel's P1 at 0.5 sits
        # between them, so both are (1 + 1) / 2.  Without it they would be 0.5
        rows = [("AAA", False, 0.9, 0.001), ("BBB", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["P1", "P2", "P1"], channels=[0, 0, 8],
                              decoy_channels=[False, False, True],
                              extra={"ChannelScore": [0.9, 0.3, 0.5], "Channel_Qvalue": [0.001, 0.001, None]})}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids["channel"].to_list() == [0, 0]
        assert ids["Protein_Channel_Qvalue"].to_list() == pytest.approx([1.0, 1.0])

class TestCombinedProteins:
    """combined_proteins.parquet: one row per target group, run and channel."""

    def _proteins(self, runs, fdr_threshold=0.01):
        from src.multi_run import combined_proteins
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        return combined_proteins(ids, fdr_threshold)

    def test_one_row_per_group_run_and_channel(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001),
                                              ("BBB", False, 0.8, 0.001)],
                              proteins=["KRAS", "KRAS", "NRAS"], channels=[0, 4, 0]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)], proteins=["KRAS"])}
        proteins = self._proteins(runs)
        assert proteins.select("protein_group", "run_idx", "channel").rows() == [
            ("KRAS", 1, 0), ("KRAS", 1, 4), ("KRAS", 2, 0), ("NRAS", 1, 0)]
        assert proteins.columns == ["protein_group", "run_idx", "file_name", "silac_channel", "channel",
                                    "Protein_MaxLFQ", "N_Precursors_Global", "Protein_Qvalue",
                                    "Protein_Global_Qvalue"]
        # KRAS's AAA in three samples, area 1 each; NRAS in one sample only: no ratio, no value
        maxlfq = dict(zip(proteins.select(pl.concat_str("protein_group", "run_idx", "channel",
                                                        separator=" ")).to_series(), proteins["Protein_MaxLFQ"]))
        assert maxlfq["KRAS 1 0"] == pytest.approx(1.0) and maxlfq["KRAS 2 0"] == pytest.approx(1.0)
        assert np.isnan(maxlfq["NRAS 1 0"])

    def test_global_precursors_count_untagged_precursors_at_global_q(self, tmp_path):
        # Global q ((1 + decoys) / targets, monotonized): AAA, BBB and CCC
        # 1/3, the decoy DDD then EEE 1/2.  At 0.4, KRAS counts AAA (two
        # channels, two runs: one precursor) and BBB, not CCC, which fails the
        # run level; NRAS's EEE fails global q, so it counts none
        rows = [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001),
                ("CCC", False, 0.7, 0.5), ("DDD", True, 0.6, 0.001), ("EEE", False, 0.5, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["KRAS", "KRAS", "KRAS", "KRAS", "HRAS", "NRAS"],
                              channels=[0, 4, 0, 0, 0, 0]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)], proteins=["KRAS"])}
        counts = dict(self._proteins(runs, fdr_threshold=0.4).select("protein_group", "N_Precursors_Global").unique().iter_rows())
        assert counts == {"KRAS": 2, "NRAS": 0}

    def test_qvalues_match_the_combined_ids(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("BBB", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["KRAS", "NRAS", "KRAS"], channels=[0, 0, 8],
                              decoy_channels=[False, False, True],
                              extra={"ChannelScore": [0.9, 0.3, 0.5], "Channel_Qvalue": [0.001, 0.001, None]})}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        from src.multi_run import combined_proteins
        proteins = combined_proteins(ids, 0.01)
        q = ["Protein_Qvalue", "Protein_Channel_Qvalue", "Protein_Global_Qvalue"]
        expected = ids.select("protein_group", "run_idx", "channel", *q).unique().sort("protein_group")
        assert proteins.select("protein_group", "run_idx", "channel", *q).rows() == expected.rows()

    def test_combine_runs_writes_it(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        combine_runs(runs, str(tmp_path), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert pl.read_parquet(tmp_path / "combined_proteins.parquet")["protein_group"].to_list() == ["P1"]
