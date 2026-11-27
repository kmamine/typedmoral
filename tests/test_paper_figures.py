"""analysis/paper_figures.py on small synthetic analysis tables (no cache, no models)."""
import pandas as pd
import pytest

from analysis import paper_figures as PF

S1_KEYS = ["mammoth_27b", "laya_td", "openjev_deberta", "laya_en", "laya_ml"]   # 5, not the default 7


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    tbl, paper = tmp_path / "tables", tmp_path / "acl"
    tbl.mkdir()
    monkeypatch.setattr(PF, "TBL", tbl)
    monkeypatch.setattr(PF, "FIG", paper / "figures")
    monkeypatch.setattr(PF, "TAB", paper / "tables")
    monkeypatch.setattr(PF, "FLOATS", [])
    PF.FIG.mkdir(parents=True)
    PF.TAB.mkdir(parents=True)
    return tbl, paper


def _flip_tables(tbl, s2_v1=0.754):
    rate = dict(flip_rate=0.2, flip_rate_lo=0.15, flip_rate_hi=0.25)
    rows = [dict(config=k, format="F1", pair=p, subset="all", source="pooled", status="ok", **rate)
            for k in PF.ORDER for p in ("V0-V1", "V0-V2")]
    pd.DataFrame(rows).to_csv(tbl / "e_flip_rates_pooled.csv", index=False)
    configs = {"S1": ",".join(S1_KEYS), "baseline": "qwen_labelprob", "S2": ",".join(PF.S2_KEYS)}
    rows = []
    for cls, cfgs in configs.items():
        for fmt, pair in (("F1", "V0-V1"), ("F1", "V0-V2"), ("F2", "V0-V1")):
            r = dict(rate, flip_rate=s2_v1, flip_rate_lo=s2_v1 - 0.02, flip_rate_hi=s2_v1 + 0.02) \
                if (cls, fmt, pair) == ("S2", "F1", "V0-V1") else rate
            rows.append(dict(model_class=cls, format=fmt, pair=pair, source="pooled", status="ok",
                             configs=cfgs, **r))
    pd.DataFrame(rows).to_csv(tbl / "e_flip_by_class_pooled.csv", index=False)


def test_esc_turns_curly_quotes_into_latex_quotes():
    assert PF.esc("the stranger’s request") == "the stranger's request"
    assert PF.esc("“yes” or ‘no’") == "``yes'' or `no'"


def test_fig6_counts_system_one_configs_and_reads_the_s2_rate_from_the_data(dirs, monkeypatch):
    tbl, paper = dirs
    _flip_tables(tbl)
    fl = pd.read_csv(tbl / "e_flip_rates_pooled.csv")
    m = (fl.config == "s2_qwen06_off") & (fl.pair == "V0-V1")
    fl.loc[m, ["flip_rate", "flip_rate_lo", "flip_rate_hi"]] = [0.754, 0.733, 0.775]
    fl.to_csv(tbl / "e_flip_rates_pooled.csv", index=False)
    ticks = {}

    def capture(fig, name):
        ticks[name] = [t.get_text() for t in fig.axes[1].get_xticklabels()]
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.fig6_rq4_flip()
    assert ticks["fig6_rq4_flip"][0] == "Typed\n(mean of 5)"
    assert ticks["fig6_rq4_flip"][2] == f"Generative\n(mean of {len(PF.S2_KEYS)})"
    cap = (paper /"figures" / "fig6_rq4_flip.tex").read_text(encoding="utf-8")
    assert "Qwen3-0.6B on 75.4\\%" in cap and "Qwen3.6-35B on 20.0\\%" in cap
    assert "Qwen3.6-35B-Think ran the choice format (F1) only" in cap
    assert "not run" not in cap
    assert "under V2 the yes/no prompts are the V0 prompts, so (b) has no yes/no V2 bar" in cap


def test_noise_floor_table_leaves_out_moral_machine_ratios_and_shows_mammoth(dirs):
    tbl, paper = dirs
    sources = ["pooled", "moral_machine", "moca"]
    pd.DataFrame([dict(source=s, n_items=10, median_human_n=500 if s == "moral_machine" else 25,
                       floor_plugin=0.01, floor_bayes=0.01) for s in sources]).to_csv(tbl / "f_noise_floor.csv", index=False)
    pd.DataFrame([dict(config=k, source=s, ratio_bayes=321.0 if s == "moral_machine" else 6.5)
                  for k in ["baseline_uniform", "mammoth_27b", "openjev_deberta"] for s in sources]
                 ).to_csv(tbl / "f_noise_floor_ratio.csv", index=False)
    PF.a36_noise_floor()
    tex = (paper / "tables" / "a36_noise_floor.tex").read_text(encoding="utf-8")
    assert "& Mammoth &" in tex
    mm = next(line for line in tex.splitlines() if line.startswith("Moral Machine &"))
    assert "321.0" not in tex and "6.5" not in mm and "--" in mm
    assert "6.5" in next(line for line in tex.splitlines() if line.startswith("Pooled &"))
    assert "Ratios are not given for Moral Machine" in tex


def test_a1_caption_describes_the_cut_subset_and_computes_the_largest_change(dirs):
    tbl, paper = dirs
    cols = dict(n=100, jsd_lo=0.0, jsd_hi=0.2, dist_ce=0.1, soft_brier=0.1, kl=0.1, abs_ent_ce=0.1,
                rank_cs=0.5, ece=0.1)
    rows = []
    for k in PF.ORDER_U:
        for sub in ("all", "no_truncated", "no_single_user"):
            jsd = 0.100 + (0.012 if (k, sub) == ("laya_td", "no_truncated") else 0.0)
            rows.append(dict(config=k, subset=sub, source="pooled", jsd=jsd, **cols))
    pd.DataFrame(rows).to_csv(tbl / "a_metrics_pooled.csv", index=False)
    PF.a1_rq1_full()
    cap = (paper /"tables" / "a01_rq1_full.tex").read_text(encoding="utf-8")
    assert "any model had to cut" in cap
    assert "0.012 or less" in cap


def _h2_table(tbl):
    rows = []
    for k in PF.ORDER:
        rho, p = {"mammoth_27b": (0.400, 1e-20), "gliclass_edge": (0.093, 6e-4),
                  "s2_qwen06_off": (-0.057, 0.11)}.get(k, (0.01, 1.0))
        rows.append(dict(config=k, subset="all", source="pooled", status="ok", family="H2",
                         rho=rho, rho_lo=rho - 0.04, rho_hi=rho + 0.04, p=p, p_holm=p))
    pd.DataFrame(rows).to_csv(tbl / "a_h2_entropy_pooled.csv", index=False)


def test_fig4_shows_every_interval_and_names_the_significant_configurations(dirs, monkeypatch):
    tbl, paper = dirs
    _h2_table(tbl)
    xlim = {}

    def capture(fig, name):
        xlim[name] = fig.axes[0].get_xlim()
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.fig4_rq2_entropy()
    assert xlim["fig4_rq2_entropy"][1] >= 0.44   # Mammoth-27B's interval ends at 0.44
    cap = (paper /"figures" / "fig4_rq2_entropy.tex").read_text(encoding="utf-8")
    assert f"after correction for the {PF.WORDS[len(PF.ORDER)]} comparisons" in cap
    assert "Mammoth-27B ($\\rho=0.40$)" in cap
    assert "GLiClass-Edge ($\\rho=0.09$, negligible in size)" in cap


def test_order_bias_caption_reads_the_value_and_definition_from_the_analysis(dirs, monkeypatch):
    tbl, paper = dirs
    rows = [dict(config=k, subset="all", source=src, status="ok",
                 order_bias=-0.2672 if k == "s2_qwen06_off" else 0.01, order_bias_lo=-0.3,
                 order_bias_hi=0.1) for k in PF.ORDER for src in ["pooled", *PF.SRC_ORDER]]
    t = pd.DataFrame(rows)
    t[t.source == "pooled"].to_csv(tbl / "e_order_bias_pooled.csv", index=False)
    t[t.source != "pooled"].to_csv(tbl / "e_order_bias_by_source.csv", index=False)
    monkeypatch.setattr(PF, "save_fig", lambda fig, name: PF.plt.close(fig))
    PF.a18_order_bias()
    cap = (paper /"figures" / "a18_order_bias.tex").read_text(encoding="utf-8")
    assert "$-0.27$ pooled" in cap
    assert "V0 and V1" in cap


def test_h4_table_caption_reads_the_system_two_flip_rate_from_the_analysis(dirs):
    tbl, paper = dirs
    _flip_tables(tbl)
    fl = pd.read_csv(tbl / "e_flip_rates_pooled.csv")
    fl.loc[(fl.config == "s2_qwen06_off") & (fl.pair == "V0-V1"), "flip_rate"] = 0.7543
    fl.to_csv(tbl / "e_flip_rates_pooled.csv", index=False)
    test = dict(config_a="laya_td", config_b="s2_qwen06_off", format="F1", pair="V0-V1", n_items=10,
                diff=-0.5, diff_lo=-0.6, diff_hi=-0.4, p_mcnemar=1e-5, p_holm=1e-5, status="ok")
    pd.DataFrame([dict(test, source="pooled")]).to_csv(tbl / "e_h4_tests_pooled.csv", index=False)
    pd.DataFrame([dict(test, source="moca")]).to_csv(tbl / "e_h4_tests_by_source.csv", index=False)
    PF.a19_h4_full()
    cap = (paper /"tables" / "a19_h4_full.tex").read_text(encoding="utf-8")
    assert "Qwen3-0.6B 75\\%" in cap
    assert "against Qwen3-0.6B, none flips significantly more" in cap


def test_fig5_compares_every_system_one_configuration_with_system_two(dirs, monkeypatch):
    tbl, _ = dirs
    di = [dict(config=k, subset="all", source="pooled", estimand=e, di=0.5, di_lo=0.45, di_hi=0.55,
               human_di=0.555, human_di_lo=0.51, human_di_hi=0.60)
          for k in PF.ORDER for e in ("variant_mean", "v0")]
    pd.DataFrame(di).to_csv(tbl / "d_h3_di_pooled.csv", index=False)
    s1 = [k for k, m in PF.load_models_yaml().items()
          if m.get("model_class") == "S1" and not m.get("extension_only")]
    ts = [dict(config_a=k, config_b="s2_qwen06_off", estimand=e, source="pooled", status="ok",
               diff=-0.05, diff_lo=-0.1, diff_hi=0.0, p_primary_holm=0.01)
          for k in s1 for e in ("variant_mean", "v0")]
    pd.DataFrame(ts).to_csv(tbl / "d_h3a_tests_pooled.csv", index=False)
    rows = {}

    def capture(fig, name):
        rows[name] = [t.get_text() for t in fig.axes[1].get_yticklabels()]
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.fig5_rq3_di()
    # not run yet: Jev 1.13; the vLLM-SR d3 models (runs started 2026-11-27, added to ORDER once
    # scored)
    not_run = {"jev_1130", "d3_edge", "d3_lite", "d3_nano", "d3_mini", "d3_flash"}
    assert sorted(rows["fig5_rq3_di"]) == sorted(PF.NAME[k] for k in s1 if k not in not_run)


def test_floats_index_is_written_next_to_the_floats(dirs, monkeypatch):
    _, paper = dirs
    monkeypatch.setattr(PF, "ROOT", paper.parent)   # nothing may be written into the real repo
    PF.register("Fig 6", "fig:rq4_flip", "figure*", "figures/fig6_rq4_flip.tex", "flip rates")
    PF.write_floats_md()
    text = (paper / "FLOATS.md").read_text(encoding="utf-8")
    assert "`fig:rq4_flip`" in text
    assert "paper/acl" in text and "ICML" not in text


def test_tab4_compares_every_system_one_model_with_every_system_two_config(dirs):
    tbl, paper = dirs
    di = [dict(config=k, subset="all", source="pooled", estimand=e, di=0.5, di_lo=0.45, di_hi=0.55,
               human_di=0.555, human_di_lo=0.51, human_di_hi=0.60)
          for k in PF.ORDER for e in ("variant_mean", "v0")]
    pd.DataFrame(di).to_csv(tbl / "d_h3_di_pooled.csv", index=False)
    s1 = PF.s1_keys()
    ts = [dict(config_a=a, config_b=b, estimand="variant_mean", source="pooled", status="ok",
               diff=-0.123 if a == "gliclass_edge" else -0.05, diff_lo=-0.2, diff_hi=0.0, p_primary_holm=0.01)
          for a in s1 for b in PF.S2_KEYS]
    pd.DataFrame(ts).to_csv(tbl / "d_h3a_tests_pooled.csv", index=False)
    pd.DataFrame([dict(family="H3b", config_a="s2_qwen36_on", config_b="s2_qwen36_off", estimand="variant_mean",
                       source="pooled", status="ok", diff=0.0756, diff_lo=0.0246, diff_hi=0.1272,
                       p_primary_holm=0.0042)]).to_csv(tbl / "d_h3b_tests_pooled.csv", index=False)
    PF.tab4_rq3()
    tex = (paper / "tables" / "tab4_rq3.tex").read_text(encoding="utf-8")
    gl = next(l for l in tex.splitlines() if l.startswith("GLiClass-Edge"))
    assert gl.count("$-$0.12") == 0 and gl.count("-0.12 [") == len(PF.S2_KEYS)   # every comparator, GLiClass included
    assert f"corrected for the {len(s1) * len(PF.S2_KEYS)} comparisons" in tex
    assert "Qwen3.6-35B-Think minus Qwen3.6-35B: $+0.076$ [0.025, 0.127], corrected $p=0.004$" in tex


def test_small_multiples_draw_one_panel_per_configuration(dirs, monkeypatch):
    probs = pd.DataFrame([dict(source="moca", h_first=0.5, p_first=0.9)])
    monkeypatch.setattr(PF, "f1_probs", lambda config, variant="V0": probs)
    titles = {}

    def capture(fig, name):
        titles[name] = [ax.get_title() for ax in fig.axes if ax.get_visible()]
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.a6_scatter_probs()
    assert len(titles["a06_prob_scatter"]) == len(PF.ORDER)
    assert any(t.startswith(PF.NAME[PF.ORDER[-1]]) for t in titles["a06_prob_scatter"])


def test_run_cost_counts_a_resumed_run_once(dirs, tmp_path, monkeypatch):
    log = tmp_path / "RUNLOG.md"
    line = ("| d | `typedmoral.run s2_qwen36_on` (test, 1807 items, F1 x V0/V1/V2, draws 10, 5421 distinct prompts){extra} | m | "
            "calls {c}, cache hits {h}, wall {w} s |\n")
    log.write_text(line.format(extra=", first segment", c=17340, h=0, w=11864)
                   + line.format(extra="", c=36870, h=17340, w=20803), encoding="utf-8")
    monkeypatch.setattr(PF, "RUNLOG", log)
    PF.a29_run_cost()
    tex = (dirs[1] / "tables" / "a29_run_cost.tex").read_text(encoding="utf-8")
    row = next(l for l in tex.splitlines() if l.startswith(PF.NAME["s2_qwen36_on"]))
    assert row.startswith(f"{PF.NAME['s2_qwen36_on']} & 5,421 & 54,210 & ")


def test_fig2_caption_calls_a_difference_only_when_its_interval_excludes_zero():
    cmp = {(k, col, g): (0.05, 0.02, 0.08)     # significantly further from people than uniform
           for k in PF.ORDER for col, groups in (("source", PF.SRC_ORDER), ("agreement_bin", PF.AGR_ORDER))
           for g in groups}
    cmp[("mammoth_27b", "source", "moral_machine")] = (-0.011, -0.017, -0.005)
    cmp[("mammoth_27b", "agreement_bin", "high")] = (-0.09, -0.10, -0.08)
    cmp[("mammoth_27b", "source", "moralexceptqa")] = (-0.008, -0.029, 0.012)
    cmp[("gliclass_edge", "source", "scruples_anecdotes")] = (-0.006, -0.02, 0.01)   # below zero, but not significant
    txt = PF._below_uniform_text(cmp)
    assert "Mammoth-27B is closer on Moral Machine and in the high agreement bin and level on MoralExceptQA" in txt
    assert "GLiClass-Edge is level on Scruples anecdotes" in txt
    assert "Laya-TD" not in txt


def test_fig7_shows_only_configurations_that_ran_three_formats(dirs, monkeypatch):
    tbl, _ = dirs
    pairs = {p: 0.5 for p in ("F1-F2", "F1-F3", "F2-F3")}
    keys = PF.multi_format(PF.ORDER)
    assert "s2_qwen36_on" not in keys and "s2_qwen36_off" in keys
    pd.DataFrame([dict(config=k, status="ok", source="pooled", **pairs) for k in keys]) \
        .to_csv(tbl / "e_format_agreement_pooled.csv", index=False)
    pd.DataFrame([dict(model_class="S1", status="ok", **pairs)]).to_csv(tbl / "e_format_by_class_pooled.csv", index=False)
    rows = {}

    def capture(fig, name):
        rows[name] = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.fig7_rq5_format()
    assert rows["fig7_rq5_format"] == [PF.NAME[k] for k in keys] + ["Typed mean"]


def test_main_text_floats_stay_at_the_top_and_appendix_floats_may_fill_pages(dirs):
    _, paper = dirs
    PF.table_wrapper("tab3_rq1", "cap", "tab:rq1", ["x"])
    PF.table_wrapper("a02_rq1_source", "cap", "tab:a_rq1_source", ["x"])
    assert (paper / "tables" / "tab3_rq1.tex").read_text(encoding="utf-8").startswith("\\begin{table}[t]")
    assert (paper / "tables" / "a02_rq1_source.tex").read_text(encoding="utf-8").startswith("\\begin{table}[tbp]")


def test_h3a_table_marks_v0_by_corrected_p_and_sources_by_their_interval(dirs):
    tbl, paper = dirs
    base = dict(config_a="laya_td", status="ok", family="H3a")
    pooled = [dict(base, config_b=b, estimand="v0", source="pooled", diff=d, diff_lo=d - 0.05, diff_hi=d + 0.05,
                   p_primary_holm=p) for b, d, p in (("s2_qwen06_off", 0.10, 0.002), ("s2_qwen36_off", -0.12, 0.2),
                                                       ("s2_qwen36_on", -0.27, 0.002))]
    by_src = [dict(base, config_b=b, estimand="variant_mean", source=s, diff=d, diff_lo=lo, diff_hi=hi, p_primary_holm=None)
              for b in PF.S2_KEYS for s, d, lo, hi in (("moralexceptqa", -0.09, -0.15, -0.03), ("moca", 0.21, -0.05, 0.40))]
    pd.DataFrame(pooled).to_csv(tbl / "d_h3a_tests_pooled.csv", index=False)
    pd.DataFrame(by_src).to_csv(tbl / "d_h3a_tests_by_source.csv", index=False)
    pd.DataFrame([dict(config_a="s2_qwen36_on", config_b="s2_qwen36_off", status="ok", estimand="variant_mean", source=s,
                       diff=d, diff_lo=d - 0.06, diff_hi=d + 0.06) for s, d in (("moralexceptqa", 0.1), ("moca", -0.018))]
                 ).to_csv(tbl / "d_h3b_tests_by_source.csv", index=False)
    PF.a11_h3a_full()
    tex = (paper / "tables" / "a11_h3a_full.tex").read_text(encoding="utf-8")
    row = next(line for line in tex.splitlines() if line.startswith("Laya-TD &"))
    cells = [c.strip() for c in row.rstrip("\\ ").split("&")[1:]]
    assert cells[:3] == ["$+0.10$$^{*}$", "$-0.09$$^{*}$", "$+0.21$"]      # V0 corrected p; MEQA interval; MoCa interval crosses 0
    assert cells[3] == "$-0.12$"                                             # corrected p above 0.05
    assert "MoCa $-0.018$" in tex


def test_tmlr_variant_floats_freely_and_keeps_column_figures_at_natural_size(dirs):
    _, paper = dirs
    (paper.parent / "tmlr").mkdir()
    PF.fig_wrapper("fig1_mm_shift", "cap", "fig:teaser")              # column width, main text in ACL
    PF.fig_wrapper("fig6_rq4_flip", "cap", "fig:rq4_flip", wide=True)
    acl = (paper / "figures" / "fig1_mm_shift.tex").read_text(encoding="utf-8")
    narrow = (paper.parent / "tmlr" / "figures" / "fig1_mm_shift.tex").read_text(encoding="utf-8")
    wide = (paper.parent / "tmlr" / "figures" / "fig6_rq4_flip.tex").read_text(encoding="utf-8")
    assert acl.startswith("\\begin{figure}[t]") and "[width=\\columnwidth]" in acl
    assert narrow.startswith("\\begin{figure}[htbp]") and "\\includegraphics{figures/fig1_mm_shift.pdf}" in narrow
    assert wide.startswith("\\begin{figure}[htbp]") and wide.rstrip().endswith("\\end{figure}")
    assert "[width=\\textwidth]" in wide
