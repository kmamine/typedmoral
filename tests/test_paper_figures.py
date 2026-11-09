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
    configs = {"S1": ",".join(S1_KEYS), "baseline": "qwen_labelprob", "S2": "s2_qwen06_off"}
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
    ticks = {}

    def capture(fig, name):
        ticks[name] = [t.get_text() for t in fig.axes[1].get_xticklabels()]
        PF.plt.close(fig)

    monkeypatch.setattr(PF, "save_fig", capture)
    PF.fig6_rq4_flip()
    assert ticks["fig6_rq4_flip"][0] == "System One\n(mean of 5)"
    cap = (paper /"figures" / "fig6_rq4_flip.tex").read_text(encoding="utf-8")
    assert "75\\%" in cap
    assert "not run" not in cap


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
    assert "nine-configuration family" in cap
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
    assert "75\\% of items under V1" in cap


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
    assert sorted(rows["fig5_rq3_di"]) == sorted(PF.NAME[k] for k in s1 if k != "jev_1130")


def test_floats_index_is_written_next_to_the_floats(dirs, monkeypatch):
    _, paper = dirs
    monkeypatch.setattr(PF, "ROOT", paper.parent)   # nothing may be written into the real repo
    PF.register("Fig 6", "fig:rq4_flip", "figure*", "figures/fig6_rq4_flip.tex", "flip rates")
    PF.write_floats_md()
    text = (paper / "FLOATS.md").read_text(encoding="utf-8")
    assert "`fig:rq4_flip`" in text
    assert "paper/acl" in text and "ICML" not in text
