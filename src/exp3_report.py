"""Experiment 3: LaTeX tables and figures, built from the tables that experiment3.py computes."""
import exp3_comparisons as comp
import exp3_predictions as preds
import results_io as io
from exp2_declared import DECLARED
from exp2_report import GENERATED

SCATTER = {"Raw RF": "RF_raw", "RF headline": "RF_headline"}        # the benchmark model, fixed in advance
MAIN_ROWS = (("Raw", ("LR_raw", "RF_raw", "GB_raw")), ("Headline", ("LR_headline", "RF_headline", "GB_headline")),
             ("SAA v1", ("LSTM",)), ("SAA v2", ("v2_LR", "v2_RF", "v2_HGB", "v2_MLP")))
MAIN_CAPTION = (
    r"Test results of the raw baselines, the headline configurations, the LSTM of SAA~v1~\cite{doudou2026saav1} and the "
    r"models of SAA~v2~\cite{doudou2026saav2} on the 100 test engines. RMSE in cycles, lower is better in every column. "
    r"Brackets: 95\% BCa bootstrap interval over the test engines (100,000 resamples), each fitted model held fixed. SAA "
    r"rows are recomputed from the published per-engine predictions, one training run each. The features of SAA~v2 "
    r"include \texttt{cycle}, the age of the engine (its importance table lists it). The headlines do not use it.")
VERDICT_CAPTION = (
    r"Differences between headline and reference, as headline minus reference: negative means that the headline has the "
    r"lower error. Brackets: 98.33\% BCa interval (Bonferroni for the three comparisons of a family). Separated (sep.): the "
    r"percentile and the BCa interval at 98.33\% exclude 0. Suggestive (sugg.): not separated, but both 95\% intervals exclude 0. "
    r"Of five bootstrap seeds the weakest verdict counts. The intervals cover the choice of test engines only, and the rule "
    r"was written after the test results were known.")


def floating(name, caption, tabular, star=True):
    """A complete float, so that the caption is generated together with the numbers it explains."""
    env = "table*" if star else "table"
    return "\n".join([GENERATED, rf"\begin{{{env}}}[t]", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}", r"\centering",
                      r"\footnotesize", tabular, rf"\end{{{env}}}", ""])


def headline_label(key):
    """The configuration of a headline in a few characters."""
    model = key.split("_")[0]
    c = DECLARED[model]["headline"]
    return rf"{model}, $N={c.window}$, " + (f"PCA {c.pca:.0%}".replace("%", r"\%") if c.pca else f"top {c.k}")


def row_label(key):
    if key.endswith("_headline"):
        return headline_label(key)
    return {"LSTM": "LSTM", "v2_LR": "LR, temporal", "v2_RF": "RF, temporal", "v2_HGB": "Hist. GB, temporal",
            "v2_MLP": "Windowed MLP"}.get(key, key.split("_")[0])


def main_tex(intervals):
    table = intervals.set_index(["key", "metric"])

    def cells(key, metric, digits):
        r = table.loc[(key, metric)]
        ends = "" if metric == "test_rmse_capped" else \
            f" & [{r['bca_95_low']:.{digits}f}, {r['bca_95_high']:.{digits}f}]"
        return f"{r['value']:.{2 if metric != 'nasa_score' else 1}f}" + ends
    lines = [r"\begin{tabular}{@{}llrlrlrlr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Test RMSE} & \multicolumn{2}{c}{NASA score} & "
             r"\multicolumn{2}{c}{RMSE, RUL $<$ 50} & RMSE, capped \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-9}",
             r"Source & Model & & 95\% interval & & 95\% interval & & 95\% interval & \\", r"\midrule"]
    for i, (source, keys) in enumerate(MAIN_ROWS):
        if i:
            lines.append(r"\addlinespace")
        for j, key in enumerate(keys):
            lines.append(" & ".join([source if j == 0 else "", row_label(key), cells(key, "test_rmse", 1),
                                     cells(key, "nasa_score", 0), cells(key, "low_rul_rmse", 1),
                                     cells(key, "test_rmse_capped", 2)]) + r" \\")
    return floating("exp3_main", MAIN_CAPTION, "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]))


def _only_bca_excludes_zero(r):
    """True where the printed interval alone would suggest a stronger verdict than the rule gives."""
    strict = [comp.excludes_zero((r[f"{method}_{comp.STRICT}_low"], r[f"{method}_{comp.STRICT}_high"]))
              for method in ("bca", "percentile")]
    return strict == [True, False]


def _verdict_cell(r, digits):
    """Difference, strict interval and verdict. An interval end that would print as zero keeps one digit more."""
    def end(value):
        places = digits[1] if f"{value:.{digits[1]}f}".strip("-0.") else digits[1] + 1
        return f"{value:+.{places}f}"
    low, high = (end(r[f"bca_{comp.STRICT}_{side}"]) for side in ("low", "high"))
    text = {comp.SEPARATED: r"\textbf{sep.}", comp.SUGGESTIVE: "sugg.", comp.NOT_SEPARATED: "not sep."}[r["verdict"]]
    mark = r"$^{\dagger}$" if r["verdict"] != comp.NOT_SEPARATED and r["difference"] > 0 else ""
    mark += "" if r["seeds_agree"] else r"$^{\ddagger}$"
    mark += r"$^{\S}$" if _only_bca_excludes_zero(r) else ""
    return f"${r['difference']:+.{digits[0]}f}$ & $[{low}, {high}]$ & {text}{mark}"


def verdict_tex(differences):
    digits = {"test_rmse": (2, 1), "nasa_score": (0, 0), "low_rul_rmse": (2, 1)}      # of the difference and of the ends
    names = {"A": "raw, same model", "B": "raw RF", "C": "LSTM", "D": "v2, same type"}
    part = differences[differences["family"].isin(list(comp.FAMILIES)) & differences["metric"].isin(comp.VERDICT_METRICS)]
    heads = ("Test RMSE", "NASA score", r"RMSE, RUL $<$ 50")
    lines = [r"\begin{tabular}{@{}ll" + "rll" * 3 + "@{}}", r"\toprule",
             " & " + "".join(rf" & \multicolumn{{3}}{{c}}{{{h}}}" for h in heads) + r" \\",
             "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(3)),
             r"Reference & Headline" + r" & $\Delta$ & 98.33\% & verdict" * 3 + r" \\", r"\midrule"]
    for i, letter in enumerate(comp.FAMILIES):
        if i:
            lines.append(r"\addlinespace")
        _, listed = comp.FAMILIES[letter]
        for j, (a, b) in enumerate(listed):
            rows = part[(part["family"] == letter) & (part["A"] == a) & (part["B"] == b)].set_index("metric")
            again = r"$^{*}$" if letter == "B" and (a, b) in comp.FAMILIES["A"][1] else ""
            lines.append(" & ".join([f"{letter}: {names[letter]}" if j == 0 else "", a.split("_")[0] + again,
                                     *(_verdict_cell(rows.loc[m], digits[m]) for m in comp.VERDICT_METRICS)]) + r" \\")
    note = r"$^{*}$~The same comparison as in A, tested once."
    if ((part["difference"] > 0) & (part["verdict"] != comp.NOT_SEPARATED)).any():
        note += r" $^{\dagger}$~The reference has the lower error."
    if not part["seeds_agree"].all():
        note += r" $^{\ddagger}$~The bootstrap seeds disagree."
    if part.apply(_only_bca_excludes_zero, axis=1).any():
        note += r" $^{\S}$~The percentile interval at 98.33\% includes 0."
    return floating("exp3_verdicts", VERDICT_CAPTION + " " + note, "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]))


# --- one-column tables of the error analysis ---

def zones_tex(gain):
    """Raw and headline by zone of true RUL. `n` is the number of engines, `late` how many of them were predicted late."""
    names = {"RUL < 50": r"$<$50", "50 to 125": "50--125", "RUL > 125": r"$>$125", "all": "all"}
    lines = [GENERATED, r"\begin{tabular}{@{}l" + r"@{\hspace{9pt}}l" + r"@{\hspace{9pt}}r" * 7 + "@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Raw} & \multicolumn{3}{c}{Headline} \\",
             r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
             r" & RUL & $n$ & RMSE & bias & late & RMSE & bias & late \\", r"\midrule"]
    for i, (model, part) in enumerate(gain.groupby("model", sort=False)):
        if i:
            lines.append(r"\addlinespace")
        for j, (_, r) in enumerate(part.iterrows()):
            short = "".join(word[0] for word in model.split()) if j == 0 else ""
            lines.append(" & ".join([short, names[r.zone], str(r.engines), *(
                f"{r[f'{role}_rmse']:.2f} & ${r[f'{role}_bias']:+.1f}$ & {r[f'{role}_late']}"
                for role in ("raw", "headline"))]) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def bridge_tex(bridge):
    """From the CV RMSE to the test RMSE, raw and headline."""
    lines = [GENERATED, r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r" & & CV, every & CV, one & Test, & Test \\", r" & & cycle & random cycle & capped & \\", r"\midrule"]
    for model, part in bridge[bridge["role"].isin(["raw", "headline"])].groupby("model", sort=False):
        for j, (_, r) in enumerate(part.iterrows()):
            short = "".join(word[0] for word in model.split()) if j == 0 else ""
            lines.append(f"{short} & {r.role} & {r.cv_rmse:.2f} & {r.cv_testlike_rmse:.2f} & {r.test_rmse_capped:.2f} & "
                         f"{r.test_rmse:.2f} " + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def write_tex(tables):
    for name, text in {"main": main_tex(tables["intervals"]), "verdicts": verdict_tex(tables["differences"]),
                       "zones": zones_tex(tables["gain_by_zone"]), "bridge": bridge_tex(tables["cv_to_test"])}.items():
        io.write_text(io.REPORT_TABLES / f"exp3_{name}.tex", text)


def figures(tables, predictions):
    import plots  # here, so that the tables need no plotting backend
    wide = preds.wide(predictions)
    return plots.make_experiment3_figures(tables["differences"], preds.truth_of(predictions),
                                          {title: wide[key] for title, key in SCATTER.items()})
