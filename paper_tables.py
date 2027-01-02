"""Usage: python paper_tables.py [--out ../paper/tables]

LaTeX tables of the paper, only from the files in results/. The published values of the literature table are typed here
with their page; the sources are checked in ../notes/literature_table.md."""
import argparse
import json
from pathlib import Path

RESULTS = Path("results/dota")
NAMES = {"middle": "Closeness to the middle", "anomaly_frequency": "Frequency in training", "flow prediction": "Flow prediction",
         "color histogram": "Color histogram change", "HOF + GMM": "HOF, Gaussian mixture", "HOG + HOF + MBH, kNN": "HOG, HOF and MBH, nearest neighbor",
         "Bayesian surprise": "Bayesian surprise", "ConvAE, 3 seeds": "Convolutional autoencoder", "future frame, 3 seeds": "Future frame prediction",
         "videomae surprise": "VideoMAE, prediction error", "videomae average": "VideoMAE, context average", "videomae copy": "VideoMAE, copy",
         "videomae untrained": "VideoMAE, untrained decoder", "videomae kNN": "VideoMAE, nearest neighbor", "vjepa2 surprise": "V-JEPA 2, surprise",
         "vjepa2 average": "V-JEPA 2, context average", "vjepa2 copy": "V-JEPA 2, copy", "vjepa2 untrained": "V-JEPA 2, untrained predictor",
         "vjepa2 kNN": "V-JEPA 2, nearest neighbor", "vjepa2 surprise, step 1": "V-JEPA 2, surprise, step 1 (secondary)",
         "sparse combinations": "Sparse combinations", "ConvAE, step 20,000": "Convolutional autoencoder, last step",
         "future frame, step 120,000": "Future frame prediction, last step"}
GROUPS = {"No image": ("middle", "anomaly_frequency"),
          "Hand-crafted": ("flow prediction", "color histogram", "HOF + GMM", "HOG + HOF + MBH, kNN", "Bayesian surprise"),
          "Trained, pixels": ("ConvAE, 3 seeds", "future frame, 3 seeds"),
          "Frozen, pixels": ("videomae surprise", "videomae average", "videomae copy", "videomae untrained", "videomae kNN"),
          "Frozen, latent": ("vjepa2 surprise", "vjepa2 average", "vjepa2 copy", "vjepa2 untrained", "vjepa2 kNN", "vjepa2 surprise, step 1")}
MAIN = "vjepa2 surprise"
AGAINST = ("anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "vjepa2 average")
ENCODERS = {"vjepa2": "V-JEPA 2", "videomae": "VideoMAE"}
CONTROLS = {"": "Trained predictor", " average": "Context average", " copy": "Copy"}


def cell(v, sign=""):
    return f"{v[0]:{sign}.1f} [{v[1]:{sign}.1f}, {v[2]:{sign}.1f}]".replace("-", "$-$").replace("+", "$+$")


def tabular(columns, head, rows):
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"  \toprule", "  " + " & ".join(head) + r" \\", r"  \midrule",
                      *("  " + (r if r == r"\midrule" else " & ".join(r) + r" \\") for r in rows), r"  \bottomrule", r"\end{tabular}"]) + "\n"


def grouped(rows, metrics, groups=GROUPS):
    out = []
    for name, methods in groups.items():
        out += [r"\midrule"] * bool(out)
        out += [[rf"\multicolumn{{{len(metrics) + 1}}}{{l}}{{\emph{{{name}}}}}"]]
        out += [[rf"\quad {NAMES[m]}", *(cell(rows[m][k]) for k in metrics)] for m in methods]
    return out


def twins(t, write):
    """Tables of the latent and pixel twins, from the results of their test run and of the control with a changed order."""
    whole, common = t["results"]["all"]
    diff = {"all": whole["diff"], "common": common["diff"], "source": t["by_source"][0]["diff"]}
    rows = []
    for e, name in ENCODERS.items():
        rows += [r"\midrule"] * bool(rows) + [[rf"\multicolumn{{4}}{{l}}{{\emph{{Encoder: {name}}}}}"]]
        rows += [[rf"\quad {n}", *(cell(whole["rows"][f"{e} {k}{c}"]["auc_onset"]) for k in ("latent", "pixel")),
                  cell(diff["all"][f"{e} latent{c} - {e} pixel{c}"]["auc_onset"], "+")] for c, n in CONTROLS.items()]
    write("twins", tabular("lccc", ["Prediction", "Latent target", "Pixel target", "Latent minus pixel"], rows))
    pairs = [(f"{n}, latent $-$ pixel", f"{e} latent - {e} pixel") for e, n in ENCODERS.items()]
    means = [(f"{n}, {k} twin $-$ average", f"{e} {k} - {e} {k} average") for e, n in ENCODERS.items() for k in ("latent", "pixel")]
    line = lambda n, d: [n, *(cell(diff[s][d]["auc_onset"], "+") for s in diff)]
    write("twins_comparisons", tabular("lccc", ["Difference", "All frames", "Common frames", "All frames, by source video"], [
        *(line(*x) for x in pairs), r"\midrule", *(line(*x) for x in means)]))

    rows = []
    for e, name in ENCODERS.items():
        for k in ("latent", "pixel"):
            rows += [r"\midrule"] * bool(rows) + [[rf"\multicolumn{{5}}{{l}}{{\emph{{{name}, {k} target}}}}"]]
            other = {"vjepa2 latent": {", max_s1": "Trained, maximum of the regions"}, "vjepa2 pixel": {", mean_s1": "Trained, mean of the regions"}}.get(f"{e} {k}", {})
            rows += [[rf"\quad {n}", *(cell(whole["rows"][f"{e} {k}{c}"][m]) for m in ("auc", "auc_minmax", "auc_position", "auc_onset"))]
                     for c, n in ({"": "Trained predictor"} | other | {" average": "Context average", " copy": "Copy", " constant": "Constant", " untrained": "Untrained predictor"}).items()]
    write("twins_all", tabular("lcccc", ["Prediction", "Frame-level AUC", "Min-max AUC", "Stratified AUC", "Onset AUC"], rows))
    ego, other = (t["results"][s][0] for s in ("ego", "non_ego"))
    write("twins_subsets", tabular("lcc", ["Onset AUC", f"Ego ({ego['clips']} clips)", f"Non-ego ({other['clips']} clips)"], [
        [NAMES["anomaly_frequency"], *(cell(s["rows"]["anomaly_frequency"]["auc_onset"]) for s in (ego, other))],
        *([f"{n}, {k} twin", *(cell(s["rows"][f"{e} {k}"]["auc_onset"]) for s in (ego, other))] for e, n in ENCODERS.items() for k in ("latent", "pixel")),
        r"\midrule", *([n, *(cell(s["diff"][d]["auc_onset"], "+") for s in (ego, other))] for n, d in pairs + means)]))
    write("twins_alarms", tabular("lcccc", ["Method", "Average precision", "Recall", "False alarm rate", "Delay (frames)"], [
        [f"{n}, {k} twin", *(cell(common["rows"][f"{e} {k}"][m]) for m in ("ap", "recall", "false_alarms", "delay"))]
        for e, n in ENCODERS.items() for k in ("latent", "pixel")]))

    table = [[c.strip() for c in s.strip("|").split("|")] for s in (RESULTS / "twins_order.md").read_text().splitlines() if s.startswith("| v")]
    model = {"twin": "trained predictor", "average of the context": "context average"}
    sign = lambda v: v.replace("-", "$-$").replace("+", "$+$")
    write("twins_order", tabular("llcc", ["Model", "Order", "Error, change in \\%", "Onset AUC, change in points"], [
        [f"{ENCODERS[r[0]]}, {r[1]}, {model[r[2]]}" if r[3] == "reversed" else "", r[3], sign(r[5]), sign(r[7])]
        for r in table if r[3] != "original" and r[2] in model]))


def categories(path):
    """{method: values} and the names with their sizes, from the table of the .md file."""
    lines = path.read_text().split("## Categories")[1].splitlines()
    table = [[c.strip() for c in s.strip("|").split("|")] for s in lines if s.startswith("|") and not s.startswith("|---")]
    stop = next(i for i, r in enumerate(table) if i and r[0] == "method") if sum(r[0] == "method" for r in table) > 1 else len(table)
    return table[0][1:], {r[0]: r[1:] for r in table[1:stop]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="../paper/tables")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    test, profile, course = (json.loads((RESULTS / f"{n}.json").read_text()) for n in ("final_test_all", "profile_test", "course_dev"))
    pairs = json.loads((RESULTS / "final_twins_test.json").read_text())
    whole, common = test["results"]["all"]
    auc = ("auc", "auc_position", "auc_onset")

    def write(name, text):
        (out / f"{name}.tex").write_text("% written by paper_tables.py from results/; do not edit\n" + text)
    head = ["Method", "Frame-level AUC", "Stratified AUC", "Onset AUC"]
    write("main", tabular("lccc", head, grouped(whole["rows"], auc)))
    write("common", tabular("lccc", head, grouped(common["rows"], auc)))
    write("comparisons", tabular("lccc", ["Surprise of V-JEPA 2 minus", "All frames", "Common frames", "All frames, by source video"], [
        [NAMES[b], *(cell(s["diff"][f"{MAIN} - {b}"]["auc_onset"], "+") for s in (whole, common, test["by_source"][0]))] for b in AGAINST]))
    ego, other = (test["results"][s][0] for s in ("ego", "non_ego"))
    shown = ("anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "videomae surprise", "vjepa2 average", MAIN)
    write("subsets", tabular("lcc", ["Onset AUC", f"Ego ({ego['clips']} clips)", f"Non-ego ({other['clips']} clips)"], [
        *([NAMES[m], *(cell(s["rows"][m]["auc_onset"]) for s in (ego, other))] for m in shown), r"\midrule",
        *([f"Surprise of V-JEPA 2 $-$ {NAMES[b][0].lower() + NAMES[b][1:] if b in ('anomaly_frequency', 'future frame, 3 seeds') else NAMES[b]}",
           *(cell(s["diff"][f"{MAIN} - {b}"]["auc_onset"], "+") for s in (ego, other))] for b in AGAINST)]))
    alarms = ("ap", "recall", "false_alarms", "delay")
    write("alarms", tabular("lcccc", ["Method", "Average precision", "Recall", "False alarm rate", "Delay (frames)"], grouped(common["rows"], alarms)))
    parts = profile["results"]["all"]["parts"]["0"]
    titles = {"HOF + GMM": "HOF, Gaussian mixture", "V-JEPA 2 surprise, step 1": "V-JEPA 2, surprise, step 1", "V-JEPA 2 surprise": "V-JEPA 2, surprise"}
    write("parts", tabular("lcccc", ["Method", "Before the anomaly", "0--1.5 s after", "1.6--3.0 s after", "Later"], [
        ["Share of the pairs (\\%)", *(f"{v:.1f}" for v in parts["pairs"].values())], r"\midrule",
        *([t, *(cell(parts["auc"][m][g]) for g in parts["pairs"])] for m, t in titles.items())]))
    names, values = categories(RESULTS / "final_test_all.md")
    columns = ("anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "videomae surprise", "vjepa2 average", MAIN)
    write("categories", tabular("lrrrrrr", ["Category (clips)", "Frequency", "HOF", "Future frame", "VideoMAE", "Average", "Surprise"], [
        [n.replace("_", " "), *(values[m][i] for m in columns)] for i, n in enumerate(names)]))
    extra = {"All frames": whole, "Common frames": common}
    write("appendix_methods", tabular("llccc", ["Frames", *head], [
        [n if i == 0 else "", NAMES[m], *(cell(r["rows"][m][k]) for k in auc)] for n, r in extra.items()
        for i, m in enumerate(("sparse combinations", "ConvAE, step 20,000", "future frame, step 120,000"))]))
    dev, seen = course["sets"][0]["rows"], {"HOG + HOF + MBH, kNN": "HOG + HOF + MBH, kNN", "V-JEPA 2 tokens, kNN": "vjepa2 kNN"}
    labels = {"reduced pixels, kNN (*)": "Reduced pixels$^{*}$", "HOG + HOF + MBH, kNN": "HOG, HOF and MBH", "V-JEPA 2 tokens, kNN": "V-JEPA 2 tokens"}
    write("representations", tabular("lccc", ["Representation", "Frame-level AUC, dev.", "Onset AUC, dev.", "Onset AUC, test"], [
        [t, cell(dev[k]["auc"]), cell(dev[k]["auc_onset"]), cell(whole["rows"][seen[k]]["auc_onset"]) if k in seen else "not run"] for k, t in labels.items()]))

    lit = test["literature"]
    published = [
        "Unsupervised, published", ("Convolutional autoencoder, gray", "64.3", "yao2020when", "1,305", "min-max"),  # 16, Tab. 3, p. 12; clips p. 11
        ("Convolutional autoencoder, flow", "66.3", "yao2020when", "1,305", "min-max"),
        ("Future frame prediction (AnoPred)", "67.5", "yao2020when", "1,305", "min-max"),
        ("Object trajectories (TAD + ML)", "69.7", "yao2020when", "1,305", "min-max"),
        ("Ensemble", "73.0", "yao2020when", "1,305", "min-max"),
        ("MAMTCF", "76.6", "liang2023memory", "1,402", "min-max$^{\\dagger}$"),  # S1, Tab. II, p. 7; Norm p. 6
        ("AnoPred, as evaluated for Xen", "67.9", "ji2025expert", "1,490", "none"),  # S2, Tab. 3, p. 15; clips p. 13
        ("Ensemble, as evaluated for Xen", "68.4", "ji2025expert", "1,490", "none"),
        ("Xen", "74.4", "ji2025expert", "1,490", "none"),
        "With anomaly labels, published", ("TRN", "78.0", "yao2020when", "1,305", "n.s."),  # 16, Tab. 3, p. 12
        ("MOVAD", "82.2", "rossi2023memory", "n.s.", "n.s."),  # 19, Tab. 2, p. 4
        ("TTHF", "84.7", "liang2024text", "n.s.", "n.s."),  # 20, Tab. III, p. 8
        ("VAD-JEPA (repository)", "86.6", "vadjepa2026", "1,402", "none"),  # README.md:50, metrics.py
        ("DAPT-VideoMAE-L", "88.4", "orlova2025simplifying", "n.s.", "n.s.")]  # 21, Tab. 2, p. 6
    rows = []
    for r in published:
        rows += [r"\midrule"] * bool(rows) * isinstance(r, str)
        rows.append([rf"\multicolumn{{5}}{{l}}{{\emph{{{r}}}}}"] if isinstance(r, str) else
                    [rf"\quad {r[0]} \citep{{{r[2]}}}", r[1], "", r[3].replace(",", "{,}"), r[4]])
    rows += [r"\midrule", [r"\multicolumn{5}{l}{\emph{Ours}}"]]
    for m in ("middle", "anomaly_frequency", "HOF + GMM", "ConvAE, 3 seeds", "future frame, 3 seeds", "anopred_full", "videomae surprise", "vjepa2 average", MAIN,
              "vjepa2 surprise, step 1"):
        every, objects = lit[m]
        rows.append([rf"\quad {NAMES.get(m, 'AnoPred, all losses (check)')}", f"{objects:.1f}", f"{every:.1f}", "1{,}286 / 1{,}402", "min-max"])
    rows += [[rf"\quad V-JEPA 2, {k} twin", f"{pairs['literature'][f'vjepa2 {k}'][1]:.1f}", f"{pairs['literature'][f'vjepa2 {k}'][0]:.1f}",
              "1{,}286 / 1{,}402", "min-max"] for k in ("latent", "pixel")]
    write("literature", tabular("lcccc", ["Method", "AUC", "AUC, all clips", "Test clips", "Normalization"], rows))
    twins(pairs, write)
    print(f"{len(list(out.glob('*.tex')))} tables in {out}")


if __name__ == "__main__":
    main()
