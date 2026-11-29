"""Tables of the paper from the saved results.

Every run writes two files per seed to the results folder:
    <prefix>_<name>_seed<s>.csv          clean accuracy per test subject
    <prefix>_<name>_seed<s>_robust.csv   accuracy per subject, corruption and SNR
A run may be split into parts (e.g. ..._seed0_part1of2.csv); all parts of a seed
are combined here. The prefix is "robust_latefusion_all" for the binary task and
"robust5t_latefusion_all" for the five-class task.

Measures (Section 3.5 of the paper), all in %:
    clean     accuracy on the clean test windows, mean and SD over subjects
    drop      clean accuracy minus accuracy under corruption, averaged over the
              four corruptions and five SNRs
    rel_ce    relative corruption error per corruption: additional error of the
              strategy divided by that of the reference (no augmentation)
    rel_mce   mean of the four relative corruption errors

Statistics (Section 3.6): values are averaged over the seeds per subject first;
all tests are Wilcoxon signed-rank tests paired by subject, with the correction
of Holm where several tests are made.
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

CORRUPTIONS = ["baseline_wander", "gaussian", "motion", "powerline"]
SLOW, FAST = ["baseline_wander", "motion"], ["gaussian", "powerline"]
BINARY, FIVE_CLASS = "robust_latefusion_all", "robust5t_latefusion_all"


def _files(results, prefix, name, seed):
    base = os.path.join(results, f"{prefix}_{name}_seed{seed}")
    if os.path.exists(base + ".csv"):
        return [base]
    parts = sorted(p[:-4] for p in glob.glob(base + "_part*.csv") if not p.endswith("_robust.csv"))
    if not parts:
        raise FileNotFoundError(f"no results for {base}")
    return parts


def load_seed(results, name, seed, prefix=BINARY, n_subjects=87):
    """Clean accuracy (Series) and additional error per subject and corruption
    (DataFrame, summed over the five SNRs) of one run and seed, as fractions."""
    parts = _files(results, prefix, name, seed)
    clean = pd.concat([pd.read_csv(p + ".csv", dtype={"subject": str}) for p in parts])
    if not clean.subject.is_unique or len(clean) != n_subjects:
        raise ValueError(f"{name} seed {seed}: {len(clean)} rows, expected {n_subjects} different subjects")
    clean = clean.set_index("subject")["accuracy"]
    robust = pd.concat([pd.read_csv(p + "_robust.csv", dtype={"subject": str}) for p in parts])
    robust = robust[robust.target == "all"]
    extra = (robust.assign(extra=clean.loc[robust.subject].values - robust.accuracy.values)
             .groupby(["subject", "corruption"])["extra"].sum().unstack()[CORRUPTIONS])
    return clean, extra


def per_subject(results, names, seeds=(0, 1, 2), prefix=BINARY, reference="noaug", n_subjects=87):
    """Per-subject values of each run, averaged over the seeds.

    Returns {name: {"clean", "drop", "rel_mce", "slow", "fast": Series over subjects,
                    "rel_ce": Series over corruptions}}, all in %. The relative
    errors are divided by the reference's additional error averaged over all
    subjects (per seed), so that their mean over subjects equals the population value.
    """
    ref = {s: load_seed(results, reference, s, prefix, n_subjects)[1].mean() for s in seeds}
    out = {}
    for name in names:
        clean, drop, rel, slow, fast, rce = [], [], [], [], [], []
        for s in seeds:
            c, e = load_seed(results, name, s, prefix, n_subjects)
            r = 100 * e / ref[s]
            clean.append(100 * c)
            drop.append(100 * e.mean(axis=1) / 5)
            rel.append(r.mean(axis=1))
            slow.append(r[SLOW].mean(axis=1))
            fast.append(r[FAST].mean(axis=1))
            rce.append(100 * e.mean() / ref[s])
        mean = lambda parts: pd.concat(parts, axis=1).mean(axis=1)
        out[name] = {"clean": mean(clean), "drop": mean(drop), "rel_mce": mean(rel),
                     "slow": mean(slow), "fast": mean(fast), "rel_ce": mean(rce)}
    return out


def holm(p_values):
    """Holm-corrected p values, in the original order."""
    p = np.asarray(p_values, dtype=float)
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def table(results, names, seeds=(0, 1, 2), prefix=BINARY, reference="noaug", n_subjects=87, groups=None):
    """One table of the paper, rows sorted by relative mCE (least robust first).

    groups: optional list of lists of names (as in Table 7); rows are then sorted
    within each group and the stars compare neighbouring rows of the same group.
    Columns: clean (mean), clean_sd, drop, rel_mce, p (Wilcoxon of the drop against
    the reference, Holm over the whole column), star (more robust than the row
    above, Wilcoxon of the per-subject relative mCE, Holm over the neighbouring
    pairs of each group), and the relative CE of each corruption.
    """
    groups = groups or [list(names)]
    v = per_subject(results, [m for g in groups for m in g], seeds, prefix, reference, n_subjects)
    others = [m for g in groups for m in g if m != reference]
    p_ref = dict(zip(others, holm([stats.wilcoxon(v[m]["drop"], v[reference]["drop"]).pvalue for m in others])))
    rows = []
    for g in groups:
        order = sorted(g, key=lambda m: -v[m]["rel_mce"].mean())
        p_star = holm([stats.wilcoxon(v[order[i]]["rel_mce"], v[order[i - 1]]["rel_mce"]).pvalue
                       for i in range(1, len(order))]) if len(order) > 1 else []
        for i, m in enumerate(order):
            x = v[m]
            rows.append({"strategy": m, "clean": x["clean"].mean(), "clean_sd": x["clean"].std(),
                         "drop": x["drop"].mean(), "rel_mce": x["rel_mce"].mean(),
                         "p": p_ref.get(m, np.nan), "star": i > 0 and p_star[i - 1] < 0.05,
                         **{c: x["rel_ce"][c] for c in CORRUPTIONS}})
    return pd.DataFrame(rows).set_index("strategy")


def friedman(results, names, seeds=(0, 1, 2), prefix=BINARY, reference="noaug", n_subjects=87):
    """Friedman test over the per-subject relative mCE of all strategies of a table."""
    v = per_subject(results, names, seeds, prefix, reference, n_subjects)
    return stats.friedmanchisquare(*[v[m]["rel_mce"] for m in names]).pvalue


def compare(results, a, b, measure="drop", seeds=(0, 1, 2), prefix=BINARY, reference="noaug", n_subjects=87):
    """Single comparison in the text: Wilcoxon test of `measure` between runs a and b."""
    v = per_subject(results, [a, b], seeds, prefix, reference, n_subjects)
    return stats.wilcoxon(v[a][measure], v[b][measure]).pvalue
