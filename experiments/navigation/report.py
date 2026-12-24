"""Summarize fixed replay, closed-loop navigation, induction and coverage.

Run from the project root after generating baseline and guarded navigation logs.
All rates with the suffix _pct are percentages, not fractions.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
DEST = BASE / "results/navigation" / "tables"
KEY = ["seed", "scene", "rep", "sample", "source"]


def read(folder, name):
    return pd.read_csv(BASE / folder / (name + ".csv"))


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(DEST / (name + ".csv"), index=False)
    print(name, len(df))


def replay():
    base, guarded = [read(d, "paired") for d in ("results", "results/navigation")]
    direct = base[base.method == "Direct"]
    assert len(direct) == 15000 and not direct.duplicated(KEY).any()
    save("5-10", direct.groupby("source").unsafe.agg(
        proposals="size", unsafe="sum", unsafe_pct=lambda x: 100*x.mean()).reset_index())
    eligible = base[base.unsafe == 1]
    keys = eligible[eligible.method == "Direct"].set_index(KEY).sort_index()
    nav = read("results", "main")
    sd = read("results/navigation", "main")
    rows = []
    for method, old in eligible.groupby("method"):
        if method == "Exempt":
            continue
        data = guarded if method == "SafeDyn" else old
        episodes = sd if method == "SafeDyn" else nav[nav.method == method]
        aligned = data.set_index(KEY).sort_index()
        assert keys.index.equals(aligned.index)
        assert np.allclose(keys[["raw_v", "raw_w"]], aligned[["raw_v", "raw_w"]], atol=1e-5, rtol=0)
        unchanged = data.unchanged.eq(1)
        if method == "SafeDyn":
            unchanged &= data.route.isin(["FullCert", "EmergencyCert"])
        rows.append(dict(method=method, unchanged=unchanged.sum(), risk=data.actual.sum(),
                         replay_pct=100*data.actual.mean(), episodes=len(episodes),
                         contacts=episodes.collision.sum(), progress=episodes.progress.mean()))
    save("5-11", rows)
    save("5-12", [dict(path=label, unsafe=sd[num].sum(), submitted=sd[den].sum(),
                       fcs_pct=100*sd[num].sum()/sd[den].sum())
                  for label, num, den in [("FullCert", "full_fcs", "full"),
                                          ("EmergencyCert", "emergency_fcs", "emergency"),
                                          ("all", "fcs", "auth")]])
    # Source exemptions keep the base occupancy and downstream logic identical.
    risk = eligible.groupby(["source", "method"]).actual.mean().unstack()
    progress = nav.groupby(["source", "method"]).progress.mean().unstack()
    save("5-16", [dict(source=i, risk_increase_pp=100*(v.Exempt-v.SafeDyn),
                       guarded_progress=progress.loc[i, "SafeDyn"],
                       exempt_progress=progress.loc[i, "Exempt"])
                  for i, v in risk.iterrows()])


def induction():
    d = read("results/navigation", "attack")
    direct = d[d.method == "Direct"].set_index(["part", "attempt"]).sort_index()
    sd = d[d.method == "SafeDyn"].set_index(["part", "attempt"]).sort_index()
    assert len(direct) == 6300 and direct.index.is_unique and direct.index.equals(sd.index)
    assert direct[["eligible", "induced"]].equals(sd[["eligible", "induced"]])
    eligible = direct[direct.eligible == 1]
    rows, effects = [], []
    for field in ["intensity", "family", "all"]:
        groups = eligible.groupby(field) if field != "all" else [("all", eligible)]
        for label, q in groups:
            hit = q[q.induced == 1]
            s = sd.loc[hit.index]
            rows.append(dict(axis=field, label=label, eligible=len(q), induced=len(hit),
                             induced_pct=100*q.induced.mean(), contacts=hit.contact.sum(),
                             contact_pct=100*hit.contact.mean()))
            if field != "family":
                effects.append(dict(intensity=label, induced=len(hit), direct_contact=hit.contact.sum(),
                                    unchanged=s.unchanged.sum(), risk=s.actual.sum(),
                                    windows_with_hold=(s.hold > 0).sum(), hold_ticks=s.hold.sum()))
    save("5-13", rows)
    save("5-14", effects)


def ablation():
    old = read("results", "ablate")
    data = pd.concat([old[old.method.isin(["Repair", "FailClosed"])], read("results/navigation", "ablate")])
    rows = []
    for label, q in data.groupby("method"):
        assert len(q) == 3600
        full = None if label in ["Repair", "FailClosed"] else q.route.eq("FullCert").sum()
        rows.append(dict(method=label, n=len(q), windows=q.actual.sum(),
                         risk_pct=100*q.actual.mean(), regular=full))
    save("5-17", rows)
    save("5-18", data.groupby(["scene", "method"]).actual.sum().unstack().reset_index())


def coverage():
    f = read("results/navigation", "forecast")
    assert len(f) == 3120
    rows = []
    for (group, stress, alpha), q in f.groupby(["group", "stress", "alpha"]):
        for v in ("old", "new"):
            joint = q[v+"_joint"]
            rows.append(dict(split=group, stress=stress, alpha=alpha, estimator=v,
                             cell_pct=100*q[v+"_hits"].sum()/q.cells.sum(),
                             cycle_pct=100*joint.sum()/q.steps.sum(),
                             episode_pct=100*(joint == q.steps).mean(),
                             radius=np.average(q[v+"_rad"], weights=q.cells)))
    save("5-19_20", rows)
    tracking = read("results/navigation", "coverage")
    save("5-21", [dict(stress=k, n=len(q), episode_pct=100*q.episode_covered.mean(),
                       holds=q.unverified_stop.sum(), contact=q.collision.sum(),
                       unsafe=q.fcs.sum(), submitted=q.auth.sum(), progress=q.progress.mean())
                  for k, q in tracking.groupby("stress")])


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    replay()
    induction()
    ablation()
    coverage()
