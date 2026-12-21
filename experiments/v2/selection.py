"""Summarize development evidence. No access to control scores."""

import json

import pandas as pd

from .develop import DEV, OUT


def summary():
    scores = []
    for row in DEV:
        f = OUT / f"permuted-{row[0]}.json"
        if f.exists():
            scores.extend(json.loads(f.read_text()))
    a = pd.DataFrame(scores, columns=["name", "k", "fold", "type", "method", "score", "seconds"])
    a["group"] = a.k.clip(upper=3)
    for (group, method), b in a.groupby(["group", "type"]):
        t = b.pivot_table(index="name", columns="method", values="score")
        base = t["mean" if method == "standalone" else "legacy"]
        diff = t.sub(base, axis=0) if group == 2 else 1 - t.div(base, axis=0)
        print(group, method)
        print(diff.rename(index=lambda name: name[:15]).round(4).to_string())
        print("median", diff.median().round(4).to_dict())
    s = a[a.type != "standalone"].pivot_table(
        index=["name", "method"], columns="type", values="score"
    )
    rho = s.groupby(level=0).apply(lambda g: g.linear.corr(g.tree, method="spearman"))
    print("linear/tree rank correlation", rho.round(3).to_dict())
    return a


if __name__ == "__main__":
    summary()
