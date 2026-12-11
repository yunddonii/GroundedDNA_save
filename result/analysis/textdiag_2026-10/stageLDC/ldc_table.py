"""Table of LDC_20261130.json: per dataset, the three requested quantities with numerators / denominators.
  C_disjoint      = #[code_i == code_j and both labelled and no shared label] / #[both labelled, no shared label]
  contamination   = #[code_i == code_j and disjoint] / #[code_i == code_j]   (all colliding pairs, incl. pairs with an unlabelled image)
  total_collision = #[code_i == code_j] / #[all pairs]
Population: opt_train gallery, unordered pairs i<j (no self pairs); the same pair universe for every code of a dataset."""
import json, sys
r = json.load(open(sys.argv[1])); out = []
NAMES = {"crovca": "CroVCA", "sdc_paper": "SDC", "oh": "OH", "cibhash": "CIBHash", "bihalf": "BiHalf", "cimon": "CIMON",
         "mls3rduh": "MLS3RDUH", "greedyhash": "GreedyHash", "hhch": "HHCH"}
for ds, res in r["results"].items():
    any_ = next(iter(res.values()))
    out.append(f"\n## {ds.upper()}  (gallery N = {any_['N']}, labelled {any_['n_labelled']}; pairs {any_['pairs']:,}; "
               f"label-disjoint pairs {any_['pairs_disjoint']:,} = {any_['pairs_disjoint']/any_['pairs']:.3f}; pairs with an unlabelled image {any_['pairs_unlabelled']:,})\n")
    out.append("| code | U/N | total_collision (num / den) | C_disjoint (num / den) | C_shared | C_disjoint / C_shared | contamination (num / den) |")
    out.append("|---|---|---|---|---|---|---|")
    rows = []
    for k, v in res.items():
        if "missing" in v:
            out.append(f"| {k} | missing | | | | | |"); continue
        name = NAMES.get(k, k)
        cont = v["coll_disjoint"] / v["coll"] if v["coll"] else None
        ratio = v["p_coll_disjoint"] / v["p_coll_shared"] if v["p_coll_shared"] else None
        rows.append((name, v, cont, ratio))
    for name, v, cont, ratio in rows:
        out.append(f"| {name} | {v['unique_over_N']:.3f} | {v['p_coll']:.5f} ({v['coll']:,} / {v['pairs']:,}) | "
                   f"{v['p_coll_disjoint']:.6f} ({v['coll_disjoint']:,} / {v['pairs_disjoint']:,}) | {v['p_coll_shared']:.5f} | "
                   f"{'NA' if ratio is None else f'{ratio:.3f}'} | {'NA' if cont is None else f'{cont:.3f}'} ({v['coll_disjoint']:,} / {v['coll']:,}) |")
print("\n".join(out))
