"""(2026-11-21, stage GM) Tables from out/graded_<ds>.json (complete summaries only; no scoring here). Writes out/TABLE_GM.md + .json once.
Per dataset: method means +- SD over seeds 42-44 for the seven metrics, sorted by the stored binary mAP@R; then, per metric, our mean,
the best baseline, the difference, our rank among the ten methods and the pre-registered literal 'behind' flag.
  table_gm.py [--dir OUT_DIR]      (default: this stage's out/)"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DS = (("coco", "MS-COCO"), ("nus", "NUS-WIDE"), ("flickr", "Flickr25k"))
METRICS = ("mAP", "NDCG", "ACG", "WAP", "NDCG_J", "ACG_J", "WAP_J")
LABEL = {"WAP": "WAP_retrieved", "WAP_J": "WAP_J_retrieved"}       # retrieved-hit-normalised, top-R-truncated adaptation of DSRH eq. 13-14
lab = lambda k: LABEL.get(k, k) + "@5000"
NAME = {"ours_on": "CURRENT (ours)", "ours_off": "ours, text OFF (W-matched)", "bihalf": "BiHalf", "cibhash": "CIBHash", "cimon": "CIMON", "crovca": "CROVCA",
        "greedyhash": "GreedyHash", "hhch": "HHCH", "mls3rduh": "MLS3RDUH", "oh": "OH", "sdc-paper": "SDC-paper"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(HERE, "out")); a = ap.parse_args()
    mp = os.path.join(a.dir, "TABLE_GM.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    J = {}; L = ["# Stage GM: graded-relevance metrics beside mAP@R, official code sets of 2026-11-09 (PREREGISTRATION_GM.md)", "",
                 "R = 5000, global-first 15-nt codes, base-Hamming, ties in database order. r = shared label count, J = Jaccard. Mean ± SD over seeds 42 / 43 / 44. "
                 "Descriptive, three seeds, post hoc metrics on splits already read; no test, no floor judgement. "
                 "mAP uses the project's control convention (relevant hits within the top R as the normaliser); WAP_retrieved is the same truncated, "
                 "retrieved-hit-normalised adaptation of DSRH eq. 13-14, not the original evaluation: dropping a weaker positive can raise it, so read it "
                 "beside NDCG and ACG. The nine baselines are binary-hashing methods whose 30-bit codes are read as 15 nt and projected like ours "
                 "(common DNA-space comparison; no native DNA baseline, no native-binary Hamming benchmark). Rank differences are conditional on the "
                 "stable tie rule and are not statistically established. Whole-code retrieval utility only: these scores say nothing about slot / "
                 "codon grounding.", ""]
    for key, title in DS:
        p = os.path.join(a.dir, f"graded_{key}.json")
        if not os.path.exists(p):
            print(f"refused: {p} missing"); return 1
        r = json.load(open(p)); s = r.get("summary") or {}
        if r.get("status") != "complete" or not s.get("complete"):
            print(f"refused: {key} is not complete ({r.get('status')})"); return 1
        if not all(x.get("c1_ok") for x in r["records"]):
            print(f"refused: {key} has a record without the C1 control"); return 1
        J[key] = {"summary": s, "query_stats": r["query_stats"], "db_N": r["db_N"], "labels_per_query": r["label_count_query_mean"], "labels_per_db_image": r["label_count_db_mean"],
                  "max_c1_abs_diff": max(x["c1_abs_diff_mAP"] for x in r["records"]), "n_records": len(r["records"])}
        q = r["query_stats"]
        L += [f"## {title}", "", f"Queries {q['n_query']} (without any relevant database image: {q['n_query_without_relevant_db']}), database {r['db_N']}, "
              f"labels per image: query {r['label_count_query_mean']:.2f}, database {r['label_count_db_mean']:.2f}. "
              f"Control C1 on {len(r['records'])} code sets: max |binary mAP@R − stored| = {J[key]['max_c1_abs_diff']:.1e}.", "",
              "| method | " + " | ".join(lab(m) for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        order = sorted(s["methods"], key=lambda m: -s["methods"][m]["mAP"]["mean"])
        for m in order:
            L.append(f"| {NAME.get(m, m)} | " + " | ".join(f"{s['methods'][m][k]['mean']:.4f} ± {s['methods'][m][k]['sd']:.4f}" for k in METRICS) + " |")
        L += ["", "| metric | ours | best baseline | ours − best | rank of ours (of 10) | behind (ours < best) | ours per seed |", "|---|---|---|---|---|---|---|"]
        for k in METRICS:
            v = s["ours_vs_best"][k]
            L.append(f"| {lab(k)} | {v['ours_mean']:.4f} | {NAME.get(v['best_method'], v['best_method'])} {v['best_mean']:.4f} | {v['ours_minus_best']:+.4f} | "
                     f"{v['rank_of_ours_among_10']} | {'yes' if v['behind'] else 'no'} | " + " / ".join(f"{x:.4f}" for x in s["methods"]["ours_on"][k]["per_seed"]) + " |")
        L.append("")
    L += ["## Cells where ours is behind the best baseline (pre-registered literal reading of item 3)", ""]
    for key, title in DS:
        b = [lab(k) for k in METRICS if J[key]["summary"]["ours_vs_best"][k]["behind"]]
        L.append(f"- {title}: " + (", ".join(b) if b else "none") + f" ({len(b)} of {len(METRICS)})")
    json.dump(J, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
