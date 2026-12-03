"""Replay the frozen P1 IDs through the sparse planner and payload model."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from deep_ep_experimental.megamoe.cost_model import Model, ffn_stripe_cost, route_counts, select_plan
from deep_ep_experimental.megamoe.topology_plan import Topology, bind_source


def summarize(plans, topology):
    direct = route_counts(plans, topology, False)
    hierarchical = route_counts(plans, topology, True)
    assert direct.execution == hierarchical.execution
    assert direct.return_links == hierarchical.return_links
    by_rank = Counter()
    for (rank, _expert), rows in direct.execution.items():
        by_rank[rank] += rows
    return {
        "routes": sum(direct.execution.values()), "rows_by_rank": [by_rank[r] for r in range(topology.world)],
        "rank_route_vectors": direct.rank_route_remote, "direct_vectors": direct.rank_dedup_remote,
        "cross_domain_route_vectors": direct.domain_routes, "cross_domain_unique_vectors": direct.domain_vectors,
        "hierarchical_wire_vectors": sum(hierarchical.input_links.values()),
        "hierarchical_remote_fanout_vectors": sum(hierarchical.fanout_links.values()),
        "rank_pairs": len(direct.input_links), "ingress_edges": len(hierarchical.ingress_links),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("routes", type=Path)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--domain-size", default=8, type=int)
    parser.add_argument("--home", default=8, type=int)
    parser.add_argument("--hidden", default=7168, type=int)
    parser.add_argument("--ffn", default=2560, type=int)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--replicas", type=int)
    parser.add_argument("--intra-gbs", default=250, type=float)
    parser.add_argument("--inter-gbs", default=50, type=float)
    parser.add_argument("--cut-gbs", default=400, type=float)
    parser.add_argument("--planner-us", default=170, type=float)
    parser.add_argument("--window", default=1024, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.domain_size, args.home) <= 0:
        raise ValueError("Each topology domain and rank needs positive capacity")
    stages = ("gmm1", "gmm2", "dgrad2", "dgrad1", "wgrad2", "wgrad1")
    rates = (700, 700, 680, 680, 630, 630)
    cube_curves = ()
    if args.calibration:
        data = json.loads(args.calibration.read_bytes())
        if (data["hidden"], data["ffn"]) != (args.hidden, args.ffn):
            raise ValueError("Calibration dimensions differ from this workload")
        cube_curves = tuple(sorted((int(rows), tuple(rate[name]["p50_tflops"] for name in stages))
                                   for rows, rate in data["curves"].items()))
    model = Model(args.hidden, args.ffn, rates, args.intra_gbs, args.inter_gbs, args.cut_gbs,
                  3000, 1000, 2.0, window=args.window, cube_curves=cube_curves)
    reports = {}
    with np.load(args.routes, allow_pickle=False) as bundle:
        keys = args.keys or bundle.files
        for key in keys:
            for mb, ids in enumerate(bundle[key]):
                world = len(ids)
                topology = Topology(tuple(rank // args.domain_size for rank in range(world)),
                                    tuple(rank for rank in range(world) for _ in range(args.home)))
                plans = tuple(bind_source(topology, rank, routes) for rank, routes in enumerate(ids))
                report = {"fixed": summarize(plans, topology)}
                if args.replicas is not None:
                    (selected, quotas, factors, estimate), candidates = select_plan(
                        topology, ids, model, replica_budget=args.replicas, hierarchical=world > args.domain_size,
                        planner_us=args.planner_us, margin_us=100.0,
                    )
                    estimate.pop("spans")
                    report.update(selected=summarize(selected, topology), estimate=estimate,
                                  candidate_estimates=candidates, factors=factors,
                                  quotas=[vars(quota) for quota in quotas])
                reports[f"{key}/{mb}"] = report
    ffn_shards = 2 if model.ffn % 128 == 0 else 1
    summary = dict(status="model estimates and CPU route counts", calibration=str(args.calibration or "illustrative"),
                   parameters=vars(model), ffn_split=ffn_stripe_cost(model, 5477, ffn_shards),
                   reference_factor_bytes=model.factor_bytes(5477), cases=reports)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
