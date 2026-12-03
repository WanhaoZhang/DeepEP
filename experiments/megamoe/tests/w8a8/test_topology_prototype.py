import datetime

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deep_ep_experimental.megamoe.cost_model import Model, Task, route_counts, schedule, select_plan
from deep_ep_experimental.megamoe.distributed_planner import plan_local
from deep_ep_experimental.megamoe.fsdpturbo_adapter import install_p1_dispatcher, portable_p1
from deep_ep_experimental.megamoe.mx_expert import block_weight, feature_quant
from deep_ep_experimental.megamoe.paged_transport import ExchangeStats, HierarchicalTransport, matching_peers
from deep_ep_experimental.megamoe.portable_mxfp8 import PortableMegaMoe
from deep_ep_experimental.megamoe.topology_plan import Invocation, Quota, Topology, bind_source


def _fixture():
    topo = Topology((5, 8, 5, 8), (0, 1, 2, 3, 1))
    ids = tuple(np.asarray(rows, dtype=np.int32).reshape(-1, 3) for rows in (
        [[1, 3, 0], [1, 3, 4], [1, 2, -1], [2, 3, 1]],
        [],
        [[1, 4, 2], [3, 1, 0]],
        [[0, 1, 2]],
    ))
    return topo, ids


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8, 64])
def test_peer_matchings(size):
    rounds = [matching_peers(rank, size) for rank in range(size)]
    for rank, peers in enumerate(rounds):
        assert sorted(peer for peer in peers if peer is not None) == list(range(size))
        for step, peer in enumerate(peers):
            if peer is not None:
                assert rounds[peer][step] == rank


def test_topology_and_model_account_for_replica_and_cut():
    topology, ids = _fixture()
    plans = tuple(bind_source(topology, rank, value) for rank, value in enumerate(ids))
    direct, hierarchy = [route_counts(plans, topology, enabled) for enabled in (False, True)]
    assert hierarchy.execution == direct.execution
    assert hierarchy.return_links == direct.return_links
    assert hierarchy.domain_vectors < hierarchy.domain_routes
    assert sum(value for (a, b), value in hierarchy.input_links.items() if topology.domains[a] != topology.domains[b]
               ) == hierarchy.domain_vectors
    with pytest.raises(ValueError, match="exceeds"):
        bind_source(topology, 0, ids[0], (Quota(0, 1, 2, 99),))

    model = Model(64, 64, (1,) * 6, 1, 1, 1, 1, 1, 1)
    (selected, quotas, _, result), evaluations = select_plan(topology, ids, model, replica_budget=2, hierarchical=True)
    assert sum(len(plan.slots()[0]) for plan in selected) == sum(np.count_nonzero(x >= 0) for x in ids)
    assert result["complete_us"] == pytest.approx(min(row[-1] for row in evaluations))
    assert not quotas  # Smaller than a 64-row compute/quantization window.


def test_ep4096_directory_has_no_placeholder_experts():
    topology = Topology(tuple(rank // 128 for rank in range(4096)), tuple(range(512)))
    ids = np.array([[0, 511], [1, 2]], dtype=np.int32)
    quota = Quota(4095, 511, 4094, 1)
    plan = bind_source(topology, 4095, ids, (quota,))
    assert plan.workers.tolist() == [[0, 4094], [1, 2]]
    assert set(matching_peers(4095, 4096)) == set(range(4096))


def test_simulator_respects_resources_and_dependencies():
    tasks = [
        Task("network", 0, 2, ("link",), (), 0),
        Task("independent", 1, 3, ("cube",), (), 0),
        Task("waits_for_link", 0, 2, ("link",), (), 1),
        Task("consumes_network", 0, 1, ("cube",), (0,), -1),
    ]
    spans = schedule(tasks)
    assert [(s.start_us, s.end_us) for s in spans] == [(0, 2), (0, 3), (2, 4), (3, 4)]


def test_weight_orientations_preserve_the_same_block_codes():
    weight = torch.randn(128, 64, generator=torch.Generator().manual_seed(4)).bfloat16()
    a, b = block_weight(weight)
    assert torch.equal(a.decode().T, b.decode())
    assert torch.count_nonzero(feature_quant(torch.zeros((3, 64), dtype=torch.bfloat16)).decode()) == 0


def _run_dist(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=datetime.timedelta(seconds=45))
    try:
        topology, ids = _fixture()
        domain_group = None
        for group_ranks in topology.ranks_by_domain.values():
            group = dist.new_group(list(group_ranks))
            if rank in group_ranks:
                domain_group = group
        world = dist.group.WORLD
        transport = HierarchicalTransport(topology, world, domain_group, page_bytes=448)
        quota = (Quota(0, 1, 2, 1),) if rank == 0 else ()
        plan = bind_source(topology, rank, ids[rank], quota)
        x = torch.arange(len(ids[rank]) * 64, dtype=torch.float32).reshape(-1, 64) + rank * 1000
        stats = ExchangeStats(), ExchangeStats()
        direct, direct_receipt = transport.dispatch(x, plan, hierarchical=False)
        paged, paged_receipt = transport.dispatch(x, plan, hierarchical=True, statistics=stats)
        assert torch.equal(direct, paged)
        paged_receipt.check_replay(direct_receipt)
        returned = transport.combine_routes(paged, paged_receipt, plan)
        assert torch.equal(returned, torch.where(torch.as_tensor(ids[rank] >= 0).unsqueeze(-1), x.unsqueeze(1), 0))
        assert all(item.largest_page_bytes <= 448 for item in stats)

        model = Model(64, 64, (0.0001,) * 6, 200, 100, 300, 3000, 500, 0)
        dynamic, directory = plan_local(transport, ids[rank], Invocation(1, 0, 0, 0, 4), model, "cpu",
                                       replica_budget=2, min_rows=1, margin_us=0)
        assert np.array_equal(dynamic.ids, ids[rank])
        assert directory and np.count_nonzero(dynamic.workers >= 0) == np.count_nonzero(ids[rank] >= 0)
        dynamic_rows, dynamic_receipt = transport.dispatch(x, dynamic, hierarchical=True)
        reconstructed = transport.combine_routes(dynamic_rows, dynamic_receipt, dynamic)
        assert torch.equal(reconstructed, returned)

        generator = torch.Generator().manual_seed(2026)
        all_w1 = (torch.randn((5, 128, 64), generator=generator) * 0.12).bfloat16()
        all_w2 = (torch.randn((5, 64, 64), generator=generator) * 0.12).bfloat16()
        home_ids = [e for e, owner in enumerate(topology.homes) if owner == rank]
        ordinary = PortableMegaMoe(transport, 64, 64, hierarchical=False, mx_wire=True, replay_x=False, clip=1.5)
        balanced = PortableMegaMoe(transport, 64, 64, hierarchical=True, mx_wire=True, replay_x=True, clip=1.5)
        w1, w2 = all_w1[home_ids].requires_grad_(), all_w2[home_ids].requires_grad_()
        x = torch.sin(x / 32).bfloat16().requires_grad_()
        probability = torch.rand(ids[rank].shape, generator=generator, dtype=torch.float32).requires_grad_()
        dy = torch.cos(x.float()).bfloat16()

        fixed = bind_source(topology, rank, ids[rank], key=Invocation(1, 0, 0, 0, 4))
        placed = bind_source(topology, rank, ids[rank], quota, key=Invocation(1, 0, 0, 0, 4))
        stable = balanced(x, probability, w1, w2, placed, ((1, 2),))
        # A second forward with a newer parameter version must not alter the
        # activation tape and lease used by the first backward.
        new_plan = bind_source(topology, rank, ids[rank], quota, key=Invocation(2, 0, 1, 0, 5))
        new_w2 = (w2.detach() * 2).requires_grad_()
        updated = balanced(x, probability, w1, new_w2, new_plan, ((1, 2),))
        torch.autograd.grad(updated, (x, probability, w1, new_w2), dy)
        grads = torch.autograd.grad(stable, (x, probability, w1, w2), dy)
        reference = ordinary(x, probability, w1, w2, fixed)
        reference_grads = torch.autograd.grad(reference, (x, probability, w1, w2), dy)
        assert torch.equal(stable, reference)
        assert torch.equal(grads[0], reference_grads[0])
        assert torch.equal(grads[1], reference_grads[1])
        for actual, expected in zip(grads[2:], reference_grads[2:]):
            assert torch.isfinite(actual).all()
            for slot, expert in enumerate(home_ids):
                if expert != 1:
                    assert torch.equal(actual[slot], expected[slot])
                else:
                    error = (actual[slot].float() - expected[slot].float()).norm()
                    assert error < 0.2 * expected[slot].float().norm()

        # The agreement path diagnoses mismatched versions on every rank.
        wrong = bind_source(topology, rank, ids[rank], quota, key=Invocation(1, 0, 0, 0, 6 if rank == 1 else 5))
        with pytest.raises(ValueError, match="disagree"):
            balanced(x, probability, w1, w2, wrong, ((1, 2),))

        module = torch.nn.Module()
        module.w1, module.w2 = w1, w2
        accessor = portable_p1(ordinary, lambda _ids, _g: (fixed, ()))
        assert install_p1_dispatcher(module, read_weights=lambda m: (m.w1, m.w2), execute=accessor,
                                     route_weight_placement="pre-down") == "custom_mxfp8_p1_forward"
        y = module.mxfp8_p1_forward(x, torch.as_tensor(ids[rank]), probability, ep_group=world)
        assert torch.equal(y, reference)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo backend is unavailable")
def test_paged_transport_and_training_across_domains(tmp_path):
    torch.multiprocessing.spawn(_run_dist, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
