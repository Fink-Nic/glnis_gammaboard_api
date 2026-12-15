# type: ignore
"""Print the Rust GammaLoop state parser output for a user-supplied state.

Examples:
    GLNIS_STATE_FOLDER=/path/to/state \
    GLNIS_PROCESS_ID=0 \
    GLNIS_INTEGRAND_NAME=my_integrand \
    pytest -s tests/test_rust_state_parser.py

    python tests/test_rust_state_parser.py \
        --state-folder /path/to/state --process-id 0 --integrand-name my_integrand
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from pprint import pformat
from glnis._optional import gammaloop_native
from glnis.core.parser import DotParser, MetaDataParser
from dataclasses import asdict

import numpy as np
import pytest

pytestmark = pytest.mark.native

ENV_STATE_FOLDER = "GLNIS_STATE_FOLDER"
ENV_PROCESS_ID = "GLNIS_PROCESS_ID"
ENV_INTEGRAND_NAME = "GLNIS_INTEGRAND_NAME"


def _resolve_inputs(
    state_folder: str | None,
    process_id: str | int | None,
    integrand_name: str | None,
) -> tuple[Path, int, str]:
    state_folder = state_folder or os.environ.get(ENV_STATE_FOLDER)
    process_id = process_id if process_id is not None else os.environ.get(ENV_PROCESS_ID)
    integrand_name = integrand_name or os.environ.get(ENV_INTEGRAND_NAME)

    missing = []
    if state_folder is None:
        missing.append(f"--state-folder or {ENV_STATE_FOLDER}")
    if process_id is None:
        missing.append(f"--process-id or {ENV_PROCESS_ID}")
    if integrand_name is None:
        missing.append(f"--integrand-name or {ENV_INTEGRAND_NAME}")
    if missing:
        raise ValueError("Missing required input(s): " + ", ".join(missing))

    return Path(state_folder), int(process_id), integrand_name


def _print_summary(json_or_dict: str|dict) -> None:
    if isinstance(json_or_dict, dict):
        data = json_or_dict
    else:
        data = json.loads(json_or_dict)
    for key, value in data.items():
        if key in {"model", "dot_file"}:
            print(f"{key}: <{len(value)} characters>")
        else:
            print(f"{key}: {pformat(value, sort_dicts=False)}")


def _parse_and_print(state_folder: Path, process_id: int, integrand_name: str) -> None:
    _print_summary(gammaloop_native().parse_state_simplified(
        state_folder, process_id, integrand_name
    ))


def test_rust_state_parser(gammaloop_backend):
    try:
        state_folder, process_id, integrand_name = _resolve_inputs(None, None, None)
    except ValueError as err:
        pytest.skip(str(err))

    parsed = json.loads(gammaloop_backend.parse_state_simplified(state_folder, process_id, integrand_name))
    assert parsed["integrand_name"] == integrand_name
    assert isinstance(parsed["dot_file"], str) and parsed["dot_file"]
    assert isinstance(parsed["graph_groups"], list) and parsed["graph_groups"]


def _routing(edges: list, n_loops: int, n_externals: int) -> dict[int, np.ndarray]:
    """Loop and external momentum coefficients of each edge, read without Symbolica.

    A cut initial-state edge has two halves with one ``is_cut`` mark; one half has the routing.
    """
    cut = {edge.get("is_cut"): edge.get("lmb_rep") for edge in edges if edge.get("is_cut") and edge.get("lmb_rep")}
    routing = {}
    for edge in edges:
        text = (edge.get("lmb_rep") or cut[edge.get("is_cut")]).strip('"').replace("+-", "-")
        row = np.zeros(n_loops + n_externals)
        for sign, kind, index in re.findall(r"([+-]?)(?:1\*)?(?:gammalooprs::)?([KP])\((\d+)", text):
            row[int(index) + (n_loops if kind == "P" else 0)] += -1 if sign == "-" else 1
        routing[int(edge.get("id"))] = row
    return routing


def _check_geometry(parsed: dict, graph_properties) -> None:
    """Momenta must be conserved in the graph and agree with the mapping transforms."""
    dot = DotParser(parsed["dot_file"], parsed["model"], dot_from_string=True)
    groups = graph_properties if isinstance(graph_properties, list) else [graph_properties]
    for group, gp in zip(parsed["graph_groups"], groups, strict=True):
        edges = dot.get_dot_graph(group["master_graph_id"]).get_edges()
        routing = _routing(edges, gp.n_loops, len(gp.external_momenta))
        flow = defaultdict(lambda: np.zeros(gp.n_loops + len(gp.external_momenta)))
        for edge in edges:
            for end, sign in ((edge.get_source(), -1), (edge.get_destination(), 1)):
                if ":" in end:
                    flow[end.split(":")[0]] += sign * routing[int(edge.get("id"))]
        assert flow and not np.any(list(flow.values()))
        assert gp.n_edges == sum(row[:gp.n_loops].any() for row in routing.values())

        external = np.reshape(gp.external_momenta, (-1, 4))[:, 1:]
        loop = np.random.default_rng(0).normal(size=(5, gp.n_loops, 3))
        bases = group["loop_momentum_bases_edge_ids"]
        assert gp.n_channels == len(bases) > 0
        # The generation basis is the identity: mapped points are GammaLoop's loop momenta.
        np.testing.assert_array_equal(
            [routing[edge] for edge in group["generation_lmb_edge_ids"]],
            np.eye(gp.n_loops, gp.n_loops + len(external)))
        for channel, basis in enumerate(bases):
            rows = np.array([routing[edge] for edge in basis])
            momenta = (rows[:, :gp.n_loops] @ loop + rows[:, gp.n_loops:] @ external).reshape(5, -1)
            index = np.full((5, 1), channel)
            np.testing.assert_allclose(gp.from_generation_lmb_rep(loop.reshape(5, -1), index), momenta)
            np.testing.assert_allclose(gp.to_generation_lmb_rep(momenta.copy(), index), loop.reshape(5, -1), atol=1e-9)


def test_state_graph_properties_follow_the_momentum_routing(gammaloop_backend):
    try:
        state_folder, process_id, integrand_name = _resolve_inputs(None, None, None)
    except ValueError as err:
        pytest.skip(str(err))

    metadata = dict(kind="gammaloop", state_folder=state_folder, process_id=process_id, integrand_name=integrand_name)
    _check_geometry(
        json.loads(gammaloop_backend.parse_state_simplified(state_folder, process_id, integrand_name)),
        MetaDataParser(metadata=metadata).get_graph_properties())


# A cut two-loop graph in the export's format. Edges 0 and 5 are the two halves of the initial
# state, edge 1 carries no loop momentum, and K(0) belongs to a later edge than K(1).
TWO_LOOP_DOT = """digraph two_loop {
  v0[int_id="V_0"];
  v1[int_id="V_1"];
  v2[int_id="V_2"];
  ext0 [style=invis];
  ext0 -> v2:0 [id=0 is_cut="9" lmb_rep="gammalooprs::P(0,gammalooprs::a___)" particle="a"];
  v2:1 -> v0:2 [id=1 lmb_rep="gammalooprs::P(0,gammalooprs::a___)" particle="a"];
  v0:3 -> v1:4 [id=2 lmb_id="1" lmb_rep="gammalooprs::K(1,gammalooprs::a___)" particle="d"];
  v1:5 -> v0:6 [id=3 lmb_id="0" lmb_rep="gammalooprs::K(0,gammalooprs::a___)" particle="d"];
  v0:7 -> v1:8 [id=4 lmb_rep="-1*gammalooprs::K(1,gammalooprs::a___)+gammalooprs::K(0,gammalooprs::a___)+gammalooprs::P(0,gammalooprs::a___)" particle="t"];
  ext5 [style=invis];
  v1:9 -> ext5 [id=5 is_cut="9" particle="a"];
}
"""


def _two_loop_state(**changes) -> dict:
    group = dict(group_id=0, master_graph_id=0, loop_momentum_bases_edge_ids=[[2, 3], [2, 4], [3, 4]],
                 generation_lmb_edge_ids=[3, 2], orientation_ids=[], orientation_signatures=[])
    state = dict(dot_file=TWO_LOOP_DOT, external_momenta=[[500.0, 3.0, -4.0, 5.0]], e_cm=500.0,
                 model=json.dumps(dict(particles=[dict(name="a", mass="ZERO"), dict(name="d", mass="ZERO"),
                                                  dict(name="t", mass="MT")],
                                       parameters=[dict(name="MT", value=[173.0, 0.0])])))
    state.update((key, value) for key, value in changes.items() if key in state)
    group.update((key, value) for key, value in changes.items() if key in group)
    return dict(state, graph_groups=[group])


def _parse_two_loop_state(gammaloop_backend, monkeypatch, state: dict):
    monkeypatch.setattr(gammaloop_backend, "parse_state_simplified", lambda *args: json.dumps(state))
    return MetaDataParser(metadata=dict(
        kind="gammaloop", state_folder="unused", process_id=0, integrand_name="unused")).get_graph_properties()


def test_loop_momentum_order_differs_from_edge_order(gammaloop_backend, monkeypatch):
    state = _two_loop_state()
    gp = _parse_two_loop_state(gammaloop_backend, monkeypatch, state)
    _check_geometry(state, gp)
    assert gp.edge_src_dst_vertices == [[0, 1], [1, 0], [0, 1]]
    assert gp.graph_external_vertices == [1, 2]
    assert gp.graph_signature.tolist() == [[0, 1], [1, 0], [1, -1]]
    assert gp.edge_momentum_shifts.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, -4.0, 5.0]]
    assert gp.generation_lmb_edges.tolist() == [1, 0]
    assert gp.channel_masses.tolist() == [[0.0, 0.0], [0.0, 173.0], [0.0, 173.0]]


@pytest.mark.parametrize("changes, message", [
    # The default cross-section export: the same edges, but no routing.
    (dict(dot_file=re.sub(r' lmb_(id|rep)="[^"]*"', "", TWO_LOOP_DOT)), "no loop-momentum routing"),
    (dict(dot_file=TWO_LOOP_DOT.replace('lmb_id="1"', "")), "not an integer combination"),
    (dict(dot_file=TWO_LOOP_DOT.replace("gammalooprs::K(1", "other::K(1")), "not an integer combination"),
    (dict(external_momenta=[]), "not an integer combination"),
    (dict(generation_lmb_edge_ids=[2, 3]), "in this order"),
    (dict(loop_momentum_bases_edge_ids=[[1, 2]]), "without loop momentum"),
    (dict(loop_momentum_bases_edge_ids=[[2]]), "not a basis"),
    (dict(loop_momentum_bases_edge_ids=[[2, 2]]), "not a basis"),
])
def test_inconsistent_routing_is_rejected(gammaloop_backend, monkeypatch, changes, message):
    with pytest.raises(ValueError, match=message):
        _parse_two_loop_state(gammaloop_backend, monkeypatch, _two_loop_state(**changes))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print parse_state_simplified output for a GammaLoop state."
    )
    parser.add_argument("--state-folder", default=None)
    parser.add_argument("--process-id", default=None)
    parser.add_argument("--integrand-name", default=None)
    args = parser.parse_args()

    state_folder, process_id, integrand_name = _resolve_inputs(
        args.state_folder,
        args.process_id,
        args.integrand_name,
    )
    hline = 50*"="
    print(hline)
    print("Rust parsed data")
    print(hline)
    _parse_and_print(state_folder, process_id, integrand_name)
    Parser = MetaDataParser(
        metadata=dict(kind="gammaloop", state_folder=state_folder, process_id=process_id, integrand_name=integrand_name)
    )
    graph_properties = Parser.get_graph_properties()
    print(hline)
    print("glnis parsed graph properties")
    print(hline)
    if isinstance(graph_properties, list):
        graph_properties = graph_properties[0]

    _print_summary(asdict(graph_properties))

if __name__ == "__main__":
    main()
