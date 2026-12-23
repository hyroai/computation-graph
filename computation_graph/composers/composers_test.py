import gc
import weakref

import pytest

import computation_graph.graph
from computation_graph import base_types, composers, graph, graph_runners


def test_unary_composition_with_graph_destination():
    result = graph_runners.nullary_infer_sink(
        composers.compose_unary(
            composers.compose_left(lambda: 1, lambda a, b: a - b, key="a"), lambda: 2
        )
    )

    assert result == -1


def test_unary_composition_on_unbounded_kwargs_in_graph_destination():
    result = graph_runners.nullary_infer_sink(
        composers.compose_left_unary(
            lambda: 2,
            composers.compose_left_unary(
                lambda *args, **kwargs: args[0] - 3, lambda x: x
            ),
        )
    )
    assert result == -1


def test_infer_sink_edge_case_all_future_edges_with_single_destination():
    s = computation_graph.graph.make_source()

    def c_b(c, b):
        return b

    two_future_edges_single_dest = graph.merge_graphs(
        composers.compose_left_source(s, "c", c_b),
        composers.compose_left_source(s, "b", c_b),
        sink_node_or_graph=graph.make_computation_node(c_b),
    )

    composers.compose_left_unary(two_future_edges_single_dest, lambda x: x)


def test_compose_dict():
    def add(a, b):
        return a + b

    result = graph_runners.nullary_infer_sink(
        composers.compose_dict(add, {"a": lambda: 3, "b": lambda: 4})
    )
    assert result == 7


def test_compose_dict_with_graph_destination():
    def add(a, b):
        return a + b

    destination_graph = composers.compose_left(lambda: 3, add, key="a")
    result = graph_runners.nullary_infer_sink(
        composers.compose_dict(destination_graph, {"b": lambda: 4})
    )
    assert result == 7


def test_ambiguity_does_not_blow_up():
    counter = 0

    def increment():
        nonlocal counter
        counter += 1

    def g():
        return "x"

    for _ in range(15):
        g = composers.make_first(
            composers.compose_left_unary(g, lambda x: increment() or x + "a"),
            composers.compose_left_unary(g, lambda x: increment() or x + "b"),
        )
    graph_runners.nullary_infer_sink(g)
    assert counter == 30


def _shared(x: int) -> int:
    return x


def _other(x: int) -> int:
    return x


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            composers.compose_left_unary(_shared, lambda x: x), id="as a source"
        ),
        pytest.param(
            composers.compose_left_unary(lambda x: x, _shared), id="as a destination"
        ),
        pytest.param(
            composers.make_and([_shared, lambda x: x], lambda *args: args),
            id="among the args",
        ),
    ],
)
def test_composition_adds_no_edge_into_a_node_the_source_has(
    source: base_types.GraphType,
) -> None:
    """The source has the shared node in one of its edges, so an edge into it would make a cycle."""
    destination = composers.make_and([_shared, _other], lambda *args: args)
    composed = composers.compose_left_unary(source, destination)
    assert {
        edge.destination for edge in composed.edges - source.edges - destination.edges
    } == {graph.make_computation_node(_other)}


def test_composition_keeps_no_reference_to_its_input_graphs() -> None:
    source = composers.compose_left_unary(_shared, lambda x: x)
    destination = composers.compose_left_unary(_other, lambda x: x)
    composed = composers.compose_left_unary(source, destination)
    inputs = [weakref.ref(source.edges), weakref.ref(destination.edges)]
    del source, destination
    gc.collect()
    assert composed.edges
    assert [edges() for edges in inputs] == [None, None]
