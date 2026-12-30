package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Test

class SubgraphTest {
    @Test
    fun radiusKeepsDirectedEdgesAndHidesAllSelectedLabels() {
        val graph =
            ActionGraph(
                listOf(
                    GraphNode("a", NodeKind.ACTION, "walk", "hidden-action-uri"),
                    GraphNode("b", NodeKind.ACTION, "grab", "visible-action-uri"),
                    GraphNode("c", NodeKind.OBJECT, "cup", "hidden-object-uri"),
                ),
                listOf(GraphEdge("b", "nextEvent", "a"), GraphEdge("b", "mainObject", "c")),
            )
        val neighborhood = Neighborhood(graph)
        val hidden = setOf("a", "c")
        assertEquals(
            Subgraph(listOf("[MASK:ACTION]", "ACTION:grab"), listOf(SubgraphEdge(1, "nextEvent", 0))),
            neighborhood.extract("a", hidden, 1),
        )
        assertEquals(
            Subgraph(
                listOf("[MASK:ACTION]", "ACTION:grab", "[MASK:OBJECT]"),
                listOf(SubgraphEdge(1, "nextEvent", 0), SubgraphEdge(1, "mainObject", 2)),
            ),
            neighborhood.extract("a", hidden, 2),
        )
    }
}
