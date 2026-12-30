package eventprediction

internal const val MAX_SUBGRAPH_NODES = 24

internal data class SubgraphEdge(
    val from: Int,
    val relation: String,
    val to: Int,
)

internal data class Subgraph(
    val tokens: List<String>,
    val edges: List<SubgraphEdge>,
)

internal class Neighborhood(
    graph: ActionGraph,
) {
    private val nodes = graph.nodes.associateBy { it.id }
    private val edges = graph.edges
    private val neighbors = mutableMapOf<String, MutableSet<String>>()

    init {
        for (edge in edges) {
            neighbors.getOrPut(edge.from) { linkedSetOf() }.add(edge.to)
            neighbors.getOrPut(edge.to) { linkedSetOf() }.add(edge.from)
        }
    }

    fun extract(
        target: String,
        hidden: Set<String>,
        hops: Int,
    ): Subgraph {
        require(target in nodes && target in hidden && hops > 0)
        val selected = linkedSetOf(target)
        var frontier = listOf(target)
        repeat(hops) {
            val next =
                frontier
                    .flatMap { neighbors[it].orEmpty().sorted() }
                    .distinct()
                    .filterNot { it in selected }
                    .take(MAX_SUBGRAPH_NODES - selected.size)
            selected.addAll(next)
            frontier = next
        }
        val indices = selected.withIndex().associate { it.value to it.index }
        val tokens =
            selected.map { id ->
                val node = nodes.getValue(id)
                if (id in hidden) "[MASK:${node.kind}]" else node.token()
            }
        val internal =
            edges.mapNotNull { edge ->
                val from = indices[edge.from]
                val to = indices[edge.to]
                if (from == null || to == null) null else SubgraphEdge(from, edge.relation, to)
            }
        return Subgraph(tokens, internal)
    }
}
