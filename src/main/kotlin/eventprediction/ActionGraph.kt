package eventprediction

import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.RDFNode
import org.apache.jena.rdf.model.Resource
import org.apache.jena.riot.RDFDataMgr
import org.apache.jena.vocabulary.RDF
import org.apache.jena.vocabulary.RDFS
import java.nio.file.Files
import java.nio.file.Path
import java.util.Base64

internal enum class NodeKind { ACTION, OBJECT, CONTEXT }

internal data class GraphNode(
    val id: String,
    val kind: NodeKind,
    val label: String,
    val source: String,
)

internal data class GraphEdge(
    val from: String,
    val relation: String,
    val to: String,
)

internal data class ActionGraph(
    val nodes: List<GraphNode>,
    val edges: List<GraphEdge>,
)

private const val ONTOLOGY = "http://kgrc4si.home.kg/virtualhome2kg/ontology/"

internal fun convertGraph(file: Path): ActionGraph {
    val model = RDFDataMgr.loadModel(file.toUri().toString())
    try {
        return convertGraph(model)
    } finally {
        model.close()
    }
}

internal fun convertGraph(model: Model): ActionGraph {
    val nodes = linkedMapOf<String, GraphNode>()
    val edges = linkedSetOf<GraphEdge>()
    val eventTypes = listOf("Event", "StartEvent", "EndEvent", "InitialEvent")
    val events =
        eventTypes.flatMap { model.listResourcesWithProperty(RDF.type, model.createResource(ONTOLOGY + it)).toList() } +
            model.listSubjectsWithProperty(model.createProperty(ONTOLOGY + "action")).toList() +
            model
                .listStatements(null, model.createProperty(ONTOLOGY + "nextEvent"), null as RDFNode?)
                .toList()
                .flatMap { listOf(it.subject, it.resource) }
    val statesByObject =
        model
            .listStatements(null, model.createProperty(ONTOLOGY + "isStateOf"), null as RDFNode?)
            .toList()
            .groupBy({ it.resource }, { it.subject })

    fun node(
        key: String,
        kind: NodeKind,
        label: String,
        source: String,
    ): GraphNode = nodes.getOrPut(key) { GraphNode("n${nodes.size}", kind, label, source) }

    val orderedEvents = events.distinct().sortedBy { it.toString() }
    val eventNodes =
        orderedEvents.associateWith { event ->
            val actions =
                model
                    .values(event, "action")
                    .map { it.label() }
                    .distinct()
                    .sorted()
            val kind = if (actions.isEmpty()) NodeKind.CONTEXT else NodeKind.ACTION
            node(event.toString(), kind, actions.joinToString("+").ifEmpty { "event-without-action" }, event.toString())
        }
    for (event in orderedEvents) {
        val eventNode = eventNodes.getValue(event)
        for (next in model.values(event, "nextEvent").map { it.asResource() }) {
            edges.add(GraphEdge(eventNode.id, "nextEvent", eventNodes.getValue(next).id))
        }
        val before = model.values(event, "situationBeforeEvent").toSet()
        val after = model.values(event, "situationAfterEvent").toSet()
        for (relation in listOf("mainObject", "subObject", "object")) {
            for (target in model.values(event, relation).filter { it.isResource }.map { it.asResource() }) {
                val label = target.getProperty(RDFS.label)?.`object`?.label() ?: target.label()
                val states = statesByObject[target].orEmpty()
                val priorStates = states.filter { state -> model.values(state, "partOf").any { it in before } }
                val laterStates = states.filter { state -> model.values(state, "partOf").any { it in after } }

                fun connect(
                    state: Resource?,
                    predicate: String,
                ) {
                    val source = state?.toString() ?: target.toString()
                    val objectNode = node(source, NodeKind.OBJECT, label, source)
                    edges.add(GraphEdge(eventNode.id, predicate, objectNode.id))
                }
                for (state in priorStates.ifEmpty { laterStates }.sortedBy { it.toString() }.ifEmpty { listOf(null) }) {
                    connect(state, relation)
                }
                if (priorStates.isNotEmpty()) {
                    for (state in (laterStates - priorStates.toSet()).sortedBy { it.toString() }) connect(state, "${relation}After")
                }
            }
        }
    }
    return ActionGraph(nodes.values.toList(), edges.sortedWith(compareBy({ it.from }, { it.relation }, { it.to })))
}

private fun Model.values(
    subject: Resource,
    predicate: String,
): List<RDFNode> = listObjectsOfProperty(subject, createProperty(ONTOLOGY + predicate)).toList().sortedBy { it.toString() }

private fun RDFNode.label(): String =
    when {
        isLiteral -> asLiteral().string
        isURIResource -> asResource().localName
        else -> "anonymous"
    }

internal fun writeGraph(
    path: Path,
    graph: ActionGraph,
) {
    Files.newBufferedWriter(path).use { writer ->
        for (node in graph.nodes) writer.appendLine("N\t${node.id}\t${node.kind}\t${encode(node.label)}\t${encode(node.source)}")
        for (edge in graph.edges) writer.appendLine("E\t${edge.from}\t${edge.relation}\t${edge.to}")
    }
}

internal fun readGraph(path: Path): ActionGraph {
    val nodes = mutableListOf<GraphNode>()
    val edges = mutableListOf<GraphEdge>()
    Files.newBufferedReader(path).useLines { lines ->
        for (line in lines) {
            val fields = line.split('\t')
            when (fields[0]) {
                "N" -> nodes.add(GraphNode(fields[1], NodeKind.valueOf(fields[2]), decode(fields[3]), decode(fields[4])))
                "E" -> edges.add(GraphEdge(fields[1], fields[2], fields[3]))
                else -> error("Invalid graph record in $path")
            }
        }
    }
    return ActionGraph(nodes, edges)
}

internal fun encode(value: String): String = Base64.getUrlEncoder().withoutPadding().encodeToString(value.toByteArray())

internal fun decode(value: String): String = Base64.getUrlDecoder().decode(value).decodeToString()
