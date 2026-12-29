package eventprediction

import de.uni_mannheim.informatik.dws.jrdf2vec.walk_generation.data_structures.TripleDataSetMemory
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.roundToInt
import kotlin.random.Random

internal const val MASK = "[MASK]"

internal fun GraphNode.token(): String = "${kind.name}:$label"

internal data class Walk(
    val ids: List<String>,
    val tokens: List<String>,
)

internal fun walks(
    graph: ActionGraph,
    seed: Long,
    depth: Int,
    count: Int,
): List<Walk> {
    require(depth >= 0 && count > 0 && graph.nodes.isNotEmpty()) { "Expected nonempty graph, nonnegative depth and positive count" }
    val index = TripleDataSetMemory()
    for (edge in graph.edges) index.addObjectTriple(edge.from, edge.relation, edge.to)
    val nodes = graph.nodes.associateBy { it.id }
    val random = Random(seed)
    val starts = graph.nodes.map { it.id }.shuffled(random)
    return List(count) { walkIndex ->
        var current = starts[walkIndex % starts.size]
        var previous: String? = null
        val ids = mutableListOf(current)
        val tokens = mutableListOf(nodes.getValue(current).token())
        for (step in 0 until depth) {
            val forward = index.getObjectTriplesInvolvingSubject(current).orEmpty().map { it.predicate to it.`object` }
            val reverse = index.getObjectTriplesInvolvingObject(current).orEmpty().map { "^" + it.predicate to it.subject }
            val choices = (forward + reverse).filter { it.second != previous }.sortedWith(compareBy({ it.first }, { it.second }))
            val (relation, next) = choices.randomOrNull(random) ?: break
            ids.add("")
            tokens.add("REL:$relation")
            ids.add(next)
            tokens.add(nodes.getValue(next).token())
            previous = current
            current = next
        }
        Walk(ids, tokens)
    }
}

internal fun prepareCorpus(
    root: Path,
    manifest: Path,
    output: Path,
    seed: Long,
    depth: Int,
    count: Int,
    trainingMask: TrainingMask = TrainingMask(),
) {
    Files.createDirectories(output)
    val rows = Files.readAllLines(manifest).drop(1).map { it.split('\t') }
    require(rows.isNotEmpty() && rows.all { it.size == 7 && it[3] in setOf("train", "evaluation") })
    Files.newBufferedWriter(output.resolve("train.tsv")).use { train ->
        Files.newBufferedWriter(output.resolve("evaluation.tsv")).use { evaluation ->
            Files.newBufferedWriter(output.resolve("targets.tsv")).use { targets ->
                Files.newBufferedWriter(output.resolve("truth.tsv")).use { truth ->
                    for (row in rows) {
                        val (id, _, _, split, path) = row
                        val file = root.resolve(path)
                        require(sha256(file) == row[5]) { "Checksum mismatch: $file" }
                        val graph = convertGraph(file)
                        val graphSeed = seed xor id.hashCode().toLong()
                        val random = Random(graphSeed)
                        val candidates = graph.nodes.filter { it.kind != NodeKind.CONTEXT }
                        if (split == "train") {
                            for (walk in walks(graph, graphSeed, depth, count)) {
                                val eligible = walk.tokens.indices.filter { isTarget(walk.tokens[it]) }
                                if (eligible.isEmpty()) continue
                                repeat(5) {
                                    val positions = trainingMask.positions(walk, eligible, random)
                                    val labels = positions.sorted().joinToString(",") { "$it:${encode(walk.tokens[it])}" }
                                    train
                                        .appendLine(
                                            walk.tokens
                                                .mapIndexed {
                                                    i,
                                                    token,
                                                    ->
                                                    encode(if (i in positions) MASK else token)
                                                }.joinToString(",") +
                                                "\t" +
                                                labels,
                                        )
                                }
                            }
                        } else {
                            val hidden = candidates.shuffled(random).take(maskCount(candidates.size)).associateBy { it.id }
                            for (target in hidden.values) {
                                targets.appendLine("$id\t${target.id}\t${target.kind}")
                                truth.appendLine("$id\t${target.id}\t${target.kind}\t${encode(target.token())}")
                            }
                            val masked =
                                graph.copy(nodes = graph.nodes.map { if (it.id in hidden) it.copy(label = MASK, source = "") else it })
                            for (walk in walks(masked, graphSeed, depth, count)) {
                                val tokens = walk.tokens.mapIndexed { i, token -> encode(if (walk.ids[i] in hidden) MASK else token) }
                                evaluation.appendLine("$id\t${walk.ids.joinToString(",")}\t${tokens.joinToString(",")}")
                            }
                        }
                    }
                }
            }
        }
    }
    Files
        .writeString(
            output.resolve("settings.txt"),
            "seed=$seed\ndepth=$depth\nwalksPerGraph=$count\nmaskFraction=0.2\ntrainingMasks=5\ntrainingMaskFraction=${trainingMask.fraction}\ntrainingMaskStrategy=${trainingMask.strategy.name.lowercase()}\n",
        )
}

private fun maskCount(size: Int): Int = if (size == 0) 0 else (size * 0.2).roundToInt().coerceAtLeast(1)

private fun isTarget(token: String): Boolean = token.startsWith("ACTION:") || token.startsWith("OBJECT:")
