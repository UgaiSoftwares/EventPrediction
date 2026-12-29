package eventprediction

import java.nio.file.Files
import java.nio.file.Path

internal data class Target(
    val graph: String,
    val node: String,
    val kind: NodeKind,
)

internal fun readTargets(path: Path): List<Target> =
    Files.readAllLines(path).map { line ->
        val (graph, node, kind) = line.split('\t')
        Target(graph, node, NodeKind.valueOf(kind))
    }

internal fun readEvaluationWalks(path: Path): Map<String, List<Walk>> =
    Files
        .readAllLines(path)
        .map { line ->
            val (graph, ids, tokens) = line.split('\t')
            graph to Walk(ids.split(','), tokens.split(',').map(::decode))
        }.groupBy({ it.first }, { it.second })

internal fun predictBert(
    checkpoint: Path,
    corpus: Path,
    output: Path,
) {
    val graphs = readEvaluationWalks(corpus.resolve("evaluation.tsv"))
    val targets = readTargets(corpus.resolve("targets.tsv"))
    BertPredictor(checkpoint).use { predictor ->
        Files.newBufferedWriter(output).use { out ->
            for (target in targets) {
                val contexts =
                    graphs[target.graph]
                        .orEmpty()
                        .filter { target.node in it.ids }
                        .distinct()
                        .take(3)
                val candidates = predictor.words.indices.filter { predictor.words[it].startsWith("${target.kind}:") }
                val votes =
                    if (contexts.isEmpty() || candidates.isEmpty()) {
                        emptyList()
                    } else {
                        val tokens = mutableListOf(CLS)
                        val positions = mutableListOf<Int>()
                        val budget = (predictor.settings.length - 1 - contexts.size) / contexts.size
                        for (walk in contexts) {
                            val position = walk.ids.indexOf(target.node)
                            val start = (position - budget / 2).coerceIn(0, (walk.tokens.size - budget).coerceAtLeast(0))
                            check(walk.tokens[position] == MASK) { "Unmasked evaluation target ${target.node}" }
                            positions.add(tokens.size + position - start)
                            tokens.addAll(walk.tokens.drop(start).take(budget))
                            tokens.add(SEP)
                        }
                        predictor.logits(tokens, positions).map { scores -> predictor.words[candidates.maxBy { scores[it] }] }
                    }
                val prediction = majorityVote(votes)
                val reason =
                    when {
                        contexts.isEmpty() -> "no-walk"
                        candidates.isEmpty() -> "no-candidates"
                        contexts.size < 3 -> "fewer-than-three-walks"
                        else -> ""
                    }
                out
                    .appendLine(
                        listOf(
                            target.graph,
                            target.node,
                            prediction?.let(::encode).orEmpty(),
                            votes.joinToString(",") { encode(it) },
                            reason,
                        ).joinToString("\t"),
                    )
            }
        }
    }
}

internal fun majorityVote(votes: List<String>): String? {
    val counts = votes.groupingBy { it }.eachCount()
    return votes.maxByOrNull { counts.getValue(it) }
}
