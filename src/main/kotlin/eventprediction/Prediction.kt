package eventprediction

import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.exp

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

internal enum class PredictionMode(
    val walks: Int,
) {
    INDEPENDENT(5),
    PAPER(3),
    ;

    companion object {
        fun parse(value: String?): PredictionMode =
            when (value) {
                null, "independent" -> INDEPENDENT
                "paper" -> PAPER
                else -> error("Prediction mode must be independent or paper")
            }
    }
}

internal fun predictBert(
    checkpoint: Path,
    corpus: Path,
    output: Path,
    mode: PredictionMode = PredictionMode.INDEPENDENT,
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
                        .take(mode.walks)
                val candidates = predictor.words.indices.filter { predictor.words[it].startsWith("${target.kind}:") }
                val scores =
                    when {
                        contexts.isEmpty() || candidates.isEmpty() -> emptyList()
                        mode == PredictionMode.PAPER -> scoreWalks(predictor, contexts, target)
                        else -> contexts.map { scoreWalks(predictor, listOf(it), target).single() }
                    }
                val votes = scores.map { row -> predictor.words[candidates.maxBy { row[it] }] }
                val prediction =
                    when (mode) {
                        PredictionMode.PAPER -> majorityVote(votes)
                        PredictionMode.INDEPENDENT -> meanProbabilityPrediction(scores, candidates)?.let { predictor.words[it] }
                    }
                val reason =
                    when {
                        contexts.isEmpty() -> "no-walk"
                        candidates.isEmpty() -> "no-candidates"
                        contexts.size < mode.walks && mode == PredictionMode.PAPER -> "fewer-than-three-walks"
                        contexts.size < mode.walks -> "fewer-than-five-walks"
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

internal fun scoreWalks(
    predictor: BertPredictor,
    contexts: List<Walk>,
    target: Target,
): List<FloatArray> {
    val tokens = mutableListOf(CLS)
    val positions = mutableListOf<Int>()
    val budget = (predictor.settings.length - 1 - contexts.size) / contexts.size
    for (walk in contexts) {
        val position = walk.ids.indexOf(target.node)
        check(walk.tokens[position] == MASK) { "Unmasked evaluation target ${target.node}" }
        val start = (position - budget / 2).coerceIn(0, (walk.tokens.size - budget).coerceAtLeast(0))
        positions.add(tokens.size + position - start)
        tokens.addAll(walk.tokens.drop(start).take(budget))
        tokens.add(SEP)
    }
    return predictor.logits(tokens, positions)
}

internal fun meanProbabilityPrediction(
    scores: List<FloatArray>,
    candidates: List<Int>,
): Int? {
    if (scores.isEmpty() || candidates.isEmpty()) return null
    val totals = candidateProbabilityTotals(scores, candidates)
    return candidates[totals.indices.maxBy { totals[it] }]
}

internal fun candidateProbabilityTotals(
    scores: List<FloatArray>,
    candidates: List<Int>,
): DoubleArray {
    val totals = DoubleArray(candidates.size)
    for (row in scores) {
        val max = candidates.maxOf { row[it] }
        val probabilities = DoubleArray(candidates.size) { exp((row[candidates[it]] - max).toDouble()) }
        val denominator = probabilities.sum()
        for (i in totals.indices) totals[i] += probabilities[i] / denominator
    }
    return totals
}

internal fun majorityVote(votes: List<String>): String? {
    val counts = votes.groupingBy { it }.eachCount()
    return votes.maxByOrNull { counts.getValue(it) }
}
