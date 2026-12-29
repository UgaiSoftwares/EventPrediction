package eventprediction

import java.nio.file.Files
import java.nio.file.Path
import kotlin.time.measureTime

internal data class Hits(
    val scope: String,
    val targets: Int,
    val correct: Int,
    val unavailable: Int,
    val unknown: Int,
) {
    val rate: Double get() = if (targets == 0) Double.NaN else correct.toDouble() / targets

    fun row(): String = "$scope\t$targets\t$correct\t$unavailable\t$unknown\t$rate"
}

internal fun evaluate(
    truth: Path,
    predictions: Path,
    vocabulary: Set<String>? = null,
): List<Hits> {
    val answers =
        Files.readAllLines(truth).map {
            val (graph, id, kind, label) = it.split('\t')
            Target(graph, id, NodeKind.valueOf(kind)) to decode(label)
        }
    val estimates = mutableMapOf<Pair<String, String>, String?>()
    for (line in Files.readAllLines(predictions)) {
        val (graph, id, prediction) = line.split('\t')
        val key = graph to id
        require(key !in estimates) { "Duplicate prediction: $key" }
        estimates[key] = prediction.takeIf { it.isNotEmpty() }?.let(::decode)
    }
    require(answers.isNotEmpty() && answers.map { it.first }.distinct().size == answers.size) { "Expected unique reference targets" }
    return listOf("all", "ACTION", "OBJECT").map { scope ->
        val selected = answers.filter { scope == "all" || it.first.kind.name == scope }
        var correct = 0
        var unavailable = 0
        var unknown = 0
        for ((target, actual) in selected) {
            val estimate = estimates[target.graph to target.node]
            if (estimate == actual) correct++
            if (estimate == null) unavailable++
            if (vocabulary != null && actual !in vocabulary) unknown++
        }
        Hits(scope, selected.size, correct, unavailable, unknown)
    }
}

internal const val HITS_HEADER = "scope\ttargets\tcorrect\tunavailable\tunknown\thits@1"

internal fun runExperiment(
    corpus: Path,
    output: Path,
    settings: BertSettings,
    runs: Int,
) {
    require(runs > 0)
    Files.createDirectories(output)
    val all = mutableListOf<Double>()
    Files
        .newBufferedWriter(
            output.resolve("results.tsv"),
            java.nio.file.StandardOpenOption.CREATE_NEW,
            java.nio.file.StandardOpenOption.WRITE,
        ).use { log ->
            log.appendLine("seed\tseconds\t$HITS_HEADER")
            repeat(runs) { offset ->
                val config = settings.copy(seed = settings.seed + offset)
                val checkpoint = output.resolve("seed-${config.seed}")
                val prediction = checkpoint.resolve("predictions.tsv")
                var metrics: List<Hits>
                val duration =
                    measureTime {
                        trainBert(corpus.resolve("train.tsv"), checkpoint, config)
                        predictBert(checkpoint, corpus, prediction)
                        val vocabulary = Files.readAllLines(checkpoint.resolve("vocabulary.txt")).map(::decode).toSet()
                        metrics = evaluate(corpus.resolve("truth.tsv"), prediction, vocabulary)
                    }
                for (hits in metrics) log.appendLine("${config.seed}\t${duration.inWholeMilliseconds / 1000.0}\t${hits.row()}")
                log.flush()
                all.add(metrics.first().rate)
            }
            log.appendLine("mean\t\tall\t\t\t\t\t${all.average()}")
        }
}
