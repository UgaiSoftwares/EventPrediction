package eventprediction

import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.time.measureTime

private const val DIMENSION = 200

private data class Link(
    val head: Int,
    val relation: Int,
    val tail: Int,
)

private data class LinkQuery(
    val neighbor: Int,
    val relation: Int,
    val missingHead: Boolean,
) {
    fun fill(candidate: Int): Link = if (missingHead) Link(candidate, relation, neighbor) else Link(neighbor, relation, candidate)
}

private fun readTrainingWalks(path: Path): List<List<String>> =
    Files.readAllLines(path).filterIndexed { i, _ -> i % 5 == 0 }.map { line ->
        val (encoded, labels) = line.split('\t')
        val tokens = encoded.split(',').map(::decode).toMutableList()
        labels.split(',').forEach {
            val (index, label) = it.split(':', limit = 2)
            tokens[index.toInt()] = decode(label)
        }
        tokens
    }

private fun vectors(
    size: Int,
    random: Random,
    dimension: Int = DIMENSION,
): Array<FloatArray> = Array(size) { FloatArray(dimension) { random.nextFloat() * 0.2f - 0.1f } }

private fun dot(
    a: FloatArray,
    b: FloatArray,
): Float {
    var sum = 0f
    for (i in a.indices) sum += a[i] * b[i]
    return sum
}

private fun sigmoid(score: Float): Float = (1.0 / (1.0 + exp(-score.toDouble()))).toFloat()

private class KnowledgeEmbedding(
    size: Int,
    private val complex: Boolean,
    random: Random,
    private val settings: EmbeddingSettings,
) {
    private val entities = vectors(size, random, settings.dimension)
    private val relations = vectors(size, random, settings.dimension)

    fun score(link: Link): Float {
        val h = entities[link.head]
        val r = relations[link.relation]
        val t = entities[link.tail]
        var result = 0f
        if (complex) {
            val half = settings.dimension / 2
            for (i in 0 until half) {
                val j = i + half
                result += (h[i] * r[i] - h[j] * r[j]) * t[i] + (h[i] * r[j] + h[j] * r[i]) * t[j]
            }
        } else {
            for (i in h.indices) {
                val delta = h[i] + r[i] - t[i]
                result -= delta * delta
            }
            result += 1f
        }
        return result
    }

    fun update(
        link: Link,
        label: Float,
    ) {
        val h = entities[link.head]
        val r = relations[link.relation]
        val t = entities[link.tail]
        val factor = settings.learningRate * (label - sigmoid(score(link)))
        if (complex) {
            val half = settings.dimension / 2
            for (i in 0 until half) {
                val j = i + half
                val hr = h[i]
                val hi = h[j]
                val rr = r[i]
                val ri = r[j]
                val tr = t[i]
                val ti = t[j]
                h[i] += factor * (rr * tr + ri * ti)
                h[j] += factor * (rr * ti - ri * tr)
                r[i] += factor * (hr * tr + hi * ti)
                r[j] += factor * (hr * ti - hi * tr)
                t[i] += factor * (hr * rr - hi * ri)
                t[j] += factor * (hr * ri + hi * rr)
            }
        } else {
            for (i in h.indices) {
                val update = factor * 2f * (h[i] + r[i] - t[i])
                h[i] -= update
                r[i] -= update
                t[i] += update
            }
        }
    }
}

private fun trainKnowledgeEmbedding(
    links: List<Link>,
    words: List<String>,
    complex: Boolean,
    random: Random,
    settings: EmbeddingSettings,
): KnowledgeEmbedding {
    val model = KnowledgeEmbedding(words.size, complex, random, settings)
    val observed = links.toHashSet()
    val replacements = words.indices.groupBy { words[it].substringBefore(':') }
    repeat(settings.epochs) {
        for (link in links.shuffled(random)) {
            model.update(link, 1f)
            repeat(settings.negativesPerSide) {
                val heads = replacements.getValue(words[link.head].substringBefore(':'))
                val tails = replacements.getValue(words[link.tail].substringBefore(':'))
                val negativeHead = link.copy(head = heads.random(random))
                if (negativeHead !in observed) model.update(negativeHead, 0f)
                val negativeTail = link.copy(tail = tails.random(random))
                if (negativeTail !in observed) model.update(negativeTail, 0f)
            }
        }
    }
    return model
}

private fun wordEmbeddings(
    walks: List<List<Int>>,
    size: Int,
    cbow: Boolean,
    random: Random,
    settings: WalkEmbeddingSettings,
): Array<FloatArray> {
    val dimension = settings.dimension
    val input = vectors(size, random, dimension)
    val output = Array(size) { FloatArray(dimension) }

    fun update(
        context: List<Int>,
        target: Int,
    ) {
        val mean = FloatArray(dimension)
        for (id in context) for (d in mean.indices) mean[d] += input[id][d] / context.size
        val delta = FloatArray(dimension)
        repeat(4) { step ->
            val candidate = if (step == 0) target else random.nextInt(size)
            if (step > 0 && candidate == target) return@repeat
            val weights = output[candidate]
            val factor = 0.025f * ((if (step == 0) 1f else 0f) - sigmoid(dot(mean, weights)))
            for (d in mean.indices) {
                delta[d] += factor * weights[d]
                weights[d] += factor * mean[d]
            }
        }
        for (id in context) for (d in delta.indices) input[id][d] += delta[d] / context.size
    }
    repeat(3) {
        for (walk in walks.shuffled(random)) {
            for (i in walk.indices) {
                val context =
                    ((i - settings.window).coerceAtLeast(0)..(i + settings.window.coerceAtMost(walk.lastIndex - i)))
                        .filter { it != i }
                        .map { walk[it] }
                if (context.isEmpty()) continue
                if (cbow) update(context, walk[i]) else context.forEach { update(listOf(walk[i]), it) }
            }
        }
    }
    return input
        .map { vector ->
            val norm = sqrt(dot(vector, vector)).coerceAtLeast(1e-8f)
            FloatArray(dimension) { vector[it] / norm }
        }.toTypedArray()
}

private fun densePredictions(
    links: List<Link>,
    embeddings: Array<FloatArray>,
    queries: List<LinkQuery>,
    seed: Long,
    settings: WalkEmbeddingSettings,
): Map<LinkQuery, FloatArray> {
    val dimension = settings.dimension
    val predictions = mutableMapOf<LinkQuery, FloatArray>()
    val device = computeDevice()
    for (missingHead in listOf(true, false)) {
        val selected = queries.filter { it.missingHead == missingHead }.distinct()
        if (selected.isEmpty()) continue
        ai.djl.engine.Engine
            .getEngine("PyTorch")
            .setRandomSeed(seed.toInt())
        val modelBlock = SequentialBlock()
        repeat(settings.predictorLayers - 1) {
            modelBlock.add(Linear.builder().setUnits(settings.predictorWidth.toLong()).build())
            modelBlock.add(Activation::gelu)
        }
        modelBlock.add(Linear.builder().setUnits(dimension.toLong()).build())
        val loss = Loss.l2Loss()
        val config =
            DefaultTrainingConfig(loss)
                .optDevices(arrayOf(device))
                .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.001f)).build())
        Model.newInstance("walk-link", device, ENGINE).use { model ->
            model.block = modelBlock
            model.newTrainer(config).use { trainer ->
                val random = Random(seed)
                trainer.initialize(Shape(64, 2L * dimension))
                repeat(12) {
                    for (batch in links.shuffled(random).chunked(64)) {
                        trainer.manager.newSubManager().use { manager ->
                            val input = FloatArray(batch.size * 2 * dimension)
                            val labels = FloatArray(batch.size * dimension)
                            batch.forEachIndexed { i, link ->
                                embeddings[if (missingHead) link.tail else link.head].copyInto(input, i * 2 * dimension)
                                embeddings[link.relation].copyInto(input, (i * 2 + 1) * dimension)
                                embeddings[if (missingHead) link.head else link.tail].copyInto(labels, i * dimension)
                            }
                            trainer.newGradientCollector().use { gradients ->
                                val result = trainer.forward(NDList(manager.create(input, Shape(batch.size.toLong(), 2L * dimension))))
                                gradients
                                    .backward(
                                        loss
                                            .evaluate(
                                                NDList(manager.create(labels, Shape(batch.size.toLong(), dimension.toLong()))),
                                                result,
                                            ),
                                    )
                            }
                            trainer.step()
                        }
                    }
                }
                for (query in selected) {
                    trainer.manager.newSubManager().use { manager ->
                        val input = embeddings[query.neighbor] + embeddings[query.relation]
                        predictions[query] = trainer.evaluate(NDList(manager.create(input, Shape(1, 2L * dimension)))).head().toFloatArray()
                    }
                }
            }
        }
    }
    return predictions
}

private fun findQuery(
    target: Target,
    walks: List<Walk>,
    ids: Map<String, Int>,
): LinkQuery? {
    for (walk in walks) {
        for (i in walk.ids.indices step 2) {
            if (walk.ids[i] != target.node) continue
            for (offset in listOf(-2, 2)) {
                val neighbor = ids[walk.tokens.getOrNull(i + offset)] ?: continue
                val relation = ids[walk.tokens[i + offset / 2]] ?: continue
                return LinkQuery(neighbor, relation, offset > 0)
            }
        }
    }
    return null
}

internal fun runBaselines(
    corpus: Path,
    output: Path,
    seed: Long,
    runs: Int,
    settings: EmbeddingSettings = EmbeddingSettings(),
    embeddingMethod: String? = null,
    walkEmbeddingSettings: WalkEmbeddingSettings = WalkEmbeddingSettings(),
    maxWalks: Int = 1,
) {
    require(runs > 0)
    require(maxWalks == 1 || maxWalks == PredictionMode.INDEPENDENT.walks) { "WALKS must be 1 or 5" }
    require(embeddingMethod == null || embeddingMethod in setOf("TransE", "ComplEx", "CBOW", "Skip-gram"))
    require((embeddingMethod != null && embeddingMethod != "ComplEx") || settings.dimension % 2 == 0) {
        "ComplEx dimension must be even (real and imaginary parts)"
    }
    Files.createDirectories(output)
    val walkTokens = readTrainingWalks(corpus.resolve("train.tsv"))
    val words = walkTokens.flatten().toSortedSet().toList()
    val ids = words.withIndex().associate { it.value to it.index }
    val encodedWalks = walkTokens.map { walk -> walk.map(ids::getValue) }
    val links =
        encodedWalks.flatMap { walk -> (0 until walk.size - 2 step 2).map { Link(walk[it], walk[it + 1], walk[it + 2]) } }.distinct()
    require(links.isNotEmpty()) { "No training links found" }
    val targets = readTargets(corpus.resolve("targets.tsv"))
    val walks = readEvaluationWalks(corpus.resolve("evaluation.tsv"))
    val queries =
        targets.associateWith { target ->
            val contexts = walks[target.graph].orEmpty()
            if (maxWalks == 1) {
                listOfNotNull(findQuery(target, contexts, ids))
            } else {
                contexts
                    .asSequence()
                    .filter { target.node in it.ids }
                    .distinct()
                    .take(maxWalks)
                    .mapNotNull { findQuery(target, listOf(it), ids) }
                    .toList()
            }
        }
    val uniqueQueries = queries.values.flatten().distinct()
    val candidates = NodeKind.entries.associateWith { kind -> words.indices.filter { words[it].startsWith("${kind.name}:") } }
    val methods = if (embeddingMethod == null) listOf("TransE", "ComplEx", "CBOW", "Skip-gram") else listOf(embeddingMethod)
    val rates = methods.associateWith { mutableListOf<Double>() }
    Files.newBufferedWriter(output.resolve("comparison.tsv")).use { report ->
        report.appendLine("method\tseed\tseconds\t$HITS_HEADER")
        repeat(runs) { run ->
            for (method in methods) {
                val runSeed = seed + run
                val random = Random(runSeed)
                val path = output.resolve("$method-$runSeed.tsv")
                val elapsed =
                    measureTime {
                        val scorer: (LinkQuery, Int) -> Float
                        if (method == "TransE" || method == "ComplEx") {
                            val model = trainKnowledgeEmbedding(links, words, method == "ComplEx", random, settings)
                            scorer = { query, candidate -> model.score(query.fill(candidate)) }
                        } else {
                            val embeddings = wordEmbeddings(encodedWalks, words.size, method == "CBOW", random, walkEmbeddingSettings)
                            val estimates =
                                densePredictions(links, embeddings, uniqueQueries, runSeed, walkEmbeddingSettings)
                            scorer = { query, candidate -> dot(estimates.getValue(query), embeddings[candidate]) }
                        }
                        Files.newBufferedWriter(path).use { predictions ->
                            for ((target, targetQueries) in queries) {
                                val labels = candidates.getValue(target.kind)
                                val prediction =
                                    if (targetQueries.size <= 1) {
                                        targetQueries.firstOrNull()?.let { query -> labels.maxByOrNull { scorer(query, it) } }
                                    } else {
                                        val scores =
                                            targetQueries.map { query ->
                                                FloatArray(words.size).also { row ->
                                                    for (label in labels) row[label] = scorer(query, label)
                                                }
                                            }
                                        meanProbabilityPrediction(scores, labels)
                                    }
                                predictions
                                    .appendLine("${target.graph}\t${target.node}\t${prediction?.let { encode(words[it]) }.orEmpty()}")
                            }
                        }
                    }
                val metrics = evaluate(corpus.resolve("truth.tsv"), path, ids.keys)
                for (hits in metrics) report.appendLine("$method\t$runSeed\t${elapsed.inWholeMilliseconds / 1000.0}\t${hits.row()}")
                report.flush()
                rates.getValue(method).add(metrics.first().rate)
            }
        }
        for ((method, scores) in rates) report.appendLine("$method\tmean\t\tall\t\t\t\t\t${scores.average()}")
    }
}
