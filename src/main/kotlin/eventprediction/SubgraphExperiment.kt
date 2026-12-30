package eventprediction

import ai.djl.Model
import ai.djl.engine.Engine
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.LayerNorm
import ai.djl.nn.transformer.BertMaskedLanguageModelBlock
import ai.djl.nn.transformer.IdEmbedding
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.roundToInt
import kotlin.random.Random
import kotlin.time.measureTime

private const val WIDTH = 64
private const val BATCH = 64
private const val EPOCHS = 12
private const val PATTERNS = 100

private class SubgraphEncoder(
    private val vocabularySize: Int,
    private val channels: Int,
    hops: Int,
) : AbstractBlock() {
    private val embedding =
        addChildBlock(
            "nodes",
            IdEmbedding
                .Builder()
                .setDictionarySize(vocabularySize)
                .setEmbeddingSize(WIDTH)
                .build(),
        )
    private val messageLayers =
        List(hops) { index ->
            addChildBlock("message-$index", Linear.builder().setUnits(WIDTH.toLong()).build())
        }
    private val normalizations =
        List(hops) { index ->
            addChildBlock("norm-$index", LayerNorm.builder().axis(2).build())
        }
    private val output = addChildBlock("labels", Linear.builder().setUnits(vocabularySize.toLong()).build())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val batch = inputShapes[0][0]
        val nodes = inputShapes[0][1]
        embedding.initialize(manager, dataType, inputShapes[0])
        messageLayers.forEach { it.initialize(manager, dataType, Shape(batch, nodes, (channels * WIDTH).toLong())) }
        normalizations.forEach { it.initialize(manager, dataType, Shape(batch, nodes, WIDTH.toLong())) }
        output.initialize(manager, dataType, Shape(batch, WIDTH.toLong()))
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val batch = inputs[0].shape[0]
        val nodes = inputs[0].shape[1]
        val adjacency = inputs[1]
        var state = embedding.forward(store, NDList(inputs[0]), training).head()
        for (i in messageLayers.indices) {
            val messages = adjacency.matMul(state).reshape(batch, nodes, (channels * WIDTH).toLong())
            val update = messageLayers[i].forward(store, NDList(messages), training).head()
            state = normalizations[i].forward(store, NDList(state.add(Activation.gelu(update))), training).head()
        }
        val center = BertMaskedLanguageModelBlock.gatherFromIndices(state, inputs[2])
        return output.forward(store, NDList(center), training)
    }

    override fun getOutputShapes(inputShapes: Array<out Shape>): Array<Shape> = arrayOf(Shape(inputShapes[0][0], vocabularySize.toLong()))
}

private data class SubgraphExample(
    val graph: Subgraph,
    val label: String,
)

private class SubgraphInputs(
    val words: List<String>,
    private val relations: Map<String, Int>,
) {
    val channels = (2 * relations.size).coerceAtLeast(1)
    val ids = words.withIndex().associate { it.value to it.index }
    val candidates = NodeKind.entries.associateWith { kind -> words.indices.filter { words[it].startsWith("$kind:") } }

    fun batch(
        manager: NDManager,
        graphs: List<Subgraph>,
    ): NDList {
        val nodes = graphs.maxOf { it.tokens.size }
        val values = LongArray(graphs.size * nodes)
        val adjacency = FloatArray(graphs.size * nodes * channels * nodes)
        val degrees = IntArray(graphs.size * nodes * channels)
        for ((index, graph) in graphs.withIndex()) {
            for ((i, token) in graph.tokens.withIndex()) {
                values[index * nodes + i] = (ids[token] ?: ids.getValue("[UNK:${token.substringBefore(':')}]")).toLong()
            }
            for ((from, relation, to) in graph.edges) {
                val channel = relations[relation]?.times(2) ?: continue
                val rowFrom = (index * nodes + from) * channels + channel
                val rowTo = (index * nodes + to) * channels + channel + 1
                adjacency[rowFrom * nodes + to] = 1f
                adjacency[rowTo * nodes + from] = 1f
                degrees[rowFrom]++
                degrees[rowTo]++
            }
        }
        for (row in degrees.indices) {
            val degree = degrees[row]
            if (degree > 1) {
                for (column in 0 until nodes) {
                    val i = row * nodes + column
                    adjacency[i] = adjacency[i] / degree
                }
            }
        }
        return NDList(
            manager.create(values, Shape(graphs.size.toLong(), nodes.toLong())),
            manager.create(adjacency, Shape(graphs.size.toLong(), (nodes * channels).toLong(), nodes.toLong())),
            manager.zeros(Shape(graphs.size.toLong(), 1), DataType.INT64),
        )
    }
}

internal fun runSubgraphExperiment(
    root: Path,
    manifest: Path,
    corpus: Path,
    output: Path,
    hops: Int,
    firstSeed: Long,
    runs: Int,
) {
    require(hops in 1..2 && runs > 0) { "Expected 1 or 2 hops and a positive number of runs" }
    val rows = Files.readAllLines(manifest).drop(1).map { it.split('\t') }
    require(rows.isNotEmpty() && rows.all { it.size == 7 && it[3] in setOf("train", "evaluation") })
    val trainRows = rows.filter { it[3] == "train" }
    val testRows = rows.filter { it[3] == "evaluation" }
    require(trainRows.isNotEmpty() && testRows.isNotEmpty())
    for (field in listOf(0, 2, 5)) {
        require(
            trainRows
                .map { it[field] }
                .toSet()
                .intersect(testRows.map { it[field] }.toSet())
                .isEmpty(),
        ) {
            "Training and evaluation overlap in the manifest"
        }
    }
    val targets = readTargets(corpus.resolve("targets.tsv")).groupBy { it.graph }
    require(targets.keys == testRows.map { it[0] }.toSet()) { "Evaluation targets must match the evaluation manifest" }

    val words = sortedSetOf<String>()
    val relations = sortedSetOf<String>()
    val training = mutableListOf<SubgraphExample>()
    val evaluation = mutableListOf<Pair<Target, Subgraph>>()
    for (row in rows) {
        val file = root.resolve(row[4])
        require(sha256(file) == row[5]) { "Checksum mismatch: $file" }
        val graph = convertGraph(file)
        val neighborhood = Neighborhood(graph)
        if (row[3] == "train") {
            val nodes = graph.nodes.filter { it.kind != NodeKind.CONTEXT }
            require(nodes.isNotEmpty()) { "No training targets in $file" }
            val random = Random(42L xor row[0].hashCode().toLong())
            words.addAll(graph.nodes.map { it.token() })
            relations.addAll(graph.edges.map { it.relation })
            repeat(PATTERNS) {
                val masked = nodes.shuffled(random).take((nodes.size * 0.2).roundToInt().coerceAtLeast(1))
                val hidden = masked.map { it.id }.toSet()
                for (node in masked) training.add(SubgraphExample(neighborhood.extract(node.id, hidden, hops), node.token()))
            }
        } else {
            val graphTargets = targets.getValue(row[0])
            val nodes = graph.nodes.associateBy { it.id }
            val hidden = graphTargets.map { it.node }.toSet()
            for (target in graphTargets) {
                require(nodes[target.node]?.kind == target.kind) { "Evaluation target does not match the graph" }
                evaluation.add(target to neighborhood.extract(target.node, hidden, hops))
            }
        }
    }
    val special = listOf(PAD) + NodeKind.entries.flatMap { listOf("[MASK:$it]", "[UNK:$it]") }
    val features = SubgraphInputs(special + words, relations.withIndex().associate { it.value to it.index })
    Files.createDirectories(output)
    Files.write(output.resolve("vocabulary.txt"), features.words.map(::encode))
    println("Subgraphs: hops=$hops, training=${training.size}, evaluation=${evaluation.size}, relations=${relations.size}")
    Files.newBufferedWriter(output.resolve("results.tsv")).use { report ->
        report.appendLine("seed\ttrain_seconds\t$HITS_HEADER")
        repeat(runs) { offset ->
            val seed = firstSeed + offset
            val run = output.resolve("seed-$seed")
            Files.createDirectories(run)
            val duration = trainAndPredictSubgraphs(training, evaluation, features, hops, seed, run)
            for (hits in evaluate(corpus.resolve("truth.tsv"), run.resolve("predictions.tsv"), words)) {
                report.appendLine("$seed\t$duration\t${hits.row()}")
            }
            report.flush()
        }
    }
}

private fun trainAndPredictSubgraphs(
    training: List<SubgraphExample>,
    evaluation: List<Pair<Target, Subgraph>>,
    features: SubgraphInputs,
    hops: Int,
    seed: Long,
    output: Path,
): Double {
    val device = computeDevice()
    Engine.getEngine(ENGINE).setRandomSeed(seed.toInt())
    val random = Random(seed)
    val loss = Loss.softmaxCrossEntropyLoss()
    val config =
        DefaultTrainingConfig(loss)
            .optDevices(arrayOf(device))
            .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.001f)).build())
    Model.newInstance("subgraph", device, ENGINE).use { model ->
        model.block = SubgraphEncoder(features.words.size, features.channels, hops)
        model.newTrainer(config).use { trainer ->
            val nodes = MAX_SUBGRAPH_NODES.toLong()
            trainer
                .initialize(Shape(BATCH.toLong(), nodes), Shape(BATCH.toLong(), nodes * features.channels, nodes), Shape(BATCH.toLong(), 1))
            val elapsed =
                measureTime {
                    Files.newBufferedWriter(output.resolve("loss.tsv")).use { log ->
                        log.appendLine("epoch\tmean_loss")
                        repeat(EPOCHS) { epoch ->
                            var total = 0.0
                            for (batch in training.shuffled(random).chunked(BATCH)) {
                                trainer.manager.newSubManager().use { manager ->
                                    val inputs = features.batch(manager, batch.map { it.graph })
                                    val labels =
                                        NDList(manager.create(batch.map { features.ids.getValue(it.label).toLong() }.toLongArray()))
                                    trainer.newGradientCollector().use { gradients ->
                                        val value = loss.evaluate(labels, trainer.forward(inputs))
                                        total += value.getFloat() * batch.size
                                        gradients.backward(value)
                                    }
                                    trainer.step()
                                }
                            }
                            val row = "${epoch + 1}\t${total / training.size}"
                            log.appendLine(row)
                            log.flush()
                            println("$seed\t$row")
                        }
                    }
                    model.save(output, "subgraph")
                }
            Files.newBufferedWriter(output.resolve("predictions.tsv")).use { writer ->
                for (batch in evaluation.chunked(BATCH)) {
                    trainer.manager.newSubManager().use { manager ->
                        val logits = trainer.evaluate(features.batch(manager, batch.map { it.second })).head().toFloatArray()
                        for ((i, row) in batch.withIndex()) {
                            val target = row.first
                            val prediction = features.candidates.getValue(target.kind).maxByOrNull { logits[i * features.words.size + it] }
                            writer
                                .appendLine("${target.graph}\t${target.node}\t${prediction?.let { encode(features.words[it]) }.orEmpty()}")
                        }
                    }
                }
            }
            return elapsed.inWholeMilliseconds / 1000.0
        }
    }
}
