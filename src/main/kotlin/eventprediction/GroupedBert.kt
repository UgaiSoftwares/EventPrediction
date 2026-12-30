package eventprediction

import ai.djl.engine.Engine
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import java.nio.file.Files
import java.nio.file.Path
import kotlin.random.Random

private const val MAX_GROUP_WALKS = 5

internal enum class GroupObjective {
    WALK_MEAN,
    PROBABILITY_MEAN,
    ;

    companion object {
        fun parse(value: String): GroupObjective =
            when (value) {
                "walk-mean" -> WALK_MEAN
                "probability-mean" -> PROBABILITY_MEAN
                else -> error("Objective must be walk-mean or probability-mean")
            }
    }
}

internal data class MaskedView(
    val tokens: List<String>,
    val position: Int,
)

private data class TrainingGroup(
    val label: String,
    val views: List<MaskedView>,
)

internal fun maskTarget(
    walk: Walk,
    node: String,
): MaskedView {
    val position = walk.ids.indexOf(node)
    require(position >= 0)
    return MaskedView(
        listOf(CLS) + walk.tokens.mapIndexed { index, token -> if (walk.ids[index] == node) MASK else token } + SEP,
        position + 1,
    )
}

internal fun prepareGroupedTraining(
    root: Path,
    manifest: Path,
    output: Path,
    seed: Long,
    depth: Int,
    count: Int,
) {
    val rows = Files.readAllLines(manifest).drop(1).map { it.split('\t') }
    require(rows.isNotEmpty() && rows.all { it.size == 7 && it[3] in setOf("train", "evaluation") })
    val train = rows.filter { it[3] == "train" }
    require(train.isNotEmpty() && count > 0)
    Files.newBufferedWriter(output).use { writer ->
        for (row in train) {
            val file = root.resolve(row[4])
            require(sha256(file) == row[5]) { "Checksum mismatch: $file" }
            val graph = convertGraph(file)
            val graphSeed = seed xor row[0].hashCode().toLong()
            val sampled = walks(graph, graphSeed, depth, count).distinct()
            val random = Random(graphSeed)
            val targets =
                graph.nodes
                    .filter { it.kind != NodeKind.CONTEXT }
                    .mapNotNull { node ->
                        val views = sampled.filter { node.id in it.ids }.map { maskTarget(it, node.id) }.distinct()
                        views.takeIf { it.isNotEmpty() }?.let { TrainingGroup(node.token(), it) }
                    }.shuffled(random)
            require(targets.isNotEmpty()) { "No grouped training targets found in $file" }
            repeat(count) { index ->
                val target = targets[index % targets.size]
                val views = target.views.shuffled(random).take(MAX_GROUP_WALKS)
                val fields = views.map { view -> "${view.position}:${view.tokens.joinToString(",", transform = ::encode)}" }
                writer.appendLine((listOf(encode(target.label)) + fields).joinToString("\t"))
            }
        }
    }
}

internal fun groupLoss(
    logProbabilities: NDArray,
    weights: NDArray,
    objective: GroupObjective,
): NDArray =
    when (objective) {
        GroupObjective.WALK_MEAN -> {
            weights.matMul(logProbabilities).mean().neg()
        }

        GroupObjective.PROBABILITY_MEAN -> {
            weights
                .matMul(logProbabilities.exp())
                .maximum(1e-30)
                .log()
                .mean()
                .neg()
        }
    }

internal fun trainGroupedBert(
    corpus: Path,
    checkpoint: Path,
    settings: BertSettings,
    objective: GroupObjective,
) {
    require(settings.batch >= MAX_GROUP_WALKS) { "Grouped training needs a batch of at least $MAX_GROUP_WALKS Walks" }
    val groups =
        Files.newBufferedReader(corpus).useLines { lines ->
            lines
                .map { line ->
                    val fields = line.split('\t')
                    require(fields.size in 2..(1 + MAX_GROUP_WALKS))
                    val label = decode(fields.first())
                    require(label.startsWith("ACTION:") || label.startsWith("OBJECT:"))
                    val views =
                        fields.drop(1).map { field ->
                            val (position, encoded) = field.split(':', limit = 2)
                            val tokens = encoded.split(',').map(::decode)
                            val index = position.toInt()
                            require(tokens.size <= settings.length && tokens.getOrNull(index) == MASK) { "Invalid grouped Walk input" }
                            MaskedView(tokens, index)
                        }
                    TrainingGroup(label, views)
                }.toList()
        }
    require(groups.isNotEmpty()) { "No grouped training examples" }
    val special = listOf(PAD, UNK, MASK, CLS, SEP)
    val vocabulary = sortedSetOf<String>()
    for (group in groups) {
        vocabulary.add(group.label)
        for (view in group.views) vocabulary.addAll(view.tokens)
    }
    vocabulary.removeAll(special.toSet())
    val words = special + vocabulary
    val ids = words.withIndex().associate { it.value to it.index }
    val kindMasks =
        listOf("ACTION", "OBJECT").associateWith { kind ->
            FloatArray(words.size) { if (words[it].startsWith("$kind:")) 0f else -1e9f }
        }
    val groupsPerBatch = settings.batch / MAX_GROUP_WALKS
    val device = computeDevice()
    println("Grouped BERT training device: $device, groups=${groups.size}, views=${groups.sumOf { it.views.size }}, objective=$objective")
    Engine.getEngine(ENGINE).setRandomSeed(settings.seed.toInt())
    val random = Random(settings.seed)
    val earlyStop = settings.earlyStop()
    val config =
        DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
            .optDevices(arrayOf(device))
            .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(settings.learningRate)).build())
    Files.createDirectories(checkpoint)
    openModel(settings, words.size, device).use { model ->
        model.newTrainer(config).use { trainer ->
            val shape = Shape(settings.batch.toLong(), settings.length.toLong())
            trainer.initialize(shape, shape, shape, Shape(settings.batch.toLong(), 1))
            Files.newBufferedWriter(checkpoint.resolve("loss.tsv")).use { log ->
                log.appendLine("epoch\tmean_group_loss")
                for (epoch in 1..settings.epochs) {
                    var total = 0.0
                    for (batch in groups.shuffled(random).chunked(groupsPerBatch)) {
                        val views = batch.flatMap { it.views }
                        val rowCount = views.size
                        val labels = LongArray(rowCount)
                        val masks = FloatArray(rowCount * words.size)
                        val weights = FloatArray(batch.size * rowCount)
                        var row = 0
                        for ((groupIndex, group) in batch.withIndex()) {
                            val mask = kindMasks.getValue(group.label.substringBefore(':'))
                            for (view in group.views) {
                                labels[row] = ids.getValue(group.label).toLong()
                                mask.copyInto(masks, row * words.size)
                                weights[groupIndex * rowCount + row] = 1f / group.views.size
                                row++
                            }
                        }
                        trainer.manager.newSubManager().use { manager ->
                            val inputs =
                                encodeBatch(
                                    manager,
                                    views.map { it.tokens },
                                    views.map { it.position.toLong() }.toLongArray(),
                                    ids,
                                    settings.length,
                                )
                            val bias = manager.create(masks, Shape(rowCount.toLong(), words.size.toLong()))
                            val indices = manager.create(labels, Shape(rowCount.toLong(), 1))
                            val groupWeights = manager.create(weights, Shape(batch.size.toLong(), rowCount.toLong()))
                            trainer.newGradientCollector().use { gradients ->
                                val predicted =
                                    trainer
                                        .forward(inputs)
                                        .head()
                                        .add(bias)
                                        .logSoftmax(1)
                                        .gather(indices, 1)
                                val value = groupLoss(predicted, groupWeights, objective)
                                total += value.getFloat() * batch.size
                                gradients.backward(value)
                            }
                            trainer.step()
                        }
                    }
                    val meanLoss = total / groups.size
                    val message = "$epoch\t$meanLoss"
                    println(message)
                    log.appendLine(message)
                    log.flush()
                    val stop =
                        earlyStop?.update(epoch, meanLoss) {
                            saveCheckpoint(model, checkpoint, words, settings.copy(epochs = epoch))
                        } == true
                    if (stop) break
                }
            }
            if (earlyStop == null) saveCheckpoint(model, checkpoint, words, settings)
        }
    }
    Files.writeString(checkpoint.resolve("group-objective.txt"), objective.name + "\n")
}
