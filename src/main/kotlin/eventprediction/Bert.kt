package eventprediction

import ai.djl.Device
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
import ai.djl.nn.transformer.BertBlock
import ai.djl.nn.transformer.BertMaskedLanguageModelBlock
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList
import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties
import kotlin.random.Random

internal const val CLS = "[CLS]"
internal const val SEP = "[SEP]"
internal const val PAD = "[PAD]"
internal const val UNK = "[UNK]"

internal data class BertSettings(
    val length: Int = 32,
    val width: Int = 256,
    val heads: Int = 4,
    val layers: Int = 6,
    val batch: Int = 64,
    val epochs: Int = 8,
    val learningRate: Float = 0.0005f,
    val seed: Long = 42,
    val earlyStopPatience: Int = 0,
    val earlyStopMinDelta: Double = 0.0,
) {
    init {
        require(length >= 7 && width > 0 && heads > 0 && width % heads == 0 && layers > 0)
        require(batch > 0 && epochs > 0 && learningRate.isFinite() && learningRate > 0)
        require(earlyStopPatience >= 0 && earlyStopMinDelta.isFinite() && earlyStopMinDelta >= 0) {
            "EarlyStop patience and minimum delta must be nonnegative, and minimum delta must be finite"
        }
    }

    fun earlyStop(): LossEarlyStop? = if (earlyStopPatience == 0) null else LossEarlyStop(earlyStopPatience, earlyStopMinDelta)

    fun write(path: Path) {
        val earlyStopSettings =
            if (earlyStopPatience == 0 && earlyStopMinDelta == 0.0) {
                ""
            } else {
                "earlyStopPatience=$earlyStopPatience\nearlyStopMinDelta=$earlyStopMinDelta\n"
            }
        Files
            .writeString(
                path,
                "length=$length\nwidth=$width\nheads=$heads\nlayers=$layers\nbatch=$batch\nepochs=$epochs\nlearningRate=$learningRate\nseed=$seed\n$earlyStopSettings",
            )
    }

    companion object {
        fun read(path: Path): BertSettings {
            val values = Properties().apply { Files.newBufferedReader(path).use { load(it) } }
            val defaults = BertSettings()
            return BertSettings(
                values.getProperty("length")?.toInt() ?: defaults.length,
                values.getProperty("width")?.toInt() ?: defaults.width,
                values.getProperty("heads")?.toInt() ?: defaults.heads,
                values.getProperty("layers")?.toInt() ?: defaults.layers,
                values.getProperty("batch")?.toInt() ?: defaults.batch,
                values.getProperty("epochs")?.toInt() ?: defaults.epochs,
                values.getProperty("learningRate")?.toFloat() ?: defaults.learningRate,
                values.getProperty("seed")?.toLong() ?: defaults.seed,
                values.getProperty("earlyStopPatience")?.toInt() ?: defaults.earlyStopPatience,
                values.getProperty("earlyStopMinDelta")?.toDouble() ?: defaults.earlyStopMinDelta,
            )
        }
    }
}

private class MaskedBert(
    settings: BertSettings,
    private val vocabularySize: Int,
) : AbstractBlock() {
    private val encoder =
        addChildBlock(
            "encoder",
            BertBlock
                .builder()
                .setTokenDictionarySize(vocabularySize)
                .optEmbeddingSize(settings.width)
                .optAttentionHeadCount(settings.heads)
                .optTransformerBlockCount(settings.layers)
                .optHiddenSize(settings.width * 4)
                .optMaxSequenceLength(settings.length)
                .build(),
        )
    private val transform = addChildBlock("transform", Linear.builder().setUnits(settings.width.toLong()).build())
    private val normalize = addChildBlock("normalize", LayerNorm.builder().axis(1).build())
    private val output = addChildBlock("vocabulary", Linear.builder().setUnits(vocabularySize.toLong()).build())
    private val embeddingShape = Shape(-1, settings.width.toLong())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        encoder.initialize(manager, dataType, *inputShapes.take(3).toTypedArray())
        transform.initialize(manager, dataType, embeddingShape)
        normalize.initialize(manager, dataType, embeddingShape)
        output.initialize(manager, dataType, embeddingShape)
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val hidden = encoder.forward(store, NDList(inputs[0], inputs[1], inputs[2]), training)[0]
        val masked = BertMaskedLanguageModelBlock.gatherFromIndices(hidden, inputs[3])
        val projected = transform.forward(store, NDList(masked), training).head()
        val normalized = normalize.forward(store, NDList(Activation.gelu(projected)), training)
        return output.forward(store, normalized, training)
    }

    override fun getOutputShapes(inputShapes: Array<out Shape>): Array<Shape> =
        arrayOf(Shape(inputShapes[0][0] * inputShapes[3][1], vocabularySize.toLong()))
}

private data class Example(
    val tokens: List<String>,
    val position: Int,
    val label: String,
)

private fun vocabulary(examples: List<Example>): List<String> =
    listOf(PAD, UNK, MASK, CLS, SEP) + examples.flatMap { it.tokens + it.label }.toSortedSet().minus(setOf(PAD, UNK, MASK, CLS, SEP))

internal fun encodeBatch(
    manager: NDManager,
    sequences: List<List<String>>,
    positions: LongArray,
    vocabulary: Map<String, Int>,
    length: Int,
): NDList {
    val batch = sequences.size.toLong()
    val shape = Shape(batch, length.toLong())
    val ids = LongArray(sequences.size * length)
    val attention = LongArray(ids.size)
    for ((row, sequence) in sequences.withIndex()) {
        require(sequence.size <= length && positions[row] in 0L until sequence.size.toLong()) {
            "Invalid model input length or mask position"
        }
        sequence.forEachIndexed { i, token ->
            ids[row * length + i] = (vocabulary[token] ?: vocabulary.getValue(UNK)).toLong()
            attention[row * length + i] = 1
        }
    }
    return NDList(
        manager.create(ids, shape),
        manager.zeros(shape, DataType.INT64),
        manager.create(attention, shape),
        manager.create(positions, Shape(batch, 1)),
    )
}

internal fun openModel(
    settings: BertSettings,
    size: Int,
    device: Device,
): Model =
    Model.newInstance("bert", device, ENGINE).apply {
        block = MaskedBert(settings, size)
    }

internal fun trainBert(
    corpus: Path,
    checkpoint: Path,
    settings: BertSettings,
    snapshotEpochs: Set<Int> = emptySet(),
) {
    require(snapshotEpochs.all { it in 1..settings.epochs }) { "Snapshot epochs must be in 1..${settings.epochs}" }
    val examples =
        Files.readAllLines(corpus).flatMap { line ->
            val (encoded, labels) = line.split('\t')
            val tokens = listOf(CLS) + encoded.split(',').map(::decode) + SEP
            require(tokens.size <= settings.length) { "Walk input exceeds BERT length ${settings.length}" }
            labels.split(',').map { entry ->
                val (position, label) = entry.split(':', limit = 2)
                val index = position.toInt() + 1
                require(tokens[index] == MASK)
                Example(tokens, index, decode(label))
            }
        }
    require(examples.isNotEmpty()) { "No training examples" }
    val words = vocabulary(examples)
    val ids = words.withIndex().associate { it.value to it.index }
    val random = Random(settings.seed)
    val earlyStop = settings.earlyStop()
    Files.createDirectories(checkpoint)
    val device = computeDevice()
    println("BERT training device: $device")
    Engine.getEngine(ENGINE).setRandomSeed(settings.seed.toInt())
    val loss = Loss.softmaxCrossEntropyLoss()
    val config =
        DefaultTrainingConfig(loss)
            .optDevices(arrayOf(device))
            .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(settings.learningRate)).build())
    openModel(settings, words.size, device).use { model ->
        model.newTrainer(config).use { trainer ->
            val shape = Shape(settings.batch.toLong(), settings.length.toLong())
            trainer.initialize(shape, shape, shape, Shape(settings.batch.toLong(), 1))
            Files.newBufferedWriter(checkpoint.resolve("loss.tsv")).use { log ->
                log.appendLine("epoch\tmean_mask_loss")
                for (epoch in 1..settings.epochs) {
                    var total = 0.0
                    for (batch in examples.shuffled(random).chunked(settings.batch)) {
                        trainer.manager.newSubManager().use { manager ->
                            val inputs =
                                encodeBatch(
                                    manager,
                                    batch.map { it.tokens },
                                    batch.map { it.position.toLong() }.toLongArray(),
                                    ids,
                                    settings.length,
                                )
                            val labels = NDList(manager.create(batch.map { ids.getValue(it.label).toLong() }.toLongArray()))
                            trainer.newGradientCollector().use { gradients ->
                                val value = loss.evaluate(labels, trainer.forward(inputs))
                                total += value.getFloat() * batch.size
                                gradients.backward(value)
                            }
                            trainer.step()
                        }
                    }
                    val meanLoss = total / examples.size
                    val message = "$epoch\t$meanLoss"
                    println(message)
                    log.appendLine(message)
                    log.flush()
                    val stop =
                        earlyStop?.update(epoch, meanLoss) {
                            saveCheckpoint(model, checkpoint, words, settings.copy(epochs = epoch))
                        } == true
                    if (epoch in snapshotEpochs && (earlyStop == null || meanLoss.isFinite())) {
                        saveCheckpoint(model, checkpoint.resolve("epoch-$epoch"), words, settings.copy(epochs = epoch))
                    }
                    if (stop) break
                }
            }
            if (earlyStop == null) saveCheckpoint(model, checkpoint, words, settings)
        }
    }
}

internal fun saveCheckpoint(
    model: Model,
    checkpoint: Path,
    words: List<String>,
    settings: BertSettings,
) {
    Files.createDirectories(checkpoint)
    model.save(checkpoint, "bert")
    Files.write(checkpoint.resolve("vocabulary.txt"), words.map(::encode))
    settings.write(checkpoint.resolve("bert.properties"))
}

internal class BertPredictor(
    checkpoint: Path,
) : AutoCloseable {
    val settings = BertSettings.read(checkpoint.resolve("bert.properties"))
    val words: List<String> = Files.readAllLines(checkpoint.resolve("vocabulary.txt")).map(::decode)
    private val ids = words.withIndex().associate { it.value to it.index }
    private val model =
        openModel(settings, words.size, computeDevice()).also {
            try {
                it.load(checkpoint, "bert")
            } catch (exception: Exception) {
                it.close()
                throw exception
            }
        }

    fun logits(
        tokens: List<String>,
        positions: List<Int>,
    ): List<FloatArray> {
        require(positions.isNotEmpty())
        model.ndManager.newSubManager().use { manager ->
            val base = encodeBatch(manager, listOf(tokens), longArrayOf(positions.first().toLong()), ids, settings.length)
            val input =
                NDList(
                    base[0],
                    base[1],
                    base[2],
                    manager.create(positions.map(Int::toLong).toLongArray(), Shape(1, positions.size.toLong())),
                )
            val scores =
                model.block
                    .forward(ParameterStore(manager, false), input, false)
                    .head()
                    .toFloatArray()
            return positions.indices.map { scores.copyOfRange(it * words.size, (it + 1) * words.size) }
        }
    }

    override fun close() = model.close()
}
