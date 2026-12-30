package eventprediction

import java.nio.file.Path

fun main(args: Array<String>) {
    try {
        when (args.firstOrNull()) {
            "split" -> {
                require(args.size in 3..6) { SPLIT_USAGE }
                val root = Path.of(args[1])
                val output = Path.of(args[2])
                val seed = args.getOrNull(3)?.toLong() ?: 42L
                val trainSize = args.getOrNull(4)?.toInt() ?: 100
                val evaluationSize = args.getOrNull(5)?.toInt() ?: 20
                val rows = createSplit(root, seed, trainSize, evaluationSize)
                writeSplit(output, rows)
                rows.groupingBy { "${it.split}\t${it.category}" }.eachCount().toSortedMap().forEach { (key, count) ->
                    println("$key\t$count")
                }
            }

            "convert" -> {
                require(args.size == 3) { "Usage: convert INPUT.ttl OUTPUT.tsv" }
                val graph = convertGraph(Path.of(args[1]))
                require(graph.nodes.isNotEmpty()) { "No events found in ${args[1]}" }
                writeGraph(Path.of(args[2]), graph)
                println("${graph.nodes.size} nodes, ${graph.edges.size} edges")
            }

            "prepare" -> {
                require(args.size in 4..9) {
                    "Usage: prepare DATASET_ROOT SPLIT.tsv OUTPUT_DIR [SEED [DEPTH [WALKS [MASK_FRACTION [MASK_STRATEGY]]]]]"
                }
                prepareCorpus(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    Path.of(args[3]),
                    args.getOrNull(4)?.toLong() ?: 42L,
                    args.getOrNull(5)?.toInt() ?: 4,
                    args.getOrNull(6)?.toInt() ?: 100,
                    TrainingMask(
                        args.getOrNull(7)?.toDouble() ?: 0.2,
                        args.getOrNull(8)?.let { MaskStrategy.valueOf(it.uppercase()) } ?: MaskStrategy.POSITION,
                    ),
                )
            }

            "prepare-groups" -> {
                require(args.size in 4..7) { "Usage: prepare-groups DATASET_ROOT SPLIT.tsv GROUPS.tsv [SEED [DEPTH [WALKS]]]" }
                prepareGroupedTraining(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    Path.of(args[3]),
                    args.getOrNull(4)?.toLong() ?: 42L,
                    args.getOrNull(5)?.toInt() ?: 4,
                    args.getOrNull(6)?.toInt() ?: 100,
                )
            }

            "train-groups" -> {
                require(args.size in 5..6) { "Usage: train-groups GROUPS.tsv CHECKPOINT_DIR OBJECTIVE SETTINGS.properties [SEED]" }
                val settings = BertSettings.read(Path.of(args[4]))
                trainGroupedBert(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    settings.copy(seed = args.getOrNull(5)?.toLong() ?: settings.seed),
                    GroupObjective.parse(args[3]),
                )
            }

            "train" -> {
                require(args.size in 3..5) { "Usage: train TRAIN.tsv CHECKPOINT_DIR [SETTINGS.properties [SNAPSHOT_EPOCHS]]" }
                val settings = args.getOrNull(3)?.let { BertSettings.read(Path.of(it)) } ?: BertSettings()
                val snapshots =
                    args
                        .getOrNull(4)
                        ?.split(',')
                        ?.map(String::toInt)
                        ?.toSet()
                        .orEmpty()
                trainBert(Path.of(args[1]), Path.of(args[2]), settings, snapshots)
            }

            "fill" -> {
                require(args.size >= 3) { "Usage: fill CHECKPOINT_DIR TOKENS... (include [MASK])" }
                val tokens = listOf(CLS) + args.drop(2) + SEP
                BertPredictor(Path.of(args[1])).use { predictor ->
                    for (scores in predictor.logits(tokens, tokens.indices.filter { tokens[it] == MASK })) {
                        println(predictor.words[scores.indices.maxBy { scores[it] }])
                    }
                }
            }

            "predict" -> {
                require(args.size in 4..5) { "Usage: predict CHECKPOINT_DIR CORPUS_DIR PREDICTIONS.tsv [independent|paper]" }
                predictBert(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]), PredictionMode.parse(args.getOrNull(4)))
            }

            "subgraph-experiment" -> {
                require(args.size in 5..8) {
                    "Usage: subgraph-experiment DATASET_ROOT SPLIT.tsv CORPUS_DIR OUTPUT_DIR [HOPS [SEED [RUNS]]]"
                }
                runSubgraphExperiment(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    Path.of(args[3]),
                    Path.of(args[4]),
                    args.getOrNull(5)?.toInt() ?: 2,
                    args.getOrNull(6)?.toLong() ?: 42L,
                    args.getOrNull(7)?.toInt() ?: 5,
                )
            }

            "ettin-score" -> {
                require(args.size in 5..6) { "Usage: ettin-score CHECKPOINT_DIR CORPUS_DIR ETTIN_DIR SCORES.tsv [SCHEMA.ttl]" }
                scoreEttinCandidates(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    Path.of(args[3]),
                    Path.of(args[4]),
                    args.getOrNull(5)?.let { Path.of(it) },
                )
            }

            "ettin-select" -> {
                require(args.size == 5 && args[4] in setOf("fixed", "expanded")) {
                    "Usage: ettin-select SCORES.tsv PREDICTIONS.tsv WEIGHT fixed|expanded"
                }
                selectEttinPrediction(Path.of(args[1]), Path.of(args[2]), args[3].toDouble(), args[4] == "expanded")
            }

            "evaluate" -> {
                require(args.size in 3..4) { "Usage: evaluate TRUTH.tsv PREDICTIONS.tsv [VOCABULARY.txt]" }
                val vocabulary =
                    args.getOrNull(3)?.let {
                        java.nio.file.Files
                            .readAllLines(Path.of(it))
                            .map(::decode)
                            .toSet()
                    }
                println(HITS_HEADER)
                evaluate(Path.of(args[1]), Path.of(args[2]), vocabulary).forEach { println(it.row()) }
            }

            "experiment" -> {
                require(args.size in 3..6) { "Usage: experiment CORPUS_DIR OUTPUT_DIR [SETTINGS.properties [RUNS [independent|paper]]]" }
                val settings = args.getOrNull(3)?.let { BertSettings.read(Path.of(it)) } ?: BertSettings()
                runExperiment(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    settings,
                    args.getOrNull(4)?.toInt() ?: 5,
                    PredictionMode.parse(args.getOrNull(5)),
                )
            }

            "transe", "complex" -> {
                val command = args[0]
                require(args.size in 3..7) { "Usage: $command CORPUS_DIR OUTPUT_DIR [SETTINGS.properties [SEED [RUNS [WALKS]]]]" }
                val settings = args.getOrNull(3)?.let { EmbeddingSettings.read(Path.of(it)) } ?: EmbeddingSettings()
                val method = if (command == "transe") "TransE" else "ComplEx"
                runBaselines(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    args.getOrNull(4)?.toLong() ?: 42L,
                    args.getOrNull(5)?.toInt() ?: 5,
                    settings,
                    method,
                    maxWalks = args.getOrNull(6)?.toInt() ?: 1,
                )
            }

            "cbow", "skip-gram" -> {
                val command = args[0]
                require(args.size in 3..7) { "Usage: $command CORPUS_DIR OUTPUT_DIR [SETTINGS.properties [SEED [RUNS [WALKS]]]]" }
                val settings = args.getOrNull(3)?.let { WalkEmbeddingSettings.read(Path.of(it)) } ?: WalkEmbeddingSettings()
                runBaselines(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    args.getOrNull(4)?.toLong() ?: 42L,
                    args.getOrNull(5)?.toInt() ?: 5,
                    embeddingMethod = if (command == "cbow") "CBOW" else "Skip-gram",
                    walkEmbeddingSettings = settings,
                    maxWalks = args.getOrNull(6)?.toInt() ?: 1,
                )
            }

            "baselines" -> {
                require(args.size in 3..6) { "Usage: baselines CORPUS_DIR OUTPUT_DIR [SEED [RUNS [WALKS]]]" }
                runBaselines(
                    Path.of(args[1]),
                    Path.of(args[2]),
                    args.getOrNull(3)?.toLong() ?: 42L,
                    args.getOrNull(4)?.toInt() ?: 5,
                    maxWalks = args.getOrNull(5)?.toInt() ?: 1,
                )
            }

            else -> {
                error(SPLIT_USAGE)
            }
        }
    } catch (exception: Exception) {
        System.err.println(exception.message)
        kotlin.system.exitProcess(1)
    }
}

private const val SPLIT_USAGE = "Usage: split DATASET_ROOT OUTPUT.tsv [SEED [TRAIN_SIZE [EVALUATION_SIZE]]]"
