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
