package eventprediction

import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat
import kotlin.io.path.name
import kotlin.random.Random

internal data class DatasetRow(
    val id: String,
    val category: String,
    val group: String,
    val split: String,
    val path: String,
    val sha256: String,
    val seed: Long,
)

private val graphName = Regex("(.+)_scene(\\d+)\\.ttl")

internal fun createSplit(
    root: Path,
    seed: Long,
    trainSize: Int,
    evaluationSize: Int,
): List<DatasetRow> {
    require(trainSize > 0 && evaluationSize > 0) { "Split sizes must be positive" }
    require(Files.isDirectory(root.resolve("Program"))) { "Dataset root must contain Program and RDF directories" }

    val categories = mutableMapOf<String, MutableSet<String>>()
    Files.walk(root.resolve("Program")).use { paths ->
        paths.filter { Files.isRegularFile(it) && it.name.endsWith(".txt") }.forEach { file ->
            val relative = root.relativize(file)
            if (relative.nameCount == 5 && relative.getName(2).name == "program") {
                val id = "${file.name.removeSuffix(".txt")}_${relative.getName(3).name}"
                categories.getOrPut(id) { mutableSetOf() }.add(relative.getName(1).name)
            }
        }
    }

    val graphs =
        Files.list(root.resolve("RDF")).use { files ->
            files
                .filter { Files.isRegularFile(it) && graphName.matches(it.name) }
                .sorted()
                .map { file ->
                    val id = file.name.removeSuffix(".ttl")
                    val group = graphName.matchEntire(file.name)!!.groupValues[1].trimEnd { it.isDigit() }
                    val category =
                        categories[id]
                            .orEmpty()
                            .sorted()
                            .joinToString("+")
                            .ifEmpty { "Unknown" }
                    DatasetRow(id, category, group, "", "RDF/${file.name}", sha256(file), seed)
                }.toList()
        }
    val random = Random(seed)
    val evaluation = balancedSample(graphs, evaluationSize, random)
    val heldGroups = evaluation.map { it.group }.toSet()
    val heldChecksums = evaluation.map { it.sha256 }.toSet()
    val train = balancedSample(graphs.filter { it.group !in heldGroups && it.sha256 !in heldChecksums }, trainSize, random)
    return train.map { it.copy(split = "train") } + evaluation.map { it.copy(split = "evaluation") }
}

private fun balancedSample(
    rows: List<DatasetRow>,
    count: Int,
    random: Random,
): List<DatasetRow> {
    require(rows.size >= count) { "Requested $count graphs but only ${rows.size} are available" }
    val queues =
        rows
            .groupBy { it.category }
            .toSortedMap()
            .values
            .map { ArrayDeque(it.shuffled(random)) }
            .shuffled(random)
    val selected = mutableListOf<DatasetRow>()
    while (selected.size < count) {
        for (queue in queues) {
            queue.removeFirstOrNull()?.let { selected.add(it) }
            if (selected.size == count) break
        }
    }
    return selected
}

internal fun sha256(file: Path): String {
    val digest = MessageDigest.getInstance("SHA-256")
    Files.newInputStream(file).use { stream ->
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val count = stream.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    return HexFormat.of().formatHex(digest.digest())
}

internal fun writeSplit(
    output: Path,
    rows: List<DatasetRow>,
) {
    Files.newBufferedWriter(output).use { writer ->
        writer.appendLine("id\tcategory\tgroup\tsplit\tpath\tsha256\tseed")
        for (row in rows) {
            writer.appendLine(listOf(row.id, row.category, row.group, row.split, row.path, row.sha256, row.seed).joinToString("\t"))
        }
    }
}
