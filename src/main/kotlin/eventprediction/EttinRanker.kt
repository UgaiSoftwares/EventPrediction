package eventprediction

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.apache.jena.rdf.model.Resource
import org.apache.jena.riot.RDFDataMgr
import org.apache.jena.vocabulary.RDF
import org.apache.jena.vocabulary.RDFS
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.exp
import kotlin.math.ln

private const val VH = "http://kgrc4si.home.kg/virtualhome2kg/ontology/"
private const val UNKNOWN_PRIOR = 0.5
private const val SHORTLIST_SIZE = 10

private fun plainLabel(token: String): String =
    token
        .substringAfter(':')
        .replace(Regex("([a-z])([A-Z])"), "$1 $2")
        .replace(Regex("[_+/-]+"), " ")
        .lowercase()

private fun describeWalks(
    walks: List<Walk>,
    target: Target,
): String {
    val facts = linkedSetOf<String>()
    for (walk in walks) {
        for (i in 0 until walk.tokens.size - 2 step 2) {
            val relation = walk.tokens[i + 1].removePrefix("REL:")
            val left = walk.tokens[i]
            val right = walk.tokens[i + 2]
            if ((left == MASK && walk.ids[i] != target.node) || (right == MASK && walk.ids[i + 2] != target.node)) continue
            if (left == MASK && right == MASK) continue
            val from = if (relation.startsWith("^")) right else left
            val to = if (relation.startsWith("^")) left else right

            fun name(token: String): String = if (token == MASK) "the missing ${target.kind.name.lowercase()}" else plainLabel(token)
            val text =
                when (relation.removePrefix("^")) {
                    "nextEvent" -> "${name(from)} is followed by ${name(to)}."
                    "mainObject", "object", "subObject" -> "${name(from)} involves ${name(to)}."
                    "mainObjectAfter", "objectAfter", "subObjectAfter" -> "${name(to)} is present after ${name(from)}."
                    else -> continue
                }
            facts.add(text)
        }
    }
    return facts.take(10).joinToString(" ")
}

private class EttinRanker(
    directory: Path,
) : AutoCloseable {
    private val tokenizer = HuggingFaceTokenizer.newInstance(directory.resolve("tokenizer.json"))
    private val environment = OrtEnvironment.getEnvironment()
    private val session =
        try {
            OrtSession.SessionOptions().use { options ->
                options.setIntraOpNumThreads(2)
                options.setInterOpNumThreads(1)
                environment.createSession(directory.resolve("model.onnx").toString(), options)
            }
        } catch (exception: Exception) {
            tokenizer.close()
            throw exception
        }
    private val mask = tokenizer.encode("[MASK]", false, false).ids.single()
    private val specials = tokenizer.encode("").ids
    private val suffix = tokenizer.encode(".", false, false).ids
    private val tokenCache = mutableMapOf<String, LongArray>()

    fun score(
        context: String,
        kind: NodeKind,
        candidates: Collection<String>,
    ): Map<String, Double> {
        val answer = if (kind == NodeKind.ACTION) "The person needs to" else "The missing object is the"
        val prefix = tokenizer.encode(listOf(context, answer).filter { it.isNotBlank() }.joinToString(" "), false, false).ids
        val pieces =
            candidates.associateWith { label ->
                tokenCache.getOrPut(label) { tokenizer.encode(" " + plainLabel(label), false, false).ids }
            }
        val result = mutableMapOf<String, Double>()
        for ((length, labels) in pieces.entries.groupBy { it.value.size }) {
            require(length > 0)
            // Each phrase of the same length shares one masked encoder input.
            val input = longArrayOf(specials.first()) + prefix + LongArray(length) { mask } + suffix + specials.last()
            val logProbabilities = maskLogProbabilities(input, prefix.size + 1, length)
            for ((label, tokens) in labels) {
                result[label] = tokens.indices.sumOf { index -> logProbabilities[index][tokens[index].toInt()] } / length
            }
        }
        return result
    }

    private fun maskLogProbabilities(
        ids: LongArray,
        start: Int,
        length: Int,
    ): List<DoubleArray> {
        OnnxTensor.createTensor(environment, arrayOf(ids)).use { input ->
            OnnxTensor.createTensor(environment, arrayOf(LongArray(ids.size) { 1 })).use { attention ->
                session.run(mapOf("input_ids" to input, "attention_mask" to attention)).use { result ->
                    val output = result[0] as OnnxTensor
                    val vocabulary =
                        output.info.shape
                            .last()
                            .toInt()
                    val buffer = output.floatBuffer
                    return List(length) { offset ->
                        val row = (start + offset) * vocabulary
                        val scores = DoubleArray(vocabulary) { buffer[row + it].toDouble() }
                        val maximum = scores.max()
                        val logZ = maximum + ln(scores.sumOf { exp(it - maximum) })
                        DoubleArray(vocabulary) { scores[it] - logZ }
                    }
                }
            }
        }
    }

    override fun close() {
        try {
            session.close()
        } finally {
            tokenizer.close()
        }
    }
}

private fun schemaLabels(path: Path?): Set<String> {
    if (path == null) return emptySet()
    return RDFDataMgr.loadModel(path.toUri().toString()).let { model ->
        try {
            val actions = model.listResourcesWithProperty(RDF.type, model.createResource(VH + "Action")).toList()
            val root = model.createResource(VH + "Object")
            val objects = linkedSetOf<Resource>()
            val queue = ArrayDeque(listOf(root))
            while (queue.isNotEmpty()) {
                for (child in model.listResourcesWithProperty(RDFS.subClassOf, queue.removeFirst()).toList()) {
                    if (child.isURIResource && child != root && objects.add(child)) queue.addLast(child)
                }
            }
            actions.filter { it.isURIResource }.map { "ACTION:${it.localName}" }.toSet() +
                objects.map { resource ->
                    val label = resource.getProperty(RDFS.label)?.takeIf { it.`object`.isLiteral }?.string ?: resource.localName.lowercase()
                    "OBJECT:$label"
                }
        } finally {
            model.close()
        }
    }
}

internal fun scoreEttinCandidates(
    checkpoint: Path,
    corpus: Path,
    model: Path,
    output: Path,
    schema: Path?,
) {
    val graphs = readEvaluationWalks(corpus.resolve("evaluation.tsv"))
    val targets = readTargets(corpus.resolve("targets.tsv"))
    val ontology = schemaLabels(schema)
    BertPredictor(checkpoint).use { predictor ->
        val candidates =
            NodeKind.entries.associateWith { kind -> predictor.words.indices.filter { predictor.words[it].startsWith("$kind:") } }
        val unseen = ontology - predictor.words.toSet()
        EttinRanker(model).use { ettin ->
            Files.newBufferedWriter(output).use { writer ->
                writer.appendLine("graph\tnode\tlabel\tbert_log_score\tettin_log_score\tsource")
                for (target in targets) {
                    val walks =
                        graphs[target.graph]
                            .orEmpty()
                            .filter { target.node in it.ids }
                            .distinct()
                            .take(PredictionMode.INDEPENDENT.walks)
                    val indices = candidates.getValue(target.kind)
                    val bert =
                        if (walks.isEmpty() || indices.isEmpty()) {
                            emptyMap()
                        } else {
                            val totals =
                                candidateProbabilityTotals(walks.map { scoreWalks(predictor, listOf(it), target).single() }, indices)
                            totals.indices.sortedByDescending { totals[it] }.take(SHORTLIST_SIZE).associate { i ->
                                predictor.words[indices[i]] to ln((totals[i] / walks.size).coerceAtLeast(1e-30))
                            }
                        }
                    val expanded = unseen.filter { it.startsWith("${target.kind}:") }
                    if (bert.isEmpty() && expanded.isEmpty()) {
                        writer.appendLine("${target.graph}\t${target.node}\t\t\t\t")
                        continue
                    }
                    val semantic = ettin.score(describeWalks(walks, target), target.kind, bert.keys + expanded)
                    val fallback = (bert.values.minOrNull() ?: 0.0) + ln(UNKNOWN_PRIOR)
                    for ((label, score) in semantic) {
                        val source = if (label in bert) "bert" else "schema"
                        writer.appendLine("${target.graph}\t${target.node}\t${encode(label)}\t${bert[label] ?: fallback}\t$score\t$source")
                    }
                }
            }
        }
    }
}

internal fun selectEttinPrediction(
    scores: Path,
    predictions: Path,
    weight: Double,
    expanded: Boolean,
) {
    require(weight.isFinite() && weight >= 0.0) { "Ettin weight must be finite and nonnegative" }
    val selected = linkedMapOf<Pair<String, String>, Pair<Double, String>?>()
    Files.newBufferedReader(scores).useLines { lines ->
        for (line in lines.drop(1)) {
            val (graph, node, label, bert, ettin) = line.split('\t')
            val key = graph to node
            selected.putIfAbsent(key, null)
            if (label.isEmpty() || (!expanded && line.substringAfterLast('\t') != "bert")) continue
            val score = bert.toDouble() + weight * ettin.toDouble()
            if (score > (selected[key]?.first ?: Double.NEGATIVE_INFINITY)) selected[key] = score to label
        }
    }
    Files.newBufferedWriter(predictions).use { writer ->
        for ((key, winner) in selected) writer.appendLine("${key.first}\t${key.second}\t${winner?.second.orEmpty()}")
    }
}
