package eventprediction

import ai.djl.engine.Engine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeNotNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.nio.file.Files

class PyTorchRuntimeTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun trainsAndReloadsBertWithRequestedRuntime() {
        val version = System.getenv("EVENT_PREDICTION_TEST_PYTORCH_VERSION")
        assumeNotNull(version)
        assertEquals(version, Engine.getEngine(ENGINE).version.substringBefore('+'))

        val corpus = temporaryFolder.newFile("train.tsv").toPath()
        val tokens = listOf("ACTION:walk", MASK, "REL:object")
        Files.writeString(corpus, "${tokens.joinToString(",") { encode(it) }}\t1:${encode("OBJECT:chair")}\n")
        val checkpoint = temporaryFolder.newFolder("checkpoint").toPath()
        trainBert(corpus, checkpoint, BertSettings(length = 8, width = 16, heads = 2, layers = 1, batch = 1, epochs = 1))

        BertPredictor(checkpoint).use { predictor ->
            val scores = predictor.logits(listOf(CLS) + tokens + SEP, listOf(2)).single()
            assertEquals(predictor.words.size, scores.size)
            assertTrue(scores.all { it.isFinite() })
        }
    }
}
