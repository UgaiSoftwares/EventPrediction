package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class EttinRankerTest {
    @get:Rule
    val temporary = TemporaryFolder()

    @Test
    fun fixedCandidatesExcludeSchemaAndZeroWeightPreservesBertRanking() {
        val scores =
            temporary.newFile().apply {
                writeText(
                    "graph\tnode\tlabel\tbert_log_score\tettin_log_score\tsource\n" +
                        "g\tn1\twalk\t-0.5\t-4.0\tbert\n" +
                        "g\tn1\trun\t-1.0\t-1.0\tbert\n" +
                        "g\tn1\tturn\t-2.0\t0.0\tschema\n" +
                        "g\tn2\t\t\t\t\n",
                )
            }
        val output = temporary.newFile().toPath()
        selectEttinPrediction(scores.toPath(), output, 0.0, expanded = false)
        assertEquals(listOf("g\tn1\twalk", "g\tn2\t"), output.toFile().readLines())

        selectEttinPrediction(scores.toPath(), output, 2.0, expanded = false)
        assertEquals(listOf("g\tn1\trun", "g\tn2\t"), output.toFile().readLines())

        selectEttinPrediction(scores.toPath(), output, 2.0, expanded = true)
        assertEquals(listOf("g\tn1\tturn", "g\tn2\t"), output.toFile().readLines())
    }
}
