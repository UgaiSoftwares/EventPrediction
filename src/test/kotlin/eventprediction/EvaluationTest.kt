package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class EvaluationTest {
    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun hitsAtOneIncludesMissingAndUnknownTargets() {
        val walk = encode("ACTION:walk")
        val chair = encode("OBJECT:chair")
        val radio = encode("OBJECT:radio")
        val truth = temp.newFile().apply { writeText("g\ta\tACTION\t$walk\ng\tb\tOBJECT\t$chair\ng\tc\tOBJECT\t$radio\n") }
        val predicted = temp.newFile().apply { writeText("g\ta\t$walk\ng\tb\t$radio\n") }

        assertEquals(
            listOf(Hits("all", 3, 1, 1, 1), Hits("ACTION", 1, 1, 0, 0), Hits("OBJECT", 2, 0, 1, 1)),
            evaluate(truth.toPath(), predicted.toPath(), setOf("ACTION:walk", "OBJECT:chair")),
        )
    }

    @Test
    fun votingBreaksTiesByWalkOrder() {
        assertEquals("b", majorityVote(listOf("b", "a", "c")))
        assertEquals("a", majorityVote(listOf("b", "a", "a")))
        assertEquals(null, majorityVote(emptyList()))
    }

    @Test
    fun probabilityAverageUsesConfidenceAndExcludesOtherKinds() {
        val scores =
            listOf(
                floatArrayOf(0.1f, 0f, 1000f),
                floatArrayOf(0.1f, 0f, 1000f),
                floatArrayOf(0f, 5f, 1000f),
            )
        assertEquals(1, meanProbabilityPrediction(scores, listOf(0, 1)))
        assertEquals(null, meanProbabilityPrediction(scores, emptyList()))
    }
}
