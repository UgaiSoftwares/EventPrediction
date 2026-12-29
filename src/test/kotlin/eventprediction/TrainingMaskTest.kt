package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.random.Random

class TrainingMaskTest {
    private val walk =
        Walk(
            listOf("a", "", "b", "", "a"),
            listOf("ACTION:walk", "REL:object", "OBJECT:chair", "REL:^object", "ACTION:walk"),
        )
    private val eligible = listOf(0, 2, 4)

    @Test
    fun nodeMaskIncludesEveryOccurrenceOfTheChosenNode() {
        for (seed in 0..20) {
            val result = TrainingMask(0.2, MaskStrategy.NODE).positions(walk, eligible, Random(seed))
            check(result == setOf(0, 4) || result == setOf(2))
        }
    }

    @Test
    fun balancedMaskPicksBothTypesWhenTwoPositionsAreAvailable() {
        for (seed in 0..20) {
            val result = TrainingMask(0.6, MaskStrategy.BALANCED).positions(walk, eligible, Random(seed))
            assertEquals(setOf("ACTION:walk", "OBJECT:chair"), result.map { walk.tokens[it] }.toSet())
        }
    }
}
