package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Test

class GroupedBertTest {
    @Test
    fun masksEveryOccurrenceOfTheTargetId() {
        val walk = Walk(listOf("a", "", "b", "", "a"), listOf("ACTION:walk", "REL:object", "OBJECT:chair", "REL:^object", "ACTION:walk"))
        assertEquals(
            MaskedView(listOf(CLS, MASK, "REL:object", "OBJECT:chair", "REL:^object", MASK, SEP), 1),
            maskTarget(walk, "a"),
        )
    }
}
