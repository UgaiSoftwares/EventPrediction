package eventprediction

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LossEarlyStopTest {
    @get:Rule
    val temporary = TemporaryFolder()

    @Test
    fun settingsEnableEarlyStopByDefaultAndKeepAnExplicitOptOut() {
        val path = temporary.newFile().toPath()
        val defaults = BertSettings.read(path)
        assertEquals(2, defaults.earlyStopPatience)
        assertEquals(0.001, defaults.earlyStopMinDelta, 0.0)
        assertNotNull(defaults.earlyStop())

        defaults.copy(earlyStopPatience = 0, earlyStopMinDelta = 0.0).write(path)
        assertNull(BertSettings.read(path).earlyStop())
    }

    @Test
    fun meaningfulImprovementResetsPatienceAndSmallImprovementStillSavesBest() {
        val monitor = LossEarlyStop(patience = 2, minDelta = 0.1)
        val saved = mutableListOf<Int>()
        assertFalse(monitor.update(1, 1.0) { saved.add(1) })
        assertFalse(monitor.update(2, 0.95) { saved.add(2) })
        assertFalse(monitor.update(3, 0.85) { saved.add(3) })
        assertFalse(monitor.update(4, 0.84) { saved.add(4) })
        assertTrue(monitor.update(5, 0.9) { saved.add(5) })
        assertEquals(listOf(1, 2, 3, 4), saved)
    }

    @Test
    fun nonFiniteLossStopsWithoutReplacingCheckpoint() {
        val monitor = LossEarlyStop(patience = 2, minDelta = 0.0)
        assertFalse(monitor.update(1, 1.0) {})
        assertTrue(monitor.update(2, Double.NaN) { error("Invalid checkpoints must never be saved") })
    }

    @Test(expected = IllegalStateException::class)
    fun nonFiniteFirstEpochFailsWhenThereIsNoCheckpoint() {
        LossEarlyStop(patience = 1, minDelta = 0.0).update(1, Double.POSITIVE_INFINITY) {}
    }
}
