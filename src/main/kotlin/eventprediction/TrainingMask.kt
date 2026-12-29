package eventprediction

import kotlin.math.roundToInt
import kotlin.random.Random

internal enum class MaskStrategy { POSITION, NODE, BALANCED }

internal data class TrainingMask(
    val fraction: Double = 0.2,
    val strategy: MaskStrategy = MaskStrategy.POSITION,
) {
    init {
        require(fraction.isFinite() && fraction > 0.0 && fraction <= 1.0) { "Training mask fraction must be greater than 0 and at most 1" }
    }

    fun positions(
        walk: Walk,
        eligible: List<Int>,
        random: Random,
    ): Set<Int> {
        val units =
            when (strategy) {
                MaskStrategy.POSITION -> {
                    eligible.shuffled(random).map(::listOf)
                }

                MaskStrategy.NODE -> {
                    eligible.groupBy { walk.ids[it] }.values.shuffled(random)
                }

                MaskStrategy.BALANCED -> {
                    val byKind =
                        eligible
                            .groupBy { walk.tokens[it].substringBefore(':') }
                            .values
                            .map { ArrayDeque(it.shuffled(random)) }
                            .shuffled(random)
                    buildList {
                        while (byKind.any { it.isNotEmpty() }) {
                            for (queue in byKind) queue.removeFirstOrNull()?.let { add(listOf(it)) }
                        }
                    }
                }
            }
        val count = (units.size * fraction).roundToInt().coerceAtLeast(1)
        return units.take(count).flatten().toSet()
    }
}
