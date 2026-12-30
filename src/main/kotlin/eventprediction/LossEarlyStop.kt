package eventprediction

internal class LossEarlyStop(
    private val patience: Int,
    private val minDelta: Double,
) {
    private var bestLoss = Double.POSITIVE_INFINITY
    private var patienceLoss = Double.POSITIVE_INFINITY
    private var staleEpochs = 0
    private var bestEpoch = 0

    init {
        require(patience > 0 && minDelta.isFinite() && minDelta >= 0)
    }

    fun update(
        epoch: Int,
        loss: Double,
        save: () -> Unit,
    ): Boolean {
        if (!loss.isFinite()) {
            check(bestEpoch > 0) { "Training loss was non-finite before a checkpoint could be saved" }
            println("EarlyStop at epoch $epoch (non-finite loss); using epoch $bestEpoch")
            return true
        }

        if (loss < bestLoss) {
            save()
            bestLoss = loss
            bestEpoch = epoch
        }
        if (patienceLoss - loss > minDelta) {
            patienceLoss = loss
            staleEpochs = 0
        } else {
            staleEpochs++
        }
        if (staleEpochs < patience) return false

        println("EarlyStop at epoch $epoch; using epoch $bestEpoch (loss $bestLoss)")
        return true
    }
}
