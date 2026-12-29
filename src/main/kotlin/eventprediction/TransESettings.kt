package eventprediction

import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

internal data class TransESettings(
    val dimension: Int = 200,
    val epochs: Int = 30,
    val learningRate: Float = 0.05f,
    val negativesPerSide: Int = 1,
) {
    init {
        require(dimension > 0 && epochs > 0 && negativesPerSide > 0) { "TransE dimension, epochs, and negativesPerSide must be positive" }
        require(learningRate.isFinite() && learningRate > 0f) { "TransE learningRate must be finite and positive" }
    }

    companion object {
        fun read(path: Path): TransESettings {
            val values = Properties().apply { Files.newBufferedReader(path).use { load(it) } }
            val defaults = TransESettings()
            return TransESettings(
                dimension = values.getProperty("dimension")?.toInt() ?: defaults.dimension,
                epochs = values.getProperty("epochs")?.toInt() ?: defaults.epochs,
                learningRate = values.getProperty("learningRate")?.toFloat() ?: defaults.learningRate,
                negativesPerSide = values.getProperty("negativesPerSide")?.toInt() ?: defaults.negativesPerSide,
            )
        }
    }
}
