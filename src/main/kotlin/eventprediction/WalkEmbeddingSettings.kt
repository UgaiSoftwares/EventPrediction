package eventprediction

import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

internal data class WalkEmbeddingSettings(
    val dimension: Int = 200,
    val window: Int = 2,
    val predictorLayers: Int = 32,
    val predictorWidth: Int = 64,
) {
    init {
        require(dimension in 1..Int.MAX_VALUE / 2 && window > 0 && predictorLayers > 0 && predictorWidth > 0) {
            "dimension, window, predictorLayers, and predictorWidth must be positive and supported"
        }
    }

    companion object {
        fun read(path: Path): WalkEmbeddingSettings {
            val values = Properties().apply { Files.newBufferedReader(path).use { load(it) } }
            val defaults = WalkEmbeddingSettings()
            return WalkEmbeddingSettings(
                dimension = values.getProperty("dimension")?.toInt() ?: defaults.dimension,
                window = values.getProperty("window")?.toInt() ?: defaults.window,
                predictorLayers = values.getProperty("predictorLayers")?.toInt() ?: defaults.predictorLayers,
                predictorWidth = values.getProperty("predictorWidth")?.toInt() ?: defaults.predictorWidth,
            )
        }
    }
}
