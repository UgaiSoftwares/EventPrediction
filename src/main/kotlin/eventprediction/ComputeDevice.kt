package eventprediction

import ai.djl.Device
import ai.djl.engine.Engine

internal const val ENGINE = "PyTorch"

internal fun computeDevice(): Device {
    val requested = System.getenv("EVENT_PREDICTION_DEVICE") ?: "cpu"
    if (requested == "cpu") return Device.cpu()
    val index = if (requested == "gpu") 0 else requested.removePrefix("gpu:").takeIf { requested.startsWith("gpu:") }?.toIntOrNull()
    require(index != null && index >= 0) { "EVENT_PREDICTION_DEVICE must be cpu, gpu, or gpu:N" }
    val available = Engine.getEngine(ENGINE).gpuCount
    require(index < available) { "Requested GPU $index but DJL PyTorch found $available CUDA devices" }
    return Device.gpu(index)
}
