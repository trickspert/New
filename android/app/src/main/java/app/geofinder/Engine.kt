package app.geofinder

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.content.res.AssetManager
import app.geofinder.core.AssetSource
import app.geofinder.core.CountryTable
import app.geofinder.core.Gallery
import app.geofinder.core.ImageEmbedder
import app.geofinder.core.Locator
import app.geofinder.core.Places
import java.io.FileInputStream
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/** An image model run with ONNX Runtime, loaded by memory-mapping the (uncompressed) asset inside the APK. */
class OrtEmbedder(
    private val env: OrtEnvironment,
    assets: AssetManager,
    assetPath: String,
    override val inputSize: Int,
    threads: Int,
) : ImageEmbedder, AutoCloseable {
    private val session: OrtSession

    init {
        val buffer = mapAsset(assets, assetPath)
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(buffer, options)
    }

    override fun embed(chw: FloatArray): FloatArray {
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), shape).use { input ->
            session.run(mapOf("pixel_values" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                return (out[0].value as Array<FloatArray>)[0]
            }
        }
    }

    override fun close() = session.close()

    companion object {
        fun mapAsset(assets: AssetManager, path: String): MappedByteBuffer =
            assets.openFd(path).use { fd ->
                FileInputStream(fd.fileDescriptor).channel.use { ch ->
                    ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
    }
}

/** Loads all models and data once; reused for every photo. */
class Engine private constructor(val locator: Locator, private val closeables: List<AutoCloseable>) : AutoCloseable {
    override fun close() = closeables.forEach { runCatching { it.close() } }

    companion object {
        fun load(context: Context, progress: (String) -> Unit): Engine {
            val am = context.assets
            val src = AssetSource { am.open(it) }
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val env = OrtEnvironment.getEnvironment()
            progress("Loading place names…")
            val places = Places.load(src)
            progress("Loading the world map of 100,000 locations…")
            val gallery = Gallery.load(src)
            val countries = CountryTable.load(src)
            progress("Loading GeoCLIP model…")
            val geo = OrtEmbedder(env, am, "models/geoclip_image_int8.onnx", 224, threads)
            progress("Loading StreetCLIP country model…")
            val sc = OrtEmbedder(env, am, "models/streetclip_image_int8.onnx", 336, threads)
            return Engine(Locator(gallery, countries, places, geo, sc), listOf(geo, sc))
        }
    }
}
