package app.geofinder.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileInputStream
import java.nio.FloatBuffer
import org.json.JSONArray
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.TestInstance
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Desktop ONNX Runtime stand-in for the Android embedder. */
class OrtEmbedder(env: OrtEnvironment, model: File, override val inputSize: Int) : ImageEmbedder, AutoCloseable {
    private val session: OrtSession = env.createSession(model.absolutePath, OrtSession.SessionOptions())
    private val env = env

    override fun embed(chw: FloatArray): FloatArray {
        OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))
            .use { t -> session.run(mapOf("pixel_values" to t)).use { r -> return (r[0].value as Array<FloatArray>)[0] } }
    }

    override fun close() = session.close()
}

/**
 * The phone pipeline (Kotlin) must give the same answers as the Python reference
 * implementation that scripts/export_mobile.py ran on the same exported files.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class PipelineParityTest {
    private var assets: File? = null
    private var golden: File? = null
    private lateinit var cases: JSONArray
    private lateinit var locatorNoModels: Locator

    @BeforeAll
    fun load() {
        assets = Golden.assets()
        golden = Golden.dir()
        if (assets == null || golden == null) return
        val src = AssetSource { FileInputStream(File(assets, it)) }
        val dummy = object : ImageEmbedder {
            override val inputSize = 224
            override fun embed(chw: FloatArray) = error("unused")
        }
        locatorNoModels = Locator(Gallery.load(src), CountryTable.load(src), Places.load(src), dummy, null)
        cases = JSONArray(File(golden, "golden.json").readText())
    }

    private fun assumeData() = assumeTrue(assets != null && golden != null, "no exported assets / golden data")

    private fun compareRegions(name: String, expect: JSONArray, got: List<Region>) {
        assertEquals(expect.length(), got.size, "$name: region count")
        for (i in 0 until expect.length()) {
            val e = expect.getJSONObject(i)
            val g = got[i]
            val d = Geo.haversineKm(e.getDouble("lat"), e.getDouble("lon"), g.lat, g.lon)
            assertTrue(d < 0.01, "$name region $i: pin differs by $d km (expected ${e.getDouble("lat")},${e.getDouble("lon")} got ${g.lat},${g.lon})")
            assertEquals(e.getDouble("confidence"), g.confidence, 2e-3, "$name region $i confidence")
            assertEquals(e.getDouble("radius_km"), g.radiusKm, 0.05 * e.getDouble("radius_km") + 0.5, "$name region $i radius")
        }
    }

    @Test
    fun searchMatchesPythonForSameEmbeddings() {
        assumeData()
        for (k in 0 until cases.length()) {
            val c = cases.getJSONObject(k)
            val name = c.getString("name")
            val geo = Golden.floats(File(golden, "${name}_geo.f32"))
            val sc = Golden.floats(File(golden, "${name}_sc.f32"))
            val withSc = locatorNoModels.locateEmbeddings(geo, sc)
            compareRegions(name, c.getJSONArray("regions"), withSc.regions)
            assertEquals(c.getString("top_country"), withSc.countries[0].code, "$name top country")
            compareRegions("$name (no StreetCLIP)", c.getJSONArray("regions_no_sc"), locatorNoModels.locateEmbeddings(geo, null).regions)
            println("$name: ${withSc.regions[0].place.label}  (${"%.1f".format(withSc.regions[0].confidence * 100)}%, ${withSc.countries[0].name})")
        }
    }

    @Test
    fun endToEndFromPixelsWithOnnxRuntime() {
        assumeData()
        val env = OrtEnvironment.getEnvironment()
        OrtEmbedder(env, File(assets, "models/geoclip_image_int8.onnx"), 224).use { geo ->
            OrtEmbedder(env, File(assets, "models/streetclip_image_int8.onnx"), 336).use { sc ->
                val locator = Locator(locatorNoModels.gallery, locatorNoModels.countries, locatorNoModels.places, geo, sc)
                for (k in 0 until cases.length()) {
                    val c = cases.getJSONObject(k)
                    val name = c.getString("name")
                    // Same pixels in -> same embedding out as Python's onnxruntime.
                    val pyGeo = Golden.floats(File(golden, "${name}_geo.f32"))
                    val fromPyPixels = geo.embed(Golden.floats(File(golden, "${name}_px224.f32")))
                    assertTrue(cos(pyGeo, fromPyPixels) > 0.9999, "$name: ORT Java vs Python embedding")

                    // Kotlin preprocessing from decoded pixels, full pipeline.
                    val meta = File(golden, "${name}_rgb.json").readText()
                    val w = Regex("\"width\": (\\d+)").find(meta)!!.groupValues[1].toInt()
                    val h = Regex("\"height\": (\\d+)").find(meta)!!.groupValues[1].toInt()
                    val rgb = ClipPreprocess.Rgb.fromInterleaved(File(golden, "${name}_rgb.u8").readBytes(), w, h)
                    val res = locator.locate(rgb)
                    val ownGeo = geo.embed(ClipPreprocess.preprocess(rgb, 224))
                    val cg = cos(pyGeo, ownGeo)
                    val first = c.getJSONArray("regions").getJSONObject(0)
                    val d = Geo.haversineKm(first.getDouble("lat"), first.getDouble("lon"), res.regions[0].lat, res.regions[0].lon)
                    println("$name: cos(kotlin pixels, python pixels) = ${"%.6f".format(cg)}, best pin moved ${"%.1f".format(d)} km, timings ${res.timingsMs}")
                    assertTrue(cg > 0.999, "$name: embedding from Kotlin preprocessing drifted (cos $cg)")
                }
            }
        }
    }

    private fun cos(a: FloatArray, b: FloatArray): Double {
        var ab = 0.0; var aa = 0.0; var bb = 0.0
        for (i in a.indices) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
        return ab / sqrt(aa * bb)
    }
}
