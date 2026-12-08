package app.geofinder.core

import java.io.File
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class PreprocessTest {
    @Test
    fun resizedSizeFollowsShortestEdge() {
        assertEquals(298 to 224, ClipPreprocess.resizedSize(4000, 3000, 224))
        assertEquals(224 to 398, ClipPreprocess.resizedSize(512, 910, 224))
        assertEquals(224 to 224, ClipPreprocess.resizedSize(224, 224, 224))
        assertEquals(336 to 597, ClipPreprocess.resizedSize(512, 910, 336))
    }

    @Test
    fun uniformImageNormalisesExactly() {
        val argb = IntArray(640 * 480) { (0xFF shl 24) or (200 shl 16) or (100 shl 8) or 50 }
        val px = ClipPreprocess.preprocess(ClipPreprocess.Rgb.fromArgb(argb, 640, 480), 224)
        assertEquals(3 * 224 * 224, px.size)
        val expect = floatArrayOf(200f, 100f, 50f).mapIndexed { c, v -> (v / 255f - ClipPreprocess.MEAN[c]) / ClipPreprocess.STD[c] }
        for (c in 0 until 3) for (i in 0 until 224 * 224 step 997) assertEquals(expect[c], px[c * 224 * 224 + i], 1e-5f)
    }

    @Test
    fun smallImageIsPadded() {
        val argb = IntArray(100 * 100) { -1 }
        val px = ClipPreprocess.preprocess(ClipPreprocess.Rgb.fromArgb(argb, 100, 100), 224)
        assertEquals(3 * 224 * 224, px.size)
    }

    /** Pixels decoded by Python (PIL) -> Kotlin preprocessing must match transformers' output. */
    @Test
    fun matchesTransformersOnGoldenImages() {
        val dir = File(System.getProperty("geofinder.golden") ?: "")
        assumeTrue(File(dir, "golden.json").exists(), "no golden data (run scripts/export_mobile.py --golden-dir)")
        var checked = 0
        for (meta in dir.listFiles { f -> f.name.endsWith("_rgb.json") }!!.sorted()) {
            val name = meta.name.removeSuffix("_rgb.json")
            val w = Regex("\"width\": (\\d+)").find(meta.readText())!!.groupValues[1].toInt()
            val h = Regex("\"height\": (\\d+)").find(meta.readText())!!.groupValues[1].toInt()
            val rgb = ClipPreprocess.Rgb.fromInterleaved(File(dir, "${name}_rgb.u8").readBytes(), w, h)
            for (size in intArrayOf(224, 336)) {
                val expect = Golden.floats(File(dir, "${name}_px$size.f32"))
                val got = ClipPreprocess.preprocess(rgb, size)
                assertEquals(expect.size, got.size)
                var maxDiff = 0f
                var over = 0
                for (i in got.indices) {
                    val d = abs(got[i] - expect[i])
                    if (d > maxDiff) maxDiff = d
                    if (d > 0.02f) over++ // 0.02 ~ one 8-bit level after normalisation
                }
                println("$name @${size}px: max |diff| = $maxDiff, values off by more than one level: $over / ${got.size}")
                assertTrue(over.toDouble() / got.size < 0.001, "$name @$size: $over values differ by more than one level")
                checked++
            }
        }
        assertTrue(checked > 0)
    }
}
