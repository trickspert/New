package app.geofinder.core

import java.io.BufferedReader
import java.io.DataInputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.cos
import kotlin.math.sin

/** Opens bundled files by relative path, e.g. "data/gallery.bin" (Android assets, or a folder in tests). */
fun interface AssetSource {
    fun open(path: String): InputStream
}

private fun readAll(input: InputStream): ByteBuffer =
    input.use { ByteBuffer.wrap(DataInputStream(it).readBytes()).order(ByteOrder.LITTLE_ENDIAN) }

private fun ByteBuffer.magic(expected: String) {
    val b = ByteArray(4)
    get(b)
    val got = String(b, Charsets.US_ASCII)
    require(got == expected) { "bad file magic: expected $expected, got $got" }
}

/**
 * GeoCLIP's 100K-location gallery (data/gallery.bin, written by scripts/export_mobile.py):
 * coordinates, int8 location embeddings with a per-row scale, and each point's country index.
 */
class Gallery(
    val size: Int,
    val dim: Int,
    val logitScale: Float,
    val lat: FloatArray,
    val lon: FloatArray,
    private val rowScale: FloatArray,
    /** Index into [CountryTable.codes], or -1 when the point's country isn't modelled. */
    val countryIndex: IntArray,
    private val q: ByteArray,
) {
    companion object {
        fun load(src: AssetSource): Gallery {
            val bb = readAll(src.open("data/gallery.bin"))
            bb.magic("GFGL")
            val version = bb.int
            require(version == 1) { "unsupported gallery version $version" }
            val n = bb.int
            val d = bb.int
            val ls = bb.float
            val lat = FloatArray(n).also { bb.asFloatBuffer().get(it); bb.position(bb.position() + 4 * n) }
            val lon = FloatArray(n).also { bb.asFloatBuffer().get(it); bb.position(bb.position() + 4 * n) }
            val scale = FloatArray(n).also { bb.asFloatBuffer().get(it); bb.position(bb.position() + 4 * n) }
            val ci = IntArray(n) { (bb.get().toInt() and 0xFF).let { v -> if (v == 255) -1 else v } }
            val q = ByteArray(n * d).also { bb.get(it) }
            require(!bb.hasRemaining()) { "gallery.bin has trailing bytes" }
            return Gallery(n, d, ls, lat, lon, scale, ci, q)
        }
    }

    /** logit_i = logitScale * <location_i, image>, with location_i = q_i * rowScale_i / 127. */
    fun logits(embedding: FloatArray): FloatArray {
        require(embedding.size == dim) { "embedding has ${embedding.size} values, gallery expects $dim" }
        val out = FloatArray(size)
        val f = logitScale / 127f
        for (i in 0 until size) {
            var acc = 0f
            val base = i * dim
            for (j in 0 until dim) acc += q[base + j] * embedding[j]
            out[i] = acc * rowScale[i] * f
        }
        return out
    }
}

/** Countries StreetCLIP chooses between, with their prompt embeddings (data/streetclip_text.bin + countries.tsv). */
class CountryTable(val codes: List<String>, val names: List<String>, val logitScale: Float, val dim: Int,
                   private val text: FloatArray) {
    companion object {
        fun load(src: AssetSource): CountryTable {
            val bb = readAll(src.open("data/streetclip_text.bin"))
            bb.magic("GFST")
            require(bb.int == 1) { "unsupported streetclip_text version" }
            val c = bb.int
            val d = bb.int
            val ls = bb.float
            val text = FloatArray(c * d).also { bb.asFloatBuffer().get(it) }
            val codes = ArrayList<String>()
            val names = ArrayList<String>()
            src.open("data/countries.tsv").bufferedReader(Charsets.UTF_8).useLines { lines ->
                lines.filter { it.isNotBlank() }.forEach { line ->
                    val p = line.split('\t')
                    require(p[0].toInt() == codes.size) { "countries.tsv out of order" }
                    codes.add(p[1]); names.add(p[2])
                }
            }
            require(codes.size == c) { "countries.tsv has ${codes.size} rows, streetclip_text.bin has $c" }
            return CountryTable(codes, names, ls, d, text)
        }
    }

    /** Probability per country for a (unit) StreetCLIP image embedding. */
    fun probabilities(embedding: FloatArray): DoubleArray {
        require(embedding.size == dim)
        val logits = DoubleArray(codes.size) { c ->
            var acc = 0f
            for (j in 0 until dim) acc += text[c * dim + j] * embedding[j]
            (logitScale * acc).toDouble()
        }
        return Geo.softmax(logits)
    }
}

/** Offline reverse geocoding over GeoNames cities (data/places.tsv), like Python's reverse_geocoder. */
class Places(
    private val lat: FloatArray,
    private val lon: FloatArray,
    private val name: Array<String>,
    private val admin1: Array<String>,
    private val cc: Array<String>,
    private val countryNames: Map<String, String>,
) {
    private val ux = FloatArray(lat.size)
    private val uy = FloatArray(lat.size)
    private val uz = FloatArray(lat.size)

    init {
        for (i in lat.indices) {
            val la = Math.toRadians(lat[i].toDouble())
            val lo = Math.toRadians(lon[i].toDouble())
            ux[i] = (cos(la) * cos(lo)).toFloat(); uy[i] = (cos(la) * sin(lo)).toFloat(); uz[i] = sin(la).toFloat()
        }
    }

    companion object {
        fun load(src: AssetSource): Places {
            val names = HashMap<String, String>()
            src.open("data/country_names.tsv").bufferedReader(Charsets.UTF_8).useLines { lines ->
                lines.filter { it.isNotBlank() }.forEach { val p = it.split('\t'); names[p[0]] = p[1] }
            }
            val la = ArrayList<Float>(160_000)
            val lo = ArrayList<Float>(160_000)
            val nm = ArrayList<String>(160_000)
            val ad = ArrayList<String>(160_000)
            val cc = ArrayList<String>(160_000)
            BufferedReader(InputStreamReader(src.open("data/places.tsv"), Charsets.UTF_8), 1 shl 16).useLines { lines ->
                lines.forEach { line ->
                    if (line.isBlank()) return@forEach
                    val p = line.split('\t')
                    la.add(p[0].toFloat()); lo.add(p[1].toFloat()); nm.add(p[2]); ad.add(p[3])
                    cc.add(p.getOrElse(4) { "" }.intern())
                }
            }
            return Places(la.toFloatArray(), lo.toFloatArray(), nm.toTypedArray(), ad.toTypedArray(),
                cc.toTypedArray(), names)
        }
    }

    val size get() = lat.size

    fun countryName(code: String): String = countryNames[code] ?: code.ifEmpty { "Unknown" }

    /** Nearest place by great-circle distance (max dot product of unit vectors). */
    fun nearest(qlat: Double, qlon: Double): Int {
        val la = Math.toRadians(qlat)
        val lo = Math.toRadians(qlon)
        val x = (cos(la) * cos(lo)).toFloat()
        val y = (cos(la) * sin(lo)).toFloat()
        val z = sin(la).toFloat()
        var best = 0
        var bestDot = -2f
        for (i in ux.indices) {
            val d = ux[i] * x + uy[i] * y + uz[i] * z
            if (d > bestDot) { bestDot = d; best = i }
        }
        return best
    }

    /** Same wording as the desktop app: "near Town, Region, Country" or "~42 km from ...". */
    fun describe(qlat: Double, qlon: Double): Place {
        val i = nearest(qlat, qlon)
        val dist = Geo.haversineKm(qlat, qlon, lat[i].toDouble(), lon[i].toDouble())
        val label = listOf(name[i], admin1[i], countryName(cc[i])).filter { it.isNotEmpty() }.joinToString(", ")
        val text = if (dist >= 15) "~${Math.round(dist)} km from $label" else "near $label"
        return Place(text, cc[i], dist)
    }
}

data class Place(val label: String, val countryCode: String, val nearestTownKm: Double, val address: String? = null)
