package app.geofinder.core

import kotlin.math.ln
import kotlin.math.max

/** Runs an image model: CHW float pixels of side [inputSize] -> unit-length embedding. */
interface ImageEmbedder {
    val inputSize: Int
    fun embed(chw: FloatArray): FloatArray
}

data class Region(val lat: Double, val lon: Double, val confidence: Double, val radiusKm: Double, val place: Place)

data class CountryGuess(val code: String, val name: String, val probability: Double)

data class ModelResult(
    val regions: List<Region>,
    /** (lat, lon, probability) of the top candidates, for the heatmap. */
    val heat: List<Triple<Double, Double, Double>>,
    val countries: List<CountryGuess>,
    val usedCountryPrior: Boolean,
    val timingsMs: Map<String, Long>,
)

/**
 * The GeoFinder pipeline (same algorithm and defaults as geofinder/pipeline.py):
 * GeoCLIP gallery scores -> top 2000 -> softmax -> x StreetCLIP country probability
 * -> greedy 250 km clustering -> regions, each pinned at its most likely gallery point.
 */
class Locator(
    val gallery: Gallery,
    val countries: CountryTable,
    val places: Places,
    private val geoModel: ImageEmbedder,
    private val countryModel: ImageEmbedder?,
    val topK: Int = 2000,
    val linkKm: Double = 250.0,
    val countryWeight: Double = 1.0,
) {
    fun locate(image: ClipPreprocess.Rgb, useCountryPrior: Boolean = true, nRegions: Int = 5): ModelResult {
        val t = LinkedHashMap<String, Long>()
        var t0 = System.nanoTime()
        fun lap(name: String) { val now = System.nanoTime(); t[name] = (now - t0) / 1_000_000; t0 = now }

        val geoPx = ClipPreprocess.preprocess(image, geoModel.inputSize)
        lap("preprocess")
        val geoEmb = geoModel.embed(geoPx)
        lap("geoclip")
        var scEmb: FloatArray? = null
        if (useCountryPrior && countryModel != null) {
            scEmb = countryModel.embed(ClipPreprocess.preprocess(image, countryModel.inputSize))
            lap("streetclip")
        }
        val result = locateEmbeddings(geoEmb, scEmb, nRegions)
        lap("search")
        return result.copy(timingsMs = t)
    }

    /** Everything after the neural networks; pure and deterministic (used by the parity tests). */
    fun locateEmbeddings(geoEmb: FloatArray, scEmb: FloatArray?, nRegions: Int = 5): ModelResult {
        val logits = gallery.logits(geoEmb)
        val idx = topIndices(logits, minOf(topK, logits.size))
        var probs = Geo.softmax(DoubleArray(idx.size) { logits[idx[it]].toDouble() })

        var guesses = emptyList<CountryGuess>()
        if (scEmb != null) {
            val cp = countries.probabilities(scEmb)
            val floor = cp.min()
            val logp = DoubleArray(idx.size) {
                val ci = gallery.countryIndex[idx[it]]
                val c = if (ci < 0 || ci >= cp.size) floor else cp[ci]
                ln(max(probs[it], 1e-300)) + countryWeight * ln(max(c, 1e-12))
            }
            probs = Geo.softmax(logp)
            guesses = cp.indices.sortedByDescending { cp[it] }.take(5)
                .map { CountryGuess(countries.codes[it], countries.names[it], cp[it]) }
        }

        val lat = DoubleArray(idx.size) { gallery.lat[idx[it]].toDouble() }
        val lon = DoubleArray(idx.size) { gallery.lon[idx[it]].toDouble() }
        val clusters = clusterCandidates(lat, lon, probs, linkKm)
        val regions = clusters.take(nRegions).map { c ->
            val top = c.members[0]
            Region(lat[top], lon[top], c.mass, c.radiusKm, places.describe(lat[top], lon[top]))
        }
        val heat = (0 until minOf(300, idx.size)).map { Triple(lat[it], lon[it], probs[it]) }
        return ModelResult(regions, heat, guesses, scEmb != null, emptyMap())
    }

    companion object {
        /** Indices of the k largest values, largest first (min-heap selection, O(n log k)). */
        fun topIndices(v: FloatArray, k: Int): IntArray {
            require(k in 1..v.size)
            val heap = IntArray(k)
            var n = 0
            fun less(a: Int, b: Int) = v[a] < v[b] || (v[a] == v[b] && a > b)
            fun siftDown(start: Int) {
                var i = start
                while (true) {
                    val l = 2 * i + 1
                    val r = l + 1
                    var m = i
                    if (l < n && less(heap[l], heap[m])) m = l
                    if (r < n && less(heap[r], heap[m])) m = r
                    if (m == i) return
                    val tmp = heap[i]; heap[i] = heap[m]; heap[m] = tmp
                    i = m
                }
            }
            for (i in v.indices) {
                if (n < k) {
                    heap[n] = i
                    var c = n++
                    while (c > 0) {
                        val p = (c - 1) / 2
                        if (!less(heap[c], heap[p])) break
                        val tmp = heap[c]; heap[c] = heap[p]; heap[p] = tmp
                        c = p
                    }
                } else if (less(heap[0], i)) {
                    heap[0] = i
                    siftDown(0)
                }
            }
            return heap.sortedWith { a, b -> if (less(a, b)) 1 else if (less(b, a)) -1 else 0 }.toIntArray()
        }
    }
}

/** What a confidence value meant on the held-out benchmark (README, Accuracy). Same text as the desktop app. */
fun confidenceHint(conf: Double, withCountryPrior: Boolean): String {
    if (withCountryPrior) {
        if (conf >= 0.8) return "high: on the benchmark ~4 in 10 such guesses were within 200 km, ~6 in 10 within 750 km"
        if (conf >= 0.2) return "medium: on the benchmark ~half of such guesses were within 750 km"
        return "low: rough hint, most such guesses were over 1,000 km off"
    }
    if (conf >= 0.8) return "high: on the benchmark ~8 in 10 such guesses were within 200 km"
    if (conf >= 0.4) return "medium: on the benchmark ~6 in 10 such guesses were within 750 km"
    if (conf >= 0.2) return "fair: on the benchmark ~half of such guesses were within 750 km"
    return "low: rough hint, most such guesses were over 1,000 km off"
}
