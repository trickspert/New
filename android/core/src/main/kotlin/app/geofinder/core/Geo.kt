package app.geofinder.core

import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Geometry helpers. A line-by-line port of geofinder/geo.py so phone and desktop agree. */
object Geo {
    const val EARTH_RADIUS_KM = 6371.0088

    fun haversineKm(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val p1 = Math.toRadians(lat1)
        val p2 = Math.toRadians(lat2)
        val dlat = p2 - p1
        val dlon = Math.toRadians(lon2) - Math.toRadians(lon1)
        val a = sin(dlat / 2).let { it * it } + cos(p1) * cos(p2) * sin(dlon / 2).let { it * it }
        return 2 * EARTH_RADIUS_KM * asin(sqrt(a.coerceIn(0.0, 1.0)))
    }

    /** Probability-weighted mean position on the sphere (correct across the date line). */
    fun weightedCenter(lats: DoubleArray, lons: DoubleArray, weights: DoubleArray): Pair<Double, Double> {
        require(lats.size == lons.size && lats.size == weights.size && lats.isNotEmpty())
        var w = weights
        if (w.sum() <= 0) w = DoubleArray(lats.size) { 1.0 }
        var x = 0.0
        var y = 0.0
        var z = 0.0
        for (i in lats.indices) {
            val la = Math.toRadians(lats[i])
            val lo = Math.toRadians(lons[i])
            x += cos(la) * cos(lo) * w[i]
            y += cos(la) * sin(lo) * w[i]
            z += sin(la) * w[i]
        }
        val norm = sqrt(x * x + y * y + z * z)
        if (norm < 1e-12) {
            var best = 0
            for (i in w.indices) if (w[i] > w[best]) best = i
            return lats[best] to lons[best]
        }
        x /= norm; y /= norm; z /= norm
        return Math.toDegrees(atan2(z, hypot(x, y))) to Math.toDegrees(atan2(y, x))
    }

    /** Weighted quantile, same rule as numpy searchsorted(side="left") on the cumulative weights. */
    fun weightedQuantile(values: DoubleArray, weights: DoubleArray, q: Double): Double {
        if (values.isEmpty()) return Double.NaN
        val order = values.indices.sortedBy { values[it] }
        val cw = DoubleArray(order.size)
        var acc = 0.0
        for ((k, i) in order.withIndex()) { acc += weights[i]; cw[k] = acc }
        if (acc <= 0) return values.sorted()[((values.size - 1) * q).toInt()]
        val target = q * acc
        var idx = 0
        while (idx < cw.size && cw[idx] < target) idx++
        return values[order[min(idx, order.size - 1)]]
    }

    fun softmax(x: DoubleArray): DoubleArray {
        var m = Double.NEGATIVE_INFINITY
        for (v in x) m = max(m, v)
        val e = DoubleArray(x.size) { exp(x[it] - m) }
        val s = e.sum()
        for (i in e.indices) e[i] /= s
        return e
    }
}

class Cluster(
    val lat: Double,
    val lon: Double,
    /** Summed probability of the members. */
    val mass: Double,
    /** Radius holding ~68% of the cluster's probability. */
    val radiusKm: Double,
    /** Indices into the input arrays, most likely first. */
    val members: IntArray,
)

/**
 * Greedy probability-ordered clustering (port of geo.cluster_candidates): each candidate,
 * most likely first, joins the nearest existing seed within [linkKm] or starts a new cluster.
 */
fun clusterCandidates(
    lats: DoubleArray,
    lons: DoubleArray,
    probs: DoubleArray,
    linkKm: Double = 250.0,
    minRadiusKm: Double = 1.0,
): List<Cluster> {
    require(lats.size == lons.size && lats.size == probs.size) { "lats, lons and probs must have the same length" }
    val order = probs.indices.sortedByDescending { probs[it] }
    val seeds = ArrayList<Int>()
    val groups = ArrayList<MutableList<Int>>()
    for (i in order) {
        var bestJ = -1
        var bestD = Double.POSITIVE_INFINITY
        for ((j, s) in seeds.withIndex()) {
            val d = Geo.haversineKm(lats[i], lons[i], lats[s], lons[s])
            if (d < bestD) { bestD = d; bestJ = j }
        }
        if (bestJ >= 0 && bestD <= linkKm) {
            groups[bestJ].add(i)
        } else {
            seeds.add(i)
            groups.add(mutableListOf(i))
        }
    }
    val clusters = groups.map { g ->
        val idx = g.toIntArray()
        val w = DoubleArray(idx.size) { probs[idx[it]] }
        val gl = DoubleArray(idx.size) { lats[idx[it]] }
        val gn = DoubleArray(idx.size) { lons[idx[it]] }
        val (clat, clon) = Geo.weightedCenter(gl, gn, w)
        val d = DoubleArray(idx.size) { Geo.haversineKm(clat, clon, gl[it], gn[it]) }
        val radius = max(Geo.weightedQuantile(d, w, 0.68), minRadiusKm)
        Cluster(clat, clon, w.sum(), radius, idx)
    }
    return clusters.sortedByDescending { it.mass }
}
