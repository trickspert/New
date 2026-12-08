package app.geofinder.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class GeoTest {
    @Test
    fun haversineKnownDistance() {
        assertEquals(343.5, Geo.haversineKm(48.8566, 2.3522, 51.5074, -0.1278), 2.0) // Paris - London
        assertEquals(0.0, Geo.haversineKm(10.0, 20.0, 10.0, 20.0), 1e-9)
        assertEquals(PI * Geo.EARTH_RADIUS_KM, Geo.haversineKm(0.0, 0.0, 0.0, 180.0), 1e-6)
    }

    @Test
    fun weightedCenterAcrossDateLine() {
        val (lat, lon) = Geo.weightedCenter(doubleArrayOf(0.0, 0.0), doubleArrayOf(179.0, -179.0), doubleArrayOf(1.0, 1.0))
        assertEquals(0.0, lat, 1e-6)
        assertTrue(abs(abs(lon) - 180.0) < 1e-6)
    }

    @Test
    fun weightedQuantile() {
        assertEquals(2.0, Geo.weightedQuantile(doubleArrayOf(1.0, 2.0, 3.0, 4.0), doubleArrayOf(1.0, 1.0, 1.0, 1.0), 0.5))
        assertEquals(1.0, Geo.weightedQuantile(doubleArrayOf(1.0, 100.0), doubleArrayOf(0.99, 0.01), 0.68))
    }

    @Test
    fun clusterGroupsNearbyAndOrdersByMass() {
        val cl = clusterCandidates(
            doubleArrayOf(48.85, 48.86, 48.80, -33.86, -33.87),
            doubleArrayOf(2.35, 2.30, 2.40, 151.2, 151.21),
            doubleArrayOf(0.3, 0.2, 0.1, 0.25, 0.15), linkKm = 100.0,
        )
        assertEquals(2, cl.size)
        assertEquals(0.6, cl[0].mass, 1e-9)
        assertEquals(48.84, cl[0].lat, 0.05)
        assertEquals(listOf(3, 4), cl[1].members.sorted())
        assertTrue(cl[0].radiusKm < 10)
        assertEquals(0, cl[0].members[0]) // most likely member first: the pin
    }

    @Test
    fun clusterRejectsMismatchedLengths() {
        assertFailsWith<IllegalArgumentException> {
            clusterCandidates(doubleArrayOf(1.0, 2.0), doubleArrayOf(1.0), doubleArrayOf(0.5, 0.5))
        }
    }

    @Test
    fun softmaxIsStable() {
        val p = Geo.softmax(doubleArrayOf(1000.0, 1000.0))
        assertEquals(0.5, p[0], 1e-12)
    }

    @Test
    fun topIndicesMatchesFullSort() {
        val r = java.util.Random(1)
        val v = FloatArray(5000) { r.nextFloat() }
        val expect = v.indices.sortedByDescending { v[it] }.take(100)
        assertEquals(expect, Locator.topIndices(v, 100).toList())
    }

    @Test
    fun exifValidity() {
        assertTrue(PhotoInfo(10.0, 20.0).hasGps)
        assertTrue(!PhotoInfo(0.0, 0.0).hasGps)
        assertTrue(!PhotoInfo(91.0, 0.0).hasGps)
    }

    @Test
    fun jsonEscaping() {
        val sb = StringBuilder()
        Report.str(sb, "a\"b\\c\n\u0001")
        assertEquals("\"a\\\"b\\\\c\\n\\u0001\"", sb.toString())
    }
}
