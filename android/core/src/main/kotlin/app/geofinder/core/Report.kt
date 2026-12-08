package app.geofinder.core

/** Metadata read from the photo file (EXIF). */
data class PhotoInfo(
    val lat: Double? = null,
    val lon: Double? = null,
    val camera: String? = null,
    val takenAt: String? = null,
) {
    val hasGps: Boolean get() = lat != null && lon != null && validLatLon(lat, lon)

    companion object {
        /** Rejects out-of-range values and the (0, 0) many apps write when they have no fix. */
        fun validLatLon(lat: Double, lon: Double): Boolean =
            lat in -90.0..90.0 && lon in -180.0..180.0 && !(kotlin.math.abs(lat) < 1e-9 && kotlin.math.abs(lon) < 1e-9)
    }
}

/** Builds the JSON the web UI renders (assets/web/app.js, function showResult). */
object Report {
    fun json(model: ModelResult, photo: PhotoInfo, exifPlace: Place?): String {
        val sb = StringBuilder(16_384)
        val top = model.regions.first()
        val exact = photo.hasGps && exifPlace != null
        sb.append('{')
        kv(sb, "source", if (exact) "exif" else "model").append(',')
        if (exact) {
            num(sb, "lat", photo.lat!!).append(',')
            num(sb, "lon", photo.lon!!).append(',')
            num(sb, "radiusKm", 0.01).append(',')
            num(sb, "confidence", 1.0).append(',')
            place(sb.append("\"place\":"), exifPlace!!).append(',')
        } else {
            num(sb, "lat", top.lat).append(',')
            num(sb, "lon", top.lon).append(',')
            num(sb, "radiusKm", top.radiusKm).append(',')
            num(sb, "confidence", top.confidence).append(',')
            place(sb.append("\"place\":"), top.place).append(',')
        }
        kv(sb, "hint", confidenceHint(top.confidence, model.usedCountryPrior)).append(',')
        sb.append("\"usedCountryPrior\":").append(model.usedCountryPrior).append(',')
        sb.append("\"regions\":[")
        model.regions.forEachIndexed { i, r ->
            if (i > 0) sb.append(',')
            sb.append('{')
            num(sb, "lat", r.lat).append(',')
            num(sb, "lon", r.lon).append(',')
            num(sb, "confidence", r.confidence).append(',')
            num(sb, "radiusKm", r.radiusKm).append(',')
            place(sb.append("\"place\":"), r.place)
            sb.append('}')
        }
        sb.append("],\"heat\":[")
        model.heat.forEachIndexed { i, (a, b, p) ->
            if (i > 0) sb.append(',')
            sb.append('[').append(fmt(a)).append(',').append(fmt(b)).append(',').append(fmt(p)).append(']')
        }
        sb.append("],\"countries\":[")
        model.countries.forEachIndexed { i, c ->
            if (i > 0) sb.append(',')
            sb.append('{')
            kv(sb, "code", c.code).append(',')
            kv(sb, "name", c.name).append(',')
            num(sb, "p", c.probability)
            sb.append('}')
        }
        sb.append("],\"photo\":{")
        sb.append("\"hasGps\":").append(photo.hasGps)
        photo.camera?.let { kv(sb.append(','), "camera", it) }
        photo.takenAt?.let { kv(sb.append(','), "takenAt", it) }
        sb.append("},\"timingsMs\":{")
        model.timingsMs.entries.forEachIndexed { i, (k, v) ->
            if (i > 0) sb.append(',')
            str(sb, k).append(':').append(v)
        }
        sb.append("}}")
        return sb.toString()
    }

    private fun place(sb: StringBuilder, p: Place): StringBuilder {
        sb.append('{')
        kv(sb, "label", p.label).append(',')
        kv(sb, "countryCode", p.countryCode).append(',')
        num(sb, "nearestTownKm", p.nearestTownKm)
        p.address?.let { kv(sb.append(','), "address", it) }
        return sb.append('}')
    }

    private fun fmt(d: Double): String = if (d.isFinite()) d.toString() else "null"
    private fun num(sb: StringBuilder, k: String, v: Double) = str(sb, k).append(':').append(fmt(v))
    private fun kv(sb: StringBuilder, k: String, v: String) = str(str(sb, k).append(':'), v)

    fun str(sb: StringBuilder, s: String): StringBuilder {
        sb.append('"')
        for (ch in s) {
            when {
                ch == '"' -> sb.append("\\\"")
                ch == '\\' -> sb.append("\\\\")
                ch == '\n' -> sb.append("\\n")
                ch == '\r' -> sb.append("\\r")
                ch == '\t' -> sb.append("\\t")
                ch < ' ' || ch == ' ' || ch == ' ' -> sb.append(String.format("\\u%04x", ch.code))
                else -> sb.append(ch)
            }
        }
        return sb.append('"')
    }
}
