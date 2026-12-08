package app.geofinder.core

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

object Golden {
    fun floats(f: File): FloatArray {
        val bb = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(bb.remaining()).also { bb.get(it) }
    }

    fun assets(): File? = System.getProperty("geofinder.assets")?.let(::File)
        ?.takeIf { File(it, "data/gallery.bin").exists() }

    fun dir(): File? = System.getProperty("geofinder.golden")?.let(::File)?.takeIf { File(it, "golden.json").exists() }
}
