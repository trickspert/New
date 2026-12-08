package app.geofinder.core

import kotlin.math.ceil

/**
 * CLIP image preprocessing, matching transformers' CLIPImageProcessor:
 * resize the shortest side to [size] (antialiased bicubic on 8-bit pixels), centre-crop
 * size x size, scale to 0..1, normalise with the CLIP mean/std. Output is CHW float32.
 *
 * The resampler is a port of Pillow's ImagingResample (libImaging/Resample.c): same
 * kernel (bicubic, a = -0.5), same support scaling, same 22-bit fixed-point coefficients,
 * horizontal pass then vertical pass with 8-bit rounding in between. torchvision's uint8
 * antialias path, which transformers uses, follows the same algorithm.
 */
object ClipPreprocess {
    val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
    val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
    private const val PRECISION_BITS = 32 - 8 - 2

    /** Pixels as packed ARGB ints (Android Bitmap.getPixels / BufferedImage.getRGB). */
    class Rgb(val width: Int, val height: Int, val r: ByteArray, val g: ByteArray, val b: ByteArray) {
        companion object {
            fun fromArgb(argb: IntArray, width: Int, height: Int): Rgb {
                require(argb.size == width * height) { "pixel count mismatch" }
                val r = ByteArray(argb.size)
                val g = ByteArray(argb.size)
                val b = ByteArray(argb.size)
                for (i in argb.indices) {
                    val p = argb[i]
                    r[i] = (p shr 16).toByte(); g[i] = (p shr 8).toByte(); b[i] = p.toByte()
                }
                return Rgb(width, height, r, g, b)
            }

            /** Interleaved RGB bytes (H*W*3), as numpy / PIL store them. */
            fun fromInterleaved(rgb: ByteArray, width: Int, height: Int): Rgb {
                require(rgb.size == width * height * 3) { "pixel count mismatch" }
                val n = width * height
                return Rgb(width, height, ByteArray(n) { rgb[it * 3] }, ByteArray(n) { rgb[it * 3 + 1] },
                    ByteArray(n) { rgb[it * 3 + 2] })
            }
        }
    }

    /** Output size after "resize shortest edge to [size]" (transformers get_resize_output_image_size). */
    fun resizedSize(width: Int, height: Int, size: Int): Pair<Int, Int> {
        if ((height <= width && height == size) || (width <= height && width == size)) return width to height
        return if (width < height) size to (size.toDouble() * height / width).toInt()
        else (size.toDouble() * width / height).toInt() to size
    }

    fun preprocess(img: Rgb, size: Int): FloatArray {
        val (ow, oh) = resizedSize(img.width, img.height, size)
        val resized = resize(img, ow, oh)
        return cropNormalize(resized, size)
    }

    // ----------------------------------------------------------------------------- resampling
    private fun bicubic(xIn: Double): Double {
        val a = -0.5
        val x = if (xIn < 0) -xIn else xIn
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a
        return 0.0
    }

    private class Coeffs(val ksize: Int, val bounds: IntArray, val k: IntArray)

    private fun precompute(inSize: Int, outSize: Int): Coeffs {
        val scale = inSize.toDouble() / outSize
        val filterscale = if (scale < 1.0) 1.0 else scale
        val support = 2.0 * filterscale
        val ksize = ceil(support).toInt() * 2 + 1
        val bounds = IntArray(outSize * 2)
        val kk = IntArray(outSize * ksize)
        val pre = DoubleArray(ksize)
        for (xx in 0 until outSize) {
            val center = (xx + 0.5) * scale
            val ss = 1.0 / filterscale
            var xmin = (center - support + 0.5).toInt()
            if (xmin < 0) xmin = 0
            var xmax = (center + support + 0.5).toInt()
            if (xmax > inSize) xmax = inSize
            xmax -= xmin
            var ww = 0.0
            for (x in 0 until xmax) {
                val w = bicubic((x + xmin - center + 0.5) * ss)
                pre[x] = w; ww += w
            }
            for (x in 0 until ksize) {
                val v = if (x < xmax) (if (ww != 0.0) pre[x] / ww else pre[x]) else 0.0
                kk[xx * ksize + x] = if (v < 0) (-0.5 + v * (1 shl PRECISION_BITS)).toInt()
                else (0.5 + v * (1 shl PRECISION_BITS)).toInt()
            }
            bounds[xx * 2] = xmin
            bounds[xx * 2 + 1] = xmax
        }
        return Coeffs(ksize, bounds, kk)
    }

    private fun clip8(v: Int): Byte {
        val s = v shr PRECISION_BITS
        return (if (s < 0) 0 else if (s > 255) 255 else s).toByte()
    }

    private fun horizontal(src: ByteArray, w: Int, h: Int, outW: Int, c: Coeffs, rows: IntRange): ByteArray {
        val out = ByteArray(outW * rows.count())
        var row = 0
        for (y in rows) {
            val base = y * w
            for (xx in 0 until outW) {
                val xmin = c.bounds[xx * 2]
                val xmax = c.bounds[xx * 2 + 1]
                var ss = 1 shl (PRECISION_BITS - 1)
                val ko = xx * c.ksize
                for (x in 0 until xmax) ss += (src[base + xmin + x].toInt() and 0xFF) * c.k[ko + x]
                out[row * outW + xx] = clip8(ss)
            }
            row++
        }
        return out
    }

    private fun vertical(src: ByteArray, w: Int, outH: Int, c: Coeffs, rowOffset: Int): ByteArray {
        val out = ByteArray(w * outH)
        for (yy in 0 until outH) {
            val ymin = c.bounds[yy * 2] - rowOffset
            val ymax = c.bounds[yy * 2 + 1]
            val ko = yy * c.ksize
            for (x in 0 until w) {
                var ss = 1 shl (PRECISION_BITS - 1)
                for (y in 0 until ymax) ss += (src[(ymin + y) * w + x].toInt() and 0xFF) * c.k[ko + y]
                out[yy * w + x] = clip8(ss)
            }
        }
        return out
    }

    fun resize(img: Rgb, outW: Int, outH: Int): Rgb {
        if (outW == img.width && outH == img.height) return img
        val needH = outW != img.width
        val needV = outH != img.height
        val ch = if (needH) precompute(img.width, outW) else null
        val cv = if (needV) precompute(img.height, outH) else null
        // Like Pillow, the horizontal pass only processes the rows the vertical pass reads.
        val first = if (cv != null) cv.bounds[0] else 0
        val last = if (cv != null) cv.bounds[(outH - 1) * 2] + cv.bounds[(outH - 1) * 2 + 1] else img.height
        val rows = first until last
        fun plane(p: ByteArray): ByteArray {
            var cur = p
            var w = img.width
            var offset = 0
            if (ch != null) {
                cur = horizontal(cur, img.width, img.height, outW, ch, rows)
                w = outW
                offset = first
            }
            if (cv != null) cur = vertical(cur, w, outH, cv, offset)
            return cur
        }
        return Rgb(outW, outH, plane(img.r), plane(img.g), plane(img.b))
    }

    // ----------------------------------------------------------------------------- crop + normalise
    fun cropNormalize(img: Rgb, size: Int): FloatArray {
        // Pad with zeros if the image is smaller than the crop (rare: images under `size` px).
        var src = img
        if (img.width < size || img.height < size) {
            val w = maxOf(img.width, size)
            val h = maxOf(img.height, size)
            val left = if (size > img.width) (size - img.width) / 2 else 0
            val top = if (size > img.height) (size - img.height) / 2 else 0
            fun pad(p: ByteArray) = ByteArray(w * h).also { o ->
                for (y in 0 until img.height) System.arraycopy(p, y * img.width, o, (y + top) * w + left, img.width)
            }
            src = Rgb(w, h, pad(img.r), pad(img.g), pad(img.b))
        }
        val top = ((src.height - size) / 2.0).toInt()
        val left = ((src.width - size) / 2.0).toInt()
        val out = FloatArray(3 * size * size)
        val planes = arrayOf(src.r, src.g, src.b)
        for (c in 0 until 3) {
            val p = planes[c]
            val mean = MEAN[c]
            val std = STD[c]
            val o = c * size * size
            for (y in 0 until size) {
                val row = (y + top) * src.width + left
                for (x in 0 until size) {
                    val v = (p[row + x].toInt() and 0xFF) * (1f / 255f)
                    out[o + y * size + x] = (v - mean) / std
                }
            }
        }
        return out
    }
}
