package io.github.polatbaran.galeriarama.ml

import kotlin.math.ceil
import kotlin.math.max

/**
 * CLIP image preprocessing, matching ml/verify_parity.py::clip_preprocess:
 * short side -> 224 with bicubic resampling, 224x224 center crop, /255, CLIP mean/std, CHW float32.
 *
 * The resize reproduces Pillow's Image.resize(..., BICUBIC) (libImaging/Resample.c): separable convolution with
 * the a = -0.5 cubic kernel whose support is widened by the scale factor when downscaling (antialiasing),
 * 22-bit fixed-point coefficients and rounding/clipping to 8 bits after the horizontal and the vertical pass.
 * Pure Kotlin on ARGB pixel arrays so it can be checked against Python in a JVM unit test.
 */
object ClipPreprocess {
  const val SIZE = 224
  private val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
  private val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
  private const val PRECISION_BITS = 32 - 8 - 2

  /** [argb] row-major pixels (0xAARRGGBB) of a [w]x[h] image -> FloatArray(3*224*224) in CHW order. */
  fun process(argb: IntArray, w: Int, h: Int): FloatArray {
    val (nw, nh) = if (w <= h) SIZE to (SIZE.toLong() * h / w).toInt() else (SIZE.toLong() * w / h).toInt() to SIZE
    val rgb = Array(3) { ByteArray(w * h) }
    for (i in 0 until w * h) {
      val p = argb[i]
      rgb[0][i] = (p shr 16 and 0xFF).toByte()
      rgb[1][i] = (p shr 8 and 0xFF).toByte()
      rgb[2][i] = (p and 0xFF).toByte()
    }
    val left = (nw - SIZE) / 2
    val top = (nh - SIZE) / 2
    val out = FloatArray(3 * SIZE * SIZE)
    for (c in 0 until 3) {
      val resized = resize(rgb[c], w, h, nw, nh)
      val base = c * SIZE * SIZE
      for (y in 0 until SIZE) {
        val row = (y + top) * nw + left
        for (x in 0 until SIZE) {
          val v = (resized[row + x].toInt() and 0xFF) / 255f
          out[base + y * SIZE + x] = (v - MEAN[c]) / STD[c]
        }
      }
    }
    return out
  }

  /** Pillow-compatible bicubic resize of one 8-bit channel. */
  fun resize(src: ByteArray, w: Int, h: Int, nw: Int, nh: Int): ByteArray {
    val tmp = if (nw != w) pass(src, w, h, nw, horizontal = true) else src
    return if (nh != h) pass(tmp, nw, h, nh, horizontal = false) else tmp
  }

  private class Coeffs(val bounds: IntArray, val k: IntArray, val kSize: Int)

  private fun cubic(x0: Double): Double {
    val a = -0.5
    val x = if (x0 < 0) -x0 else x0
    return when {
      x < 1.0 -> ((a + 2.0) * x - (a + 3.0)) * x * x + 1
      x < 2.0 -> (((x - 5) * x + 8) * x - 4) * a
      else -> 0.0
    }
  }

  private fun coeffs(inSize: Int, outSize: Int): Coeffs {
    val scale = inSize.toDouble() / outSize
    val filterScale = max(scale, 1.0)
    val support = 2.0 * filterScale
    val kSize = ceil(support).toInt() * 2 + 1
    val bounds = IntArray(outSize * 2)
    val k = IntArray(outSize * kSize)
    val pre = DoubleArray(kSize)
    for (xx in 0 until outSize) {
      val center = (xx + 0.5) * scale
      val ss = 1.0 / filterScale
      var xmin = (center - support + 0.5).toInt()
      if (xmin < 0) xmin = 0
      var xmax = (center + support + 0.5).toInt()
      if (xmax > inSize) xmax = inSize
      xmax -= xmin
      var ww = 0.0
      for (x in 0 until xmax) {
        val v = cubic((x + xmin - center + 0.5) * ss)
        pre[x] = v
        ww += v
      }
      for (x in 0 until kSize) {
        val v = if (x < xmax && ww != 0.0) pre[x] / ww else 0.0
        // normalize_coeffs_8bpc: round half away from zero
        k[xx * kSize + x] = if (v < 0) (-0.5 + v * (1 shl PRECISION_BITS)).toInt()
        else (0.5 + v * (1 shl PRECISION_BITS)).toInt()
      }
      bounds[xx * 2] = xmin
      bounds[xx * 2 + 1] = xmax
    }
    return Coeffs(bounds, k, kSize)
  }

  private fun clip8(v: Int): Byte {
    val s = v shr PRECISION_BITS
    return (if (s < 0) 0 else if (s > 255) 255 else s).toByte()
  }

  private fun pass(src: ByteArray, w: Int, h: Int, outSize: Int, horizontal: Boolean): ByteArray {
    val c = coeffs(if (horizontal) w else h, outSize)
    val ow = if (horizontal) outSize else w
    val oh = if (horizontal) h else outSize
    val dst = ByteArray(ow * oh)
    val half = 1 shl (PRECISION_BITS - 1)
    if (horizontal) {
      for (y in 0 until h) {
        val row = y * w
        for (xx in 0 until outSize) {
          val xmin = c.bounds[xx * 2]
          val xmax = c.bounds[xx * 2 + 1]
          val kb = xx * c.kSize
          var ss = half
          for (x in 0 until xmax) ss += (src[row + x + xmin].toInt() and 0xFF) * c.k[kb + x]
          dst[y * ow + xx] = clip8(ss)
        }
      }
    } else {
      for (yy in 0 until outSize) {
        val ymin = c.bounds[yy * 2]
        val ymax = c.bounds[yy * 2 + 1]
        val kb = yy * c.kSize
        for (x in 0 until w) {
          var ss = half
          for (y in 0 until ymax) ss += (src[(y + ymin) * w + x].toInt() and 0xFF) * c.k[kb + y]
          dst[yy * ow + x] = clip8(ss)
        }
      }
    }
    return dst
  }
}
