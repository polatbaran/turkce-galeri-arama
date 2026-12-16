package io.github.polatbaran.galeriarama.ml

import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO
import kotlin.math.abs
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The Kotlin CLIP preprocessing must reproduce the Python one (PIL bicubic resize, center crop,
 * CLIP mean/std). Expected tensors come from ml/make_android_fixtures.py (synthetic PNG inputs, so decoding is lossless).
 */
class PreprocessParityTest {
  @Test
  fun tensorsMatchPython() {
    for (k in 0 until 3) {
      val img = ImageIO.read(javaClass.getResource("/preprocess/img$k.png"))
      val w = img.width
      val h = img.height
      val argb = img.getRGB(0, 0, w, h, null, 0, w)
      val mine = ClipPreprocess.process(argb, w, h)
      val bytes = javaClass.getResource("/preprocess/img$k.f32")!!.readBytes()
      val exp = FloatArray(bytes.size / 4)
      ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(exp)
      assertTrue(exp.size == mine.size)
      var maxDiff = 0f
      for (i in exp.indices) maxDiff = maxOf(maxDiff, abs(exp[i] - mine[i]))
      println("img$k ${w}x$h: max |diff| = $maxDiff")
      // one 8-bit level is 1/255/std ~ 0.0146; identical pixels give ~1e-6 (float rounding only)
      assertTrue("img$k max diff $maxDiff", maxDiff < 1e-4f)
    }
  }
}
