package io.github.polatbaran.galeriarama.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.sqrt

/**
 * The two int8 ONNX encoders (ml/export_onnx.py + ml/quantize.py) and the tokenizer.
 * Both encoders output 512-d vectors in the CLIP ViT-B/32 space; vectors are L2-normalized here.
 * One instance per process (see [get]); sessions are thread-safe for run().
 */
class Encoders private constructor(context: Context) {
  private val env = OrtEnvironment.getEnvironment()
  private val textSession: OrtSession
  private val imageSession: OrtSession
  private val tokenizer: WordPieceTokenizer

  init {
    val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
    textSession = env.createSession(assetFile(context, TEXT_MODEL).path, opts)
    imageSession = env.createSession(assetFile(context, IMAGE_MODEL).path, opts)
    tokenizer = WordPieceTokenizer(context.assets.open(VOCAB).bufferedReader(Charsets.UTF_8).readLines())
  }

  fun encodeText(text: String): FloatArray {
    val ids = tokenizer.encode(text)
    val shape = longArrayOf(1, ids.size.toLong())
    val idBuf = LongBuffer.wrap(LongArray(ids.size) { ids[it].toLong() })
    val maskBuf = LongBuffer.wrap(LongArray(ids.size) { 1L })
    OnnxTensor.createTensor(env, idBuf, shape).use { idT ->
      OnnxTensor.createTensor(env, maskBuf, shape).use { maskT ->
        textSession.run(mapOf("input_ids" to idT, "attention_mask" to maskT)).use { out ->
          @Suppress("UNCHECKED_CAST")
          return l2normalize((out[0].value as Array<FloatArray>)[0])
        }
      }
    }
  }

  /** [chw] = ClipPreprocess.process(...) output. */
  fun encodeImage(chw: FloatArray): FloatArray {
    val shape = longArrayOf(1, 3, ClipPreprocess.SIZE.toLong(), ClipPreprocess.SIZE.toLong())
    OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), shape).use { t ->
      imageSession.run(mapOf("pixel_values" to t)).use { out ->
        @Suppress("UNCHECKED_CAST")
        return l2normalize((out[0].value as Array<FloatArray>)[0])
      }
    }
  }

  companion object {
    const val TEXT_MODEL = "text_encoder_int8.onnx"
    const val IMAGE_MODEL = "image_encoder_int8.onnx"
    const val VOCAB = "vocab.txt"
    const val DIM = 512

    @Volatile private var instance: Encoders? = null

    fun get(context: Context): Encoders =
      instance ?: synchronized(this) { instance ?: Encoders(context.applicationContext).also { instance = it } }

    /** ONNX Runtime needs a file path (or a byte array); copy the uncompressed asset once to internal storage. */
    private fun assetFile(context: Context, name: String): File {
      val f = File(context.filesDir, name)
      val size = context.assets.openFd(name).use { it.length }
      if (!f.exists() || f.length() != size) {
        context.assets.open(name).use { input -> f.outputStream().use { input.copyTo(it, 1 shl 20) } }
      }
      return f
    }

    fun l2normalize(v: FloatArray): FloatArray {
      var s = 0.0
      for (x in v) s += x * x
      val n = sqrt(s).toFloat().coerceAtLeast(1e-12f)
      for (i in v.indices) v[i] /= n
      return v
    }
  }
}
