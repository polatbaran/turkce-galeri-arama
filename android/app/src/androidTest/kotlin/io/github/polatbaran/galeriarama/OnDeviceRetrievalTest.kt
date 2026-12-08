package io.github.polatbaran.galeriarama

import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.polatbaran.galeriarama.data.AppDatabase
import io.github.polatbaran.galeriarama.data.VectorCodec
import io.github.polatbaran.galeriarama.ml.Encoders
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Retrieval accuracy measured inside the app: XM3600 test-part Turkish captions as queries against the photos the
 * app itself indexed (Android JPEG decoding + subsampling + Kotlin preprocessing + int8 ONNX on the device).
 * Compare with ml/verify_parity.py "onnx_int8" on xm3600_test (PC, PIL decoding).
 *
 * Preconditions: the 2,600 XM3600 test photos are in the gallery and indexed by the app ("Tümü"); the query file
 * (ml/export_gallery.py manifest.json) is in androidTest assets as xm3600_manifest.json.
 * Run without uninstalling the app (its database is the input): adb shell am instrument -w -e class
 * io.github.polatbaran.galeriarama.OnDeviceRetrievalTest io.github.polatbaran.galeriarama.test/androidx.test.runner.AndroidJUnitRunner
 */
@RunWith(AndroidJUnit4::class)
class OnDeviceRetrievalTest {
  @Test
  fun xm3600TestPart() = runBlocking {
    val inst = InstrumentationRegistry.getInstrumentation()
    val ctx = inst.targetContext
    val manifest = JSONArray(inst.context.assets.open("xm3600_manifest.json").bufferedReader().readText())

    val nameById = HashMap<Long, String>()
    ctx.contentResolver.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
      arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME), null, null, null)?.use { c ->
      while (c.moveToNext()) nameById[c.getLong(0)] = c.getString(1)
    }
    val rows = AppDatabase.get(ctx).photos().all()
    val d = Encoders.DIM
    val mat = FloatArray(rows.size * d)
    val rowOfName = HashMap<String, Int>()
    rows.forEachIndexed { i, r ->
      VectorCodec.decodeInto(r.vector, mat, i * d)
      nameById[r.mediaId]?.let { rowOfName[it] = i }
    }

    val enc = Encoders.get(ctx)
    val ranks = ArrayList<Int>()
    var missing = 0
    var encodeNs = 0L
    val scores = FloatArray(rows.size)
    for (k in 0 until manifest.length()) {
      val item = manifest.getJSONObject(k)
      val gt = rowOfName[item.getString("file")]
      val caps = item.getJSONArray("captions_tr")
      if (gt == null) { missing += caps.length(); continue }
      for (j in 0 until caps.length()) {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val q = enc.encodeText(caps.getString(j).trim())
        encodeNs += SystemClock.elapsedRealtimeNanos() - t0
        for (i in rows.indices) {
          var s = 0f
          val o = i * d
          for (x in 0 until d) s += mat[o + x] * q[x]
          scores[i] = s
        }
        val g = scores[gt]
        var r = 0
        for (s in scores) if (s > g) r++
        ranks.add(r)
      }
    }
    val n = ranks.size.toDouble()
    fun recall(k: Int) = ranks.count { it < k } / n * 100
    val mrr = ranks.sumOf { 1.0 / (it + 1) } / n * 100
    val msg = "gallery=${rows.size} queries=${ranks.size} missingQueries=$missing " +
      "R@1=%.2f R@5=%.2f R@10=%.2f MRR=%.2f textEncode=%.1fms/query".format(
        recall(1), recall(5), recall(10), mrr, encodeNs / 1e6 / ranks.size)
    Log.i("GaleriEval", msg)
    inst.sendStatus(0, android.os.Bundle().apply { putString("stream", "GaleriEval: $msg\n") })
    assertTrue(ranks.isNotEmpty())
  }
}
