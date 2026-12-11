package io.github.polatbaran.galeriarama.index

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import io.github.polatbaran.galeriarama.data.AlbumPrefs
import io.github.polatbaran.galeriarama.data.AppDatabase
import io.github.polatbaran.galeriarama.data.Gallery
import io.github.polatbaran.galeriarama.data.PhotoEmbedding
import io.github.polatbaran.galeriarama.data.VectorCodec
import io.github.polatbaran.galeriarama.ml.ClipPreprocess
import io.github.polatbaran.galeriarama.ml.Encoders

/**
 * Incremental indexing: encodes photos that are new or modified since they were indexed, removes vectors of
 * photos that are gone or no longer in the selected albums. Image encoding happens only here, never at search time.
 */
class IndexWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
  override suspend fun doWork(): Result {
    val limit = inputData.getInt(KEY_LIMIT, 0)
    val dao = AppDatabase.get(applicationContext).photos()
    // Albums chosen by the user that still exist; none (or none left) means the whole gallery.
    val existing = Gallery.albums(applicationContext).map { it.id }.toSet()
    val albums = AlbumPrefs.get(applicationContext).intersect(existing)
    val photos = Gallery.list(applicationContext, limit, albums)
    val known = dao.idsAndDates().associate { it.mediaId to it.dateModified }
    val wanted = photos.map { it.id }.toHashSet()
    dao.delete(known.keys.filter { it !in wanted })
    val todo = photos.filter { known[it.id] != it.dateModified }

    val enc = Encoders.get(applicationContext)
    var decodeMs = 0L
    var preMs = 0L
    var modelMs = 0L
    var done = 0
    var failed = 0
    setProgress(workDataOf(KEY_DONE to 0, KEY_TOTAL to todo.size))
    for (p in todo) {
      if (isStopped) break
      try {
        val t0 = SystemClock.elapsedRealtime()
        val bmp = Gallery.decodeForClip(applicationContext, p.uri)
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
        bmp.recycle()
        val t1 = SystemClock.elapsedRealtime()
        val chw = ClipPreprocess.process(px, w, h)
        val t2 = SystemClock.elapsedRealtime()
        val v = enc.encodeImage(chw)
        val t3 = SystemClock.elapsedRealtime()
        dao.upsert(PhotoEmbedding(p.id, p.dateModified, VectorCodec.encode(v)))
        decodeMs += t1 - t0
        preMs += t2 - t1
        modelMs += t3 - t2
        done++
      } catch (e: Exception) {
        Log.w(TAG, "skip ${p.uri}: $e")
        failed++
      }
      if ((done + failed) % 5 == 0) setProgress(workDataOf(KEY_DONE to done + failed, KEY_TOTAL to todo.size))
    }
    val n = done.coerceAtLeast(1)
    Log.i(TAG, "indexed=$done failed=$failed decode=${decodeMs / n}ms preprocess=${preMs / n}ms " +
      "model=${modelMs / n}ms per image")
    val summary = if (todo.isEmpty()) "İndeks güncel: yeni ya da değişmiş fotoğraf yok."
    else "$done fotoğraf indekslendi" + (if (failed > 0) ", $failed atlandı" else "") +
      ". Görüntü başına: çözme ${decodeMs / n} ms, ön işleme ${preMs / n} ms, model ${modelMs / n} ms."
    return Result.success(workDataOf(KEY_SUMMARY to summary, KEY_DONE to done, KEY_TOTAL to todo.size))
  }

  companion object {
    const val TAG = "GaleriIndex"
    const val WORK_NAME = "index"
    const val KEY_LIMIT = "limit"
    const val KEY_DONE = "done"
    const val KEY_TOTAL = "total"
    const val KEY_SUMMARY = "summary"

    fun start(context: Context, limit: Int) {
      val req = OneTimeWorkRequestBuilder<IndexWorker>().setInputData(workDataOf(KEY_LIMIT to limit)).build()
      WorkManager.getInstance(context).enqueueUniqueWork(WORK_NAME, ExistingWorkPolicy.KEEP, req)
    }
  }
}
