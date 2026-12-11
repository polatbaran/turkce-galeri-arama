package io.github.polatbaran.galeriarama.data

import android.content.ContentUris
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.MediaStore

class GalleryPhoto(val id: Long, val dateModified: Long) {
  val uri: Uri get() = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id)
}

/** A MediaStore bucket, i.e. the folder a photo is in ("Camera", "Screenshots", ...). */
data class Album(val id: String, val name: String, val count: Int)

object Gallery {
  private val BUCKET_ID = MediaStore.Images.Media.BUCKET_ID
  private val BUCKET_NAME = MediaStore.Images.Media.BUCKET_DISPLAY_NAME

  /** Albums with their photo counts, largest first. Needs only the photo read permission. */
  fun albums(context: Context): List<Album> {
    val counts = LinkedHashMap<String, Pair<String, Int>>()
    context.contentResolver.query(
      MediaStore.Images.Media.EXTERNAL_CONTENT_URI, arrayOf(BUCKET_ID, BUCKET_NAME), null, null, null,
    )?.use { c ->
      val idCol = c.getColumnIndexOrThrow(BUCKET_ID)
      val nameCol = c.getColumnIndexOrThrow(BUCKET_NAME)
      while (c.moveToNext()) {
        val id = c.getString(idCol) ?: continue
        val prev = counts[id]
        counts[id] = (prev?.first ?: c.getString(nameCol) ?: "(adsız)") to ((prev?.second ?: 0) + 1)
      }
    }
    return counts.map { (id, v) -> Album(id, v.first, v.second) }.sortedByDescending { it.count }
  }

  /** Newest first; at most [limit] photos (0 = all); only the given albums ([albumIds] empty = whole gallery). */
  fun list(context: Context, limit: Int, albumIds: Set<String> = emptySet()): List<GalleryPhoto> {
    val out = ArrayList<GalleryPhoto>()
    val proj = arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DATE_MODIFIED)
    val ids = albumIds.toList()
    val selection = if (ids.isEmpty()) null else "$BUCKET_ID IN (${ids.joinToString(",") { "?" }})"
    context.contentResolver.query(
      MediaStore.Images.Media.EXTERNAL_CONTENT_URI, proj, selection, ids.toTypedArray().takeIf { it.isNotEmpty() },
      "${MediaStore.Images.Media.DATE_ADDED} DESC, ${MediaStore.Images.Media._ID} DESC",
    )?.use { c ->
      val idCol = c.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
      val dCol = c.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_MODIFIED)
      while (c.moveToNext() && (limit <= 0 || out.size < limit)) out.add(GalleryPhoto(c.getLong(idCol), c.getLong(dCol)))
    }
    return out
  }

  /**
   * Decodes with EXIF orientation applied (ImageDecoder) and power-of-two subsampling that keeps the short side
   * >= 448 px, i.e. at least twice the 224 px CLIP input, before the exact bicubic resize in ClipPreprocess.
   * Subsampling is a speed/memory measure; it makes the input differ slightly from a full-resolution decode.
   */
  fun decodeForClip(context: Context, uri: Uri): Bitmap {
    val src = ImageDecoder.createSource(context.contentResolver, uri)
    return ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
      decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
      val short = minOf(info.size.width, info.size.height)
      var sample = 1
      while (short / (sample * 2) >= 448) sample *= 2
      decoder.setTargetSampleSize(sample)
    }.let { if (it.config == Bitmap.Config.ARGB_8888) it else it.copy(Bitmap.Config.ARGB_8888, false) }
  }
}
