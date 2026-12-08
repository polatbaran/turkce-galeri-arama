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

object Gallery {
  /** Newest first; at most [limit] photos (0 = all). */
  fun list(context: Context, limit: Int): List<GalleryPhoto> {
    val out = ArrayList<GalleryPhoto>()
    val proj = arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DATE_MODIFIED)
    context.contentResolver.query(
      MediaStore.Images.Media.EXTERNAL_CONTENT_URI, proj, null, null,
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
