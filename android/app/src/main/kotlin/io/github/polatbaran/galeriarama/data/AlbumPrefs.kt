package io.github.polatbaran.galeriarama.data

import android.content.Context

/** The user's album choice for indexing, kept across app restarts. Empty set = whole gallery. */
object AlbumPrefs {
  private const val FILE = "settings"
  private const val KEY = "album_ids"

  fun get(context: Context): Set<String> =
    context.getSharedPreferences(FILE, Context.MODE_PRIVATE).getStringSet(KEY, emptySet())!!.toSet()

  fun set(context: Context, ids: Set<String>) {
    context.getSharedPreferences(FILE, Context.MODE_PRIVATE).edit().putStringSet(KEY, ids.toSet()).apply()
  }
}
