package io.github.polatbaran.galeriarama.ui

import android.app.Application
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import androidx.work.WorkManager
import io.github.polatbaran.galeriarama.data.Album
import io.github.polatbaran.galeriarama.data.AlbumPrefs
import io.github.polatbaran.galeriarama.data.AppDatabase
import io.github.polatbaran.galeriarama.data.Gallery
import io.github.polatbaran.galeriarama.data.GalleryPhoto
import io.github.polatbaran.galeriarama.index.IndexWorker
import io.github.polatbaran.galeriarama.ml.Encoders
import io.github.polatbaran.galeriarama.search.SearchIndex
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class ResultItem(val uri: Uri, val score: Float)

data class UiState(
  val modelsReady: Boolean = false,
  val indexedCount: Int = 0,
  val indexing: Boolean = false,
  val progressDone: Int = 0,
  val progressTotal: Int = 0,
  val indexSummary: String? = null,
  val searching: Boolean = false,
  val results: List<ResultItem> = emptyList(),
  val timing: String? = null,
  val error: String? = null,
  val albums: List<Album> = emptyList(),
  /** Selected album ids; empty = whole gallery. */
  val selectedAlbums: Set<String> = emptySet(),
)

class MainViewModel(app: Application) : AndroidViewModel(app) {
  private val _state = MutableStateFlow(UiState())
  val state: StateFlow<UiState> = _state
  private var index: SearchIndex? = null
  private val dao = AppDatabase.get(app).photos()

  init {
    viewModelScope.launch {
      try {
        val t0 = SystemClock.elapsedRealtime()
        withContext(Dispatchers.Default) { Encoders.get(app) }
        Log.i(TAG, "models loaded in ${SystemClock.elapsedRealtime() - t0} ms")
        _state.update { it.copy(modelsReady = true) }
      } catch (e: Exception) {
        _state.update { it.copy(error = "Model yüklenemedi: $e") }
      }
    }
    viewModelScope.launch { reloadIndex() }
    viewModelScope.launch {
      WorkManager.getInstance(app).getWorkInfosForUniqueWorkFlow(IndexWorker.WORK_NAME).collect { infos ->
        val info = infos.firstOrNull() ?: return@collect
        when (info.state) {
          WorkInfo.State.RUNNING, WorkInfo.State.ENQUEUED -> _state.update {
            it.copy(indexing = true, progressDone = info.progress.getInt(IndexWorker.KEY_DONE, 0),
              progressTotal = info.progress.getInt(IndexWorker.KEY_TOTAL, 0))
          }
          WorkInfo.State.SUCCEEDED -> {
            _state.update { it.copy(indexing = false, indexSummary = info.outputData.getString(IndexWorker.KEY_SUMMARY)) }
            reloadIndex()
          }
          else -> _state.update { it.copy(indexing = false) }
        }
      }
    }
  }

  private suspend fun reloadIndex() {
    val idx = withContext(Dispatchers.IO) { SearchIndex(dao.all()) }
    index = idx
    _state.update { it.copy(indexedCount = idx.size) }
  }

  fun startIndexing() = IndexWorker.start(getApplication(), 0)

  /** Called once the photo permission is granted: album list and the saved choice (only albums that still exist). */
  fun loadAlbums() {
    viewModelScope.launch {
      val app = getApplication<Application>()
      val albums = withContext(Dispatchers.IO) { Gallery.albums(app) }
      val ids = albums.map { it.id }.toSet()
      _state.update { it.copy(albums = albums, selectedAlbums = AlbumPrefs.get(app).intersect(ids)) }
    }
  }

  fun setSelectedAlbums(ids: Set<String>) {
    AlbumPrefs.set(getApplication(), ids)
    _state.update { it.copy(selectedAlbums = ids) }
  }

  fun search(query: String, k: Int = 30) {
    val q = query.trim()
    val idx = index ?: return
    if (q.isEmpty() || !_state.value.modelsReady) return
    _state.update { it.copy(searching = true) }
    viewModelScope.launch {
      val (hits, timing) = withContext(Dispatchers.Default) {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val v = Encoders.get(getApplication()).encodeText(q)
        val t1 = SystemClock.elapsedRealtimeNanos()
        val h = idx.search(v, k)
        val t2 = SystemClock.elapsedRealtimeNanos()
        h to "metin kodlama ${(t1 - t0) / 1_000_000} ms · tarama ${(t2 - t1) / 1_000} µs (${idx.size} vektör)"
      }
      Log.i(TAG, "query \"$q\": $timing")
      _state.update {
        it.copy(searching = false, timing = timing,
          results = hits.map { h -> ResultItem(GalleryPhoto(h.mediaId, 0).uri, h.score) })
      }
    }
  }

  companion object { const val TAG = "GaleriSearch" }
}
