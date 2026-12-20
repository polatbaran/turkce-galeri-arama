package io.github.polatbaran.galeriarama.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.clickable
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.TextButton
import androidx.compose.runtime.LaunchedEffect
import io.github.polatbaran.galeriarama.data.Album
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import coil3.compose.AsyncImage

private val READ_PERMISSION =
  if (Build.VERSION.SDK_INT >= 33) Manifest.permission.READ_MEDIA_IMAGES else Manifest.permission.READ_EXTERNAL_STORAGE

@Composable
fun MainScreen(vm: MainViewModel = viewModel()) {
  val s by vm.state.collectAsState()
  val ctx = LocalContext.current
  var granted by remember {
    mutableStateOf(ContextCompat.checkSelfPermission(ctx, READ_PERMISSION) == PackageManager.PERMISSION_GRANTED)
  }
  val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
  var query by rememberSaveable { mutableStateOf("") }
  val keyboard = LocalSoftwareKeyboardController.current
  var showAlbums by remember { mutableStateOf(false) }
  LaunchedEffect(granted) { if (granted) vm.loadAlbums() }

  Column(Modifier.fillMaxSize().safeDrawingPadding().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text("Galeride Türkçe arama", style = MaterialTheme.typography.titleLarge)
    s.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }

    if (!granted) {
      Text("Fotoğrafları indekslemek için galeri izni gerekiyor.")
      Button(onClick = { launcher.launch(READ_PERMISSION) }) { Text("İzin ver") }
      return@Column
    }

    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
      Text("İndeks: ${s.indexedCount} fotoğraf", Modifier.weight(1f))
      OutlinedButton(enabled = !s.indexing, onClick = { vm.loadAlbums(); showAlbums = true }) { Text("Albümler") }
      OutlinedButton(enabled = !s.indexing && s.modelsReady, onClick = { vm.startIndexing() }) { Text("İndeksle") }
    }
    Text("Kaynak: " + sourceText(s.albums, s.selectedAlbums), style = MaterialTheme.typography.bodySmall)
    if (showAlbums) {
      AlbumDialog(s.albums, s.selectedAlbums, onDismiss = { showAlbums = false },
        onConfirm = { vm.setSelectedAlbums(it); showAlbums = false })
    }
    if (!s.modelsReady && s.error == null) Text("Modeller yükleniyor…")
    if (s.indexing) {
      val frac = if (s.progressTotal > 0) s.progressDone.toFloat() / s.progressTotal else 0f
      LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
      Text("İndeksleniyor: ${s.progressDone} / ${s.progressTotal}", style = MaterialTheme.typography.bodySmall)
    }
    s.indexSummary?.let { Text(it, style = MaterialTheme.typography.bodySmall) }

    OutlinedTextField(
      value = query, onValueChange = { query = it }, modifier = Modifier.fillMaxWidth(), singleLine = true,
      placeholder = { Text("ör. sahilde gün batımı") },
      keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
      keyboardActions = KeyboardActions(onSearch = { keyboard?.hide(); vm.search(query) }),
    )
    Button(enabled = s.modelsReady && s.indexedCount > 0 && !s.searching, onClick = { keyboard?.hide(); vm.search(query) }) {
      Text("Ara")
    }
    s.timing?.let { Text(it, style = MaterialTheme.typography.bodySmall) }

    // a new result list starts at the top, not at the previous search's scroll position
    val gridState = rememberLazyGridState()
    LaunchedEffect(s.results) { gridState.scrollToItem(0) }
    LazyVerticalGrid(state = gridState, columns = GridCells.Fixed(3), horizontalArrangement = Arrangement.spacedBy(4.dp),
      verticalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxSize()) {
      itemsIndexed(s.results, key = { _, r -> r.uri.toString() }) { i, r ->
        Box(Modifier.aspectRatio(1f)) {
          AsyncImage(model = r.uri, contentDescription = null, contentScale = ContentScale.Crop,
            modifier = Modifier.fillMaxSize())
          Text("${i + 1} · %.3f".format(r.score), color = Color.White, style = MaterialTheme.typography.labelSmall,
            modifier = Modifier.align(Alignment.BottomStart).background(Color(0x99000000)).padding(2.dp))
        }
      }
    }
  }
}

private fun sourceText(albums: List<Album>, selected: Set<String>): String {
  if (selected.isEmpty()) return "tüm galeri"
  val names = albums.filter { it.id in selected }.map { it.name }
  return if (names.size <= 2) names.joinToString(", ") else "${names.size} albüm seçili"
}

/** Checkbox list of albums. Nothing ticked = whole gallery. */
@Composable
private fun AlbumDialog(albums: List<Album>, selected: Set<String>, onDismiss: () -> Unit,
                        onConfirm: (Set<String>) -> Unit) {
  var picked by remember { mutableStateOf(selected) }
  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("İndekslenecek albümler") },
    text = {
      Column {
        Text("Hiçbiri seçilmezse tüm galeri indekslenir. Seçimden çıkarılan albümlerin fotoğrafları bir sonraki " +
          "indekslemede indeksten silinir.", style = MaterialTheme.typography.bodySmall)
        LazyColumn(Modifier.heightIn(max = 360.dp)) {
          items(albums, key = { it.id }) { a ->
            Row(Modifier.fillMaxWidth().clickable { picked = if (a.id in picked) picked - a.id else picked + a.id },
              verticalAlignment = Alignment.CenterVertically) {
              Checkbox(checked = a.id in picked, onCheckedChange = null)
              Text("${a.name} (${a.count})")
            }
          }
        }
      }
    },
    confirmButton = { TextButton(onClick = { onConfirm(picked) }) { Text("Tamam") } },
    dismissButton = {
      Row {
        TextButton(onClick = { picked = emptySet() }) { Text("Tüm galeri") }
        TextButton(onClick = onDismiss) { Text("İptal") }
      }
    },
  )
}
