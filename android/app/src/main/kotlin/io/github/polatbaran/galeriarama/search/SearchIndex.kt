package io.github.polatbaran.galeriarama.search

import io.github.polatbaran.galeriarama.data.PhotoEmbedding
import io.github.polatbaran.galeriarama.data.VectorCodec
import io.github.polatbaran.galeriarama.ml.Encoders

class Hit(val mediaId: Long, val score: Float)

/**
 * All photo vectors in one contiguous row-major FloatArray (n x 512). Vectors are L2-normalized, so the
 * cosine similarity is the dot product. Exhaustive scan + partial top-K selection.
 */
class SearchIndex(rows: List<PhotoEmbedding>) {
  private val ids = LongArray(rows.size) { rows[it].mediaId }
  private val mat = FloatArray(rows.size * Encoders.DIM).also { m ->
    rows.forEachIndexed { i, r -> VectorCodec.decodeInto(r.vector, m, i * Encoders.DIM) }
  }
  val size: Int get() = ids.size

  fun search(q: FloatArray, k: Int): List<Hit> {
    val d = Encoders.DIM
    val scores = FloatArray(ids.size)
    for (i in ids.indices) {
      var s = 0f
      val o = i * d
      for (j in 0 until d) s += mat[o + j] * q[j]
      scores[i] = s
    }
    // min-heap of size k
    val heap = java.util.PriorityQueue<Int>(k + 1, compareBy { scores[it] })
    for (i in scores.indices) {
      heap.add(i)
      if (heap.size > k) heap.poll()
    }
    return heap.sortedByDescending { scores[it] }.map { Hit(ids[it], scores[it]) }
  }
}
