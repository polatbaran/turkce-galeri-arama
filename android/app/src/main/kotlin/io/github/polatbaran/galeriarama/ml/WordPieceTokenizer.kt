package io.github.polatbaran.galeriarama.ml

/**
 * Cased BERT WordPiece tokenizer, equivalent to the Hugging Face `tokenizers` pipeline of
 * distilbert-base-multilingual-cased as used by clip-ViT-B-32-multilingual-v1:
 *
 *  - BertNormalizer(clean_text = true, handle_chinese_chars = true, strip_accents = null, lowercase = false)
 *    -> with lowercase = false and strip_accents = null, accents are kept and no Unicode normalization is applied
 *  - BertPreTokenizer: split on whitespace, every punctuation character becomes its own token
 *  - WordPiece(unk = [UNK], prefix = "##", max_input_chars_per_word = 100), greedy longest match first
 *  - [CLS] ... [SEP], truncated to maxLength tokens in total
 *
 * Pure Kotlin (no Android API) so that it can be checked against the Python tokenizer in a JVM unit test.
 */
class WordPieceTokenizer(vocabLines: List<String>, private val maxLength: Int = 128) {
  private val vocab: Map<String, Int> = HashMap<String, Int>(vocabLines.size * 2).apply {
    vocabLines.forEachIndexed { i, t -> if (t.isNotEmpty() || i == 0) putIfAbsent(t, i) }
  }
  private val unkId = id("[UNK]")
  private val clsId = id("[CLS]")
  private val sepId = id("[SEP]")

  private fun id(token: String) = vocab[token] ?: error("token $token missing from vocab")

  /** Token ids including [CLS] and [SEP]; attention mask is all ones for a single sentence. */
  fun encode(text: String): IntArray {
    val ids = ArrayList<Int>()
    ids.add(clsId)
    for (word in preTokenize(normalize(text))) {
      wordPiece(word, ids)
      if (ids.size >= maxLength - 1) break
    }
    while (ids.size > maxLength - 1) ids.removeAt(ids.size - 1)
    ids.add(sepId)
    return ids.toIntArray()
  }

  // ------------------------------------------------------------------ normalizer

  private fun normalize(text: String): String {
    val sb = StringBuilder(text.length + 8)
    var i = 0
    while (i < text.length) {
      val cp = text.codePointAt(i)
      i += Character.charCount(cp)
      if (cp == 0 || cp == 0xFFFD || isControl(cp)) continue
      when {
        isWhitespace(cp) -> sb.append(' ')
        isChineseChar(cp) -> sb.append(' ').appendCodePoint(cp).append(' ')
        else -> sb.appendCodePoint(cp)
      }
    }
    return sb.toString()
  }

  // ------------------------------------------------------------------ pre-tokenizer

  private fun preTokenize(text: String): List<String> {
    val out = ArrayList<String>()
    val cur = StringBuilder()
    fun flush() {
      if (cur.isNotEmpty()) { out.add(cur.toString()); cur.setLength(0) }
    }
    var i = 0
    while (i < text.length) {
      val cp = text.codePointAt(i)
      i += Character.charCount(cp)
      when {
        isWhitespace(cp) -> flush()
        isPunctuation(cp) -> { flush(); out.add(String(Character.toChars(cp))) }
        else -> cur.appendCodePoint(cp)
      }
    }
    flush()
    return out
  }

  // ------------------------------------------------------------------ WordPiece

  private fun wordPiece(word: String, out: MutableList<Int>) {
    if (word.codePointCount(0, word.length) > MAX_CHARS_PER_WORD) { out.add(unkId); return }
    val pieces = ArrayList<Int>()
    var start = 0
    while (start < word.length) {
      var end = word.length
      var found = -1
      while (start < end) {
        val sub = (if (start > 0) "##" else "") + word.substring(start, end)
        val id = vocab[sub]
        if (id != null) { found = id; break }
        end = word.offsetByCodePoints(end, -1)
      }
      if (found < 0) { out.add(unkId); return }
      pieces.add(found)
      start = end
    }
    out.addAll(pieces)
  }

  companion object {
    private const val MAX_CHARS_PER_WORD = 100

    // Same character classes as tokenizers' bert normalizer / pre-tokenizer (Rust char predicates).
    private fun isWhitespace(cp: Int): Boolean =
      cp == ' '.code || cp == '\t'.code || cp == '\n'.code || cp == '\r'.code ||
        Character.getType(cp) == Character.SPACE_SEPARATOR.toInt() ||
        Character.isWhitespace(cp)

    private fun isControl(cp: Int): Boolean {
      if (cp == '\t'.code || cp == '\n'.code || cp == '\r'.code) return false
      return when (Character.getType(cp)) {
        Character.CONTROL.toInt(), Character.FORMAT.toInt(),
        Character.PRIVATE_USE.toInt(), Character.SURROGATE.toInt(), Character.UNASSIGNED.toInt() -> true
        else -> false
      }
    }

    private fun isPunctuation(cp: Int): Boolean {
      if ((cp in 33..47) || (cp in 58..64) || (cp in 91..96) || (cp in 123..126)) return true
      return when (Character.getType(cp)) {
        Character.CONNECTOR_PUNCTUATION.toInt(), Character.DASH_PUNCTUATION.toInt(),
        Character.START_PUNCTUATION.toInt(), Character.END_PUNCTUATION.toInt(),
        Character.INITIAL_QUOTE_PUNCTUATION.toInt(), Character.FINAL_QUOTE_PUNCTUATION.toInt(),
        Character.OTHER_PUNCTUATION.toInt() -> true
        else -> false
      }
    }

    private fun isChineseChar(cp: Int): Boolean =
      (cp in 0x4E00..0x9FFF) || (cp in 0x3400..0x4DBF) || (cp in 0x20000..0x2A6DF) ||
        (cp in 0x2A700..0x2B73F) || (cp in 0x2B740..0x2B81F) || (cp in 0x2B820..0x2CEAF) ||
        (cp in 0xF900..0xFAFF) || (cp in 0x2F800..0x2FA1F)
  }
}
