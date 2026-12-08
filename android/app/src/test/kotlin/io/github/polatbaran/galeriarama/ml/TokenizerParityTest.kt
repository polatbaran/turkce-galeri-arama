package io.github.polatbaran.galeriarama.ml

import java.io.File
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Test

/**
 * The Kotlin tokenizer must produce exactly the token ids of the Python tokenizer.
 * Expected ids come from ml/make_android_fixtures.py; vocab.txt is copied into assets by the copyModels task.
 */
class TokenizerParityTest {
  @Test
  fun idsMatchPythonTokenizer() {
    val vocab = File("src/main/assets/vocab.txt").readLines(Charsets.UTF_8)
    val json = JSONObject(javaClass.getResource("/tokenizer_cases.json")!!.readText(Charsets.UTF_8))
    val tok = WordPieceTokenizer(vocab, json.getInt("max_length"))
    val cases = json.getJSONArray("cases")
    for (i in 0 until cases.length()) {
      val c = cases.getJSONObject(i)
      val exp = c.getJSONArray("ids").let { a -> IntArray(a.length()) { a.getInt(it) } }
      assertArrayEquals("case $i: \"${c.getString("text").take(60)}\"", exp, tok.encode(c.getString("text")))
    }
  }
}
