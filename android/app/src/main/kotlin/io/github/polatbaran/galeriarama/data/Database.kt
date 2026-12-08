package io.github.polatbaran.galeriarama.data

import android.content.Context
import androidx.room.Dao
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** One indexed photo: MediaStore id, its DATE_MODIFIED (to detect edits) and the L2-normalized 512-d vector. */
@Entity(tableName = "photo_embedding")
class PhotoEmbedding(
  @PrimaryKey val mediaId: Long,
  val dateModified: Long,
  val vector: ByteArray, // 512 float32, little endian
)

class IdAndDate(val mediaId: Long, val dateModified: Long)

@Dao
interface PhotoEmbeddingDao {
  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(e: PhotoEmbedding)

  @Query("SELECT mediaId, dateModified FROM photo_embedding")
  suspend fun idsAndDates(): List<IdAndDate>

  @Query("SELECT * FROM photo_embedding")
  suspend fun all(): List<PhotoEmbedding>

  @Query("SELECT COUNT(*) FROM photo_embedding")
  suspend fun count(): Int

  @Query("DELETE FROM photo_embedding WHERE mediaId IN (:ids)")
  suspend fun delete(ids: List<Long>)

  @Query("DELETE FROM photo_embedding")
  suspend fun clear()
}

@androidx.room.Database(entities = [PhotoEmbedding::class], version = 1, exportSchema = false)
abstract class AppDatabase : RoomDatabase() {
  abstract fun photos(): PhotoEmbeddingDao

  companion object {
    @Volatile private var instance: AppDatabase? = null

    fun get(context: Context): AppDatabase = instance ?: synchronized(this) {
      instance ?: Room.databaseBuilder(context.applicationContext, AppDatabase::class.java, "galeri.db")
        .build().also { instance = it }
    }
  }
}

object VectorCodec {
  fun encode(v: FloatArray): ByteArray =
    ByteBuffer.allocate(v.size * 4).order(ByteOrder.LITTLE_ENDIAN).apply { asFloatBuffer().put(v) }.array()

  fun decodeInto(b: ByteArray, dst: FloatArray, offset: Int) {
    ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(dst, offset, b.size / 4)
  }
}
