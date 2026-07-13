package com.chess.assistant.recognition

import android.content.Context
import android.graphics.*
import android.util.Log
import com.chess.assistant.model.ChessPiece
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.*

/**
 * Classifies Chinese Chess piece images.
 *
 * Uses two-stage matching:
 *  1. Synthetic templates (generated at init from rendered Chinese text)
 *  2. Real templates (saved from user corrections)
 *
 * Matching uses TM_CCOEFF_NORMED on binary thresholded images.
 */
class PieceClassifier(private val context: Context) {

    companion object {
        private const val TAG = "PieceClassifier"
        private const val TEMPLATES_DIR = "chess_templates"
        private const val TEMPLATE_SIZE = 48  // px — larger than before for better discrimination

        /** Minimum TM_CCOEFF_NORMED score to accept a match. */
        private const val MIN_MATCH_SCORE = 0.20

        // Character map: color → type → Chinese character
        private val CHAR_MAP = mapOf(
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.KING) to '帅',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.ADVISOR) to '仕',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.BISHOP) to '相',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.KNIGHT) to '马',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.ROOK) to '车',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.CANNON) to '炮',
            (ChessPiece.PieceColor.RED to ChessPiece.PieceType.PAWN) to '兵',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.KING) to '将',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.ADVISOR) to '士',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.BISHOP) to '象',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.KNIGHT) to '马',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.ROOK) to '車',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.CANNON) to '砲',
            (ChessPiece.PieceColor.BLACK to ChessPiece.PieceType.PAWN) to '卒'
        )
    }

    private val syntheticTemplates = mutableMapOf<String, Mat>()
    private val realTemplateCache = mutableMapOf<String, Mat>()

    init {
        generateSyntheticTemplates()
        loadRealTemplates()
    }

    // ========================================================================
    // Public API
    // ========================================================================

    /**
     * Classify a piece region image into a piece type.
     */
    fun classify(pieceRegion: Mat, color: ChessPiece.PieceColor): ChessPiece.PieceType? {
        val normalized = normalizePiece(pieceRegion) ?: return null

        // Try real templates first
        val realResult = match(normalized, color, realTemplateCache)
        if (realResult != null) return realResult

        // Try synthetic templates
        val synthResult = match(normalized, color, syntheticTemplates)
        return synthResult
    }

    /** Save a real template from user correction. */
    fun saveTemplate(pieceBitmap: Bitmap, type: ChessPiece.PieceType, color: ChessPiece.PieceColor) {
        val filename = "${color.name}_${type.name}.png"
        val dir = File(context.filesDir, TEMPLATES_DIR)
        if (!dir.exists()) dir.mkdirs()

        val file = File(dir, filename)
        try {
            FileOutputStream(file).use { fos ->
                pieceBitmap.compress(Bitmap.CompressFormat.PNG, 100, fos)
            }
            val mat = Mat()
            Utils.bitmapToMat(pieceBitmap, mat)
            val norm = normalizePiece(mat)
            if (norm != null) realTemplateCache["${color.name}_${type.name}"] = norm
            mat.release()
            Log.d(TAG, "Saved template: $filename")
        } catch (e: Exception) {
            Log.e(TAG, "Save template error: ${e.message}")
        }
    }

    fun clearTemplates() {
        File(context.filesDir, TEMPLATES_DIR).let {
            if (it.exists()) it.deleteRecursively()
        }
        realTemplateCache.clear()
    }

    val templateCount: Int get() = realTemplateCache.size

    // ========================================================================
    // Piece Normalization
    // ========================================================================

    /**
     * Normalize a piece image for matching.
     *
     * Steps:
     *  1. Crop center 60% to remove circular piece border
     *  2. Convert to grayscale
     *  3. CLAHE (contrast-limited adaptive histogram equalization) for
     *     lighting invariance
     *  4. Light blur
     *  5. Otsu threshold to get binary character strokes
     *  6. Resize to standard template size
     */
    private fun normalizePiece(pieceRegion: Mat): Mat? {
        val h = pieceRegion.rows()
        val w = pieceRegion.cols()
        if (h < 12 || w < 12) return null

        val gray = Mat()
        Imgproc.cvtColor(pieceRegion, gray, Imgproc.COLOR_BGR2GRAY)

        // Crop center 60% to exclude the circular piece border
        val margin = 0.20
        val cx = (w * margin).toInt()
        val cy = (h * margin).toInt()
        val cropW = (w * (1.0 - 2 * margin)).toInt().coerceIn(8, w)
        val cropH = (h * (1.0 - 2 * margin)).toInt().coerceIn(8, h)
        val center = Mat(gray, org.opencv.core.Rect(cx, cy, cropW, cropH))

        // CLAHE for local contrast enhancement (handles uneven lighting on pieces)
        val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
        val enhanced = Mat()
        clahe.apply(center, enhanced)

        // Light blur
        val blurred = Mat()
        Imgproc.GaussianBlur(enhanced, blurred, Size(3.0, 3.0), 0.0)

        // Otsu threshold — automatically picks the optimal threshold
        val binary = Mat()
        Imgproc.threshold(blurred, binary, 0.0, 255.0,
            Imgproc.THRESH_BINARY_INV or Imgproc.THRESH_OTSU)

        // Resize to standard template size
        val resized = Mat()
        Imgproc.resize(binary, resized, Size(TEMPLATE_SIZE.toDouble(), TEMPLATE_SIZE.toDouble()))

        center.release(); enhanced.release(); blurred.release(); gray.release()

        return resized
    }

    // ========================================================================
    // Template Matching
    // ========================================================================

    private fun match(
        charMat: Mat,
        color: ChessPiece.PieceColor,
        templates: Map<String, Mat>
    ): ChessPiece.PieceType? {
        if (templates.isEmpty()) return null

        var bestType: ChessPiece.PieceType? = null
        var bestScore = Double.NEGATIVE_INFINITY

        for (type in ChessPiece.PieceType.entries) {
            val key = "${color.name}_${type.name}"
            val template = templates[key] ?: continue

            val result = Mat()
            Imgproc.matchTemplate(charMat, template, result, Imgproc.TM_CCOEFF_NORMED)
            val score = result.get(0, 0)[0]
            result.release()

            if (score > bestScore) {
                bestScore = score
                bestType = type
            }
        }

        if (bestType != null && bestScore >= MIN_MATCH_SCORE) {
            Log.d(TAG, "Match $color $bestType score=%.3f".format(bestScore))
            return bestType
        }
        return null
    }

    // ========================================================================
    // Synthetic Template Generation
    // ========================================================================

    private fun generateSyntheticTemplates() {
        var count = 0
        for ((key, char) in CHAR_MAP) {
            val (color, type) = key
            val template = createSyntheticTemplate(char)
            if (template != null) {
                syntheticTemplates["${color.name}_${type.name}"] = template
                count++
            }
        }
        Log.d(TAG, "Generated $count synthetic templates")
    }

    /**
     * Render a Chinese character and produce a binary template mat.
     *
     * Uses a large bitmap (4x template size) for smooth anti-aliased
     * rendering, then downsamples to TEMPLATE_SIZE for matching.
     */
    private fun createSyntheticTemplate(char: Char): Mat? {
        val renderSize = TEMPLATE_SIZE * 4  // render at 4x for anti-aliasing
        val bitmap = Bitmap.createBitmap(renderSize, renderSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.WHITE)

        // Use SERIF typeface for a more traditional look
        val paint = Paint().apply {
            color = Color.BLACK
            isAntiAlias = true
            isDither = true
            isFakeBoldText = true
            isSubpixelText = true
            typeface = Typeface.create(Typeface.SERIF, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
            textSize = renderSize * 0.85f
        }

        val x = renderSize / 2f
        val y = renderSize / 2f - (paint.ascent() + paint.descent()) / 2f
        canvas.drawText(char.toString(), x, y, paint)

        // Convert to Mat
        val mat = Mat()
        Utils.bitmapToMat(bitmap, mat)
        val gray = Mat()
        Imgproc.cvtColor(mat, gray, Imgproc.COLOR_BGR2GRAY)

        // Otsu threshold (same as normalizePiece for consistency)
        val binary = Mat()
        Imgproc.threshold(gray, binary, 0.0, 255.0,
            Imgproc.THRESH_BINARY_INV or Imgproc.THRESH_OTSU)

        // Downscale to template size (aliasing creates the binary pattern)
        val resized = Mat()
        Imgproc.resize(binary, resized, Size(TEMPLATE_SIZE.toDouble(), TEMPLATE_SIZE.toDouble()),
            0.0, 0.0, Imgproc.INTER_AREA)

        // Re-threshold after downscale (resize introduces gray pixels)
        val finalBin = Mat()
        Imgproc.threshold(resized, finalBin, 128.0, 255.0, Imgproc.THRESH_BINARY_INV)

        mat.release(); gray.release(); binary.release(); resized.release()
        bitmap.recycle()

        return finalBin
    }

    // ========================================================================
    // Template I/O
    // ========================================================================

    private fun loadRealTemplates() {
        val dir = File(context.filesDir, TEMPLATES_DIR)
        if (!dir.exists() || !dir.isDirectory) return

        var count = 0
        for (file in dir.listFiles { f -> f.extension == "png" } ?: return) {
            try {
                val name = file.nameWithoutExtension
                val bitmap = BitmapFactory.decodeFile(file.absolutePath)
                if (bitmap != null) {
                    val mat = Mat()
                    Utils.bitmapToMat(bitmap, mat)
                    val norm = normalizePiece(mat)
                    if (norm != null) realTemplateCache[name] = norm
                    mat.release()
                }
                count++
            } catch (e: Exception) {
                Log.e(TAG, "Load template error: ${e.message}")
            }
        }
        Log.d(TAG, "Loaded $count real templates")
    }
}
