package com.chess.assistant.recognition

import android.graphics.Bitmap
import android.util.Log
import com.chess.assistant.model.ChessBoard
import com.chess.assistant.model.ChessPiece
import com.chess.assistant.model.FENConverter
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Main board recognition engine — v3 (2026-07).
 *
 * Pipeline:
 *  1. Downscale large images for speed
 *  2. Locate board via multiple methods (color segmentation, Canny, HoughLines)
 *  3. Perspective warp to get a canonical top-down view
 *  4. Compute 9×10 grid intersection points
 *  5. Detect pieces via edge-density + HSV color + template matching
 *  6. Build ChessBoard and FEN
 */
class BoardRecognizer(
    private val context: android.content.Context
) {
    companion object {
        private const val TAG = "BoardRecognizer"
        private const val BOARD_SIZE = 600       // px after perspective warp
        private const val BOARD_SIZE_HALF = BOARD_SIZE / 2
        private const val CELL_SIZE = BOARD_SIZE / 9  // ~67 px
        private const val HALF_CELL = CELL_SIZE / 2

        // Pre-processing
        private const val MAX_IMAGE_SIZE = 1600  // downscale long edge to this

        // ── Piece detection thresholds ──
        private const val PIECE_EDGE_RATIO = 0.12f   // min edge-pixel ratio to call "piece"
        private const val PIECE_RADIUS_RATIO = 0.42f  // piece radius relative to cell

        // ── HSV thresholds for red pieces ──
        private const val RED_HUE_LOW_MAX = 12.0
        private const val RED_HUE_HIGH_MIN = 150.0
        private const val RED_SAT_MIN = 40.0
        private const val RED_VAL_MIN = 35.0

        // ── HSV thresholds for black pieces ──
        private const val BLACK_VAL_MAX = 95.0
        private const val BLACK_SAT_MAX = 110.0

        // ── Template matching ──
        private const val MATCH_THRESHOLD = 0.25
        private const val MATCH_THRESHOLD_WEAK = 0.15
    }

    private val pieceClassifier = PieceClassifier(context)
    // Cached grid intersection points
    private var gridPoints: Array<Array<Point>>? = null

    /**
     * Result of board recognition.
     */
    data class RecognitionResult(
        val board: ChessBoard,
        val fen: String,
        val confidence: Float,
        val warpedBoard: Bitmap?,
        val unknownPositions: List<Pair<Int, Int>>
    )

    /**
     * Recognize the chess board from a camera image.
     */
    fun recognize(bitmap: Bitmap): RecognitionResult? {
        val startMs = System.currentTimeMillis()
        Log.d(TAG, "Starting board recognition, ${bitmap.width}x${bitmap.height}")

        val argbBitmap = if (bitmap.config != Bitmap.Config.ARGB_8888)
            bitmap.copy(Bitmap.Config.ARGB_8888, false) else bitmap

        val src = Mat()
        Utils.bitmapToMat(argbBitmap, src)

        // Convert to 3-channel BGR
        val bgrSrc: Mat = when (src.channels()) {
            4 -> { val bgr = Mat(); Imgproc.cvtColor(src, bgr, Imgproc.COLOR_BGRA2BGR); src.release(); bgr }
            1 -> { val bgr = Mat(); Imgproc.cvtColor(src, bgr, Imgproc.COLOR_GRAY2BGR); src.release(); bgr }
            else -> src
        }

        try {
            // Optional: downscale for performance
            val working = downscaleIfNeeded(bgrSrc)

            // Step 1: Find and warp board
            val warpedMat = findAndWarpBoard(working) ?: run {
                Log.w(TAG, "Failed to locate board")
                return null
            }

            // Build warped bitmap for display
            val warpedBitmap = Bitmap.createBitmap(
                warpedMat.cols(), warpedMat.rows(), Bitmap.Config.ARGB_8888
            )
            Utils.matToBitmap(warpedMat, warpedBitmap)

            // Step 2: Compute grid
            val intersections = computeGrid(warpedMat)

            // Step 3: Detect and classify pieces
            val board = ChessBoard()
            val unknownPositions = mutableListOf<Pair<Int, Int>>()
            var totalConfidence = 0f
            var pieceCount = 0

            for (row in 0 until 10) {
                for (col in 0 until 9) {
                    val piece = detectPieceAtCell(warpedMat, intersections[row][col], row, col)
                    if (piece != null) {
                        board.board[row][col] = piece.first
                        totalConfidence += piece.second
                        pieceCount++
                        if (piece.second < 0.2f) unknownPositions.add(Pair(row, col))
                    }
                }
            }

            val avgConf = if (pieceCount > 0) totalConfidence / pieceCount else 0f
            val fen = FENConverter.boardToFen(board)
            val elapsed = System.currentTimeMillis() - startMs
            Log.d(TAG, "Done: $pieceCount pieces, ${"%.1f".format(avgConf)} conf, ${elapsed}ms, FEN=$fen")

            return RecognitionResult(board, fen, avgConf, warpedBitmap, unknownPositions)

        } catch (e: Exception) {
            Log.e(TAG, "Recognition error", e)
            return null
        } finally {
            if (bgrSrc !== src) bgrSrc.release()
            if (argbBitmap !== bitmap) argbBitmap.recycle()
        }
    }

    // ========================================================================
    // Pre-processing
    // ========================================================================

    private fun downscaleIfNeeded(src: Mat): Mat {
        val h = src.rows()
        val w = src.cols()
        val longEdge = maxOf(w, h)
        if (longEdge <= MAX_IMAGE_SIZE) return src

        val scale = MAX_IMAGE_SIZE.toDouble() / longEdge
        val dst = Mat()
        Imgproc.resize(src, dst, Size((w * scale).toDouble(), (h * scale).toDouble()))
        src.release()
        Log.d(TAG, "Downscaled ${w}x${h} → ${dst.cols()}x${dst.rows()}")
        return dst
    }

    // ========================================================================
    // Step 1: Board Localization (multi-method)
    // ========================================================================

    private fun findAndWarpBoard(src: Mat): Mat? {
        // Method A: Color-based segmentation
        var result = findBoardByColor(src)
        if (result != null) { Log.d(TAG, "Board found via color segmentation"); return result }

        // Method B: Canny + contour
        result = findBoardByCanny(src)
        if (result != null) { Log.d(TAG, "Board found via Canny+contour"); return result }

        // Method C: Hough lines
        result = findBoardByHough(src)
        if (result != null) { Log.d(TAG, "Board found via HoughLines"); return result }

        // Fallback: full image
        Log.d(TAG, "Using full image as board")
        val warped = Mat()
        Imgproc.resize(src, warped, Size(BOARD_SIZE.toDouble(), BOARD_SIZE.toDouble()))
        return warped
    }

    /**
     * Method A: Color-based board detection.
     * Chinese chess boards are warm wood tones — segment via HSV inRange.
     */
    private fun findBoardByColor(src: Mat): Mat? {
        val hsv = Mat()
        val mask = Mat()
        try {
            Imgproc.cvtColor(src, hsv, Imgproc.COLOR_BGR2HSV)

            // Broad wood-color range (covers most natural wood + caramel boards)
            Core.inRange(hsv,
                Scalar(5.0, 25.0, 50.0),
                Scalar(40.0, 180.0, 240.0),
                mask)

            // Morphological close to fill small holes (grid lines, pieces)
            val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0))
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kernel)

            // Find largest contour
            val contours = ArrayList<MatOfPoint>()
            val hierarchy = Mat()
            Imgproc.findContours(mask, contours, hierarchy,
                Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val quad = findLargestQuadrilateral(contours, src.size())
            if (quad != null) {
                val corners = orderCorners(quad)
                val area = contourArea(quad)
                // Board should be at least 20% of image
                if (area > src.size().area() * 0.15) {
                    return warpPerspective(src, corners)
                }
            }
            return null
        } finally {
            hsv.release(); mask.release()
        }
    }

    /**
     * Method B: Canny edge detection + largest quadrilateral.
     */
    private fun findBoardByCanny(src: Mat): Mat? {
        val gray = Mat()
        val blurred = Mat()
        val edged = Mat()
        try {
            Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)

            // Adaptive Canny: compute median intensity and set thresholds relative to it
            val median = Core.mean(blurred).`val`[0]
            val low = maxOf(10.0, median * 0.4)
            val high = maxOf(30.0, median * 1.2)
            Imgproc.Canny(blurred, edged, low, high)

            // Dilate to close gaps
            val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
            Imgproc.dilate(edged, edged, kernel, Point(-1.0, -1.0), 2)

            val contours = ArrayList<MatOfPoint>()
            val hierarchy = Mat()
            Imgproc.findContours(edged, contours, hierarchy,
                Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val quad = findLargestQuadrilateral(contours, src.size())
            if (quad != null) {
                val corners = orderCorners(quad)
                return warpPerspective(src, corners)
            }
            return null
        } finally {
            gray.release(); blurred.release(); edged.release()
        }
    }

    /**
     * Method C: Hough line-based board detection.
     */
    private fun findBoardByHough(src: Mat): Mat? {
        val gray = Mat()
        val blurred = Mat()
        val edged = Mat()
        val lines = Mat()
        try {
            Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.GaussianBlur(gray, blurred, Size(3.0, 3.0), 0.0)
            Imgproc.Canny(blurred, edged, 30.0, 100.0)
            Imgproc.HoughLinesP(edged, lines, 1.0, Math.PI / 180.0,
                60, 40.0, 15.0)

            if (lines.rows() < 4) return null

            var minX = Double.MAX_VALUE; var minY = Double.MAX_VALUE
            var maxX = Double.MIN_VALUE; var maxY = Double.MIN_VALUE

            for (i in 0 until lines.rows()) {
                val d = lines.get(i, 0)
                minX = minOf(minX, d[0], d[2])
                minY = minOf(minY, d[1], d[3])
                maxX = maxOf(maxX, d[0], d[2])
                maxY = maxOf(maxY, d[1], d[3])
            }

            val boardW = maxX - minX; val boardH = maxY - minY
            val imgArea = src.size().area()
            val boardArea = boardW * boardH
            if (boardArea < imgArea * 0.15 || boardArea > imgArea * 1.1) return null

            val corners = listOf(Point(minX, minY), Point(maxX, minY),
                Point(maxX, maxY), Point(minX, maxY))
            return warpPerspective(src, corners)
        } finally {
            gray.release(); blurred.release(); edged.release(); lines.release()
        }
    }

    // ========================================================================
    // Quadrilateral helpers
    // ========================================================================

    private fun findLargestQuadrilateral(contours: List<MatOfPoint>, imgSize: Size): MatOfPoint2f? {
        var best: MatOfPoint2f? = null
        var maxArea = 0.0
        val minArea = imgSize.area() * 0.05

        for (cnt in contours) {
            val area = Imgproc.contourArea(cnt)
            if (area < minArea) continue

            val c2f = MatOfPoint2f(*cnt.toArray())
            val eps = 0.02 * Imgproc.arcLength(c2f, true)
            val approx = MatOfPoint2f()
            Imgproc.approxPolyDP(c2f, approx, eps, true)

            if (approx.toArray().size == 4 && area > maxArea) {
                val pts = approx.toArray()
                val poly = MatOfPoint(*pts.map { Point(it.x, it.y) }.toTypedArray())
                if (Imgproc.isContourConvex(poly)) {
                    maxArea = area; best = approx
                }
            }
        }
        return best
    }

    private fun contourArea(contour: MatOfPoint2f): Double {
        return Imgproc.contourArea(MatOfPoint(*contour.toArray().map { Point(it.x, it.y) }.toTypedArray()))
    }

    private fun orderCorners(contour: MatOfPoint2f): List<Point> {
        val corners = contour.toArray()
        val cx = corners.map { it.x }.average()
        val cy = corners.map { it.y }.average()
        val sorted = corners.sortedBy { Math.atan2(it.y - cy, it.x - cx) }
        val top = sorted.filter { it.y < cy }.sortedBy { it.x }
        val bottom = sorted.filter { it.y >= cy }.sortedByDescending { it.x }
        return listOf(top[0], top[1], bottom[0], bottom[1])
    }

    private fun warpPerspective(src: Mat, corners: List<Point>): Mat {
        val srcPts = MatOfPoint2f(*corners.toTypedArray())
        val dstPts = MatOfPoint2f(
            Point(0.0, 0.0), Point(BOARD_SIZE - 1.0, 0.0),
            Point(BOARD_SIZE - 1.0, BOARD_SIZE - 1.0), Point(0.0, BOARD_SIZE - 1.0))
        val transform = Imgproc.getPerspectiveTransform(srcPts, dstPts)
        val warped = Mat()
        Imgproc.warpPerspective(src, warped, transform,
            Size(BOARD_SIZE.toDouble(), BOARD_SIZE.toDouble()))
        srcPts.release(); dstPts.release(); transform.release()
        return warped
    }

    // ========================================================================
    // Step 2: Grid computation
    // ========================================================================

    private fun computeGrid(warped: Mat): Array<Array<Point>> {
        val w = warped.width().toDouble()
        val h = warped.height().toDouble()
        val cellW = w / 9.0
        val cellH = h / 10.0

        return Array(10) { row ->
            Array(9) { col ->
                Point(col * cellW + cellW / 2, row * cellH + cellH / 2)
            }
        }
    }

    // ========================================================================
    // Step 3: Piece detection at a single cell (edge-density + HSV + template)
    // ========================================================================

    private fun detectPieceAtCell(
        boardMat: Mat,
        intersection: Point,
        row: Int,
        col: Int
    ): Pair<ChessPiece, Float>? {
        val x = intersection.x.toInt()
        val y = intersection.y.toInt()
        val radius = (CELL_SIZE * PIECE_RADIUS_RATIO).toInt().coerceIn(8, HALF_CELL)

        // Extract cell ROI
        val roiX = (x - radius).coerceAtLeast(0)
        val roiY = (y - radius).coerceAtLeast(0)
        val roiW = (radius * 2).coerceAtMost(boardMat.width() - roiX)
        val roiH = (radius * 2).coerceAtMost(boardMat.height() - roiY)
        if (roiW < 8 || roiH < 8) return null

        val roiRect = org.opencv.core.Rect(roiX, roiY, roiW, roiH)
        val pieceRegion = Mat(boardMat, roiRect)

        try {
            // ── Step 3a: Edge-density test for piece presence ──
            // A piece creates edges (circle boundary + character strokes).
            // An empty board cell has few edges.
            val gray = Mat()
            Imgproc.cvtColor(pieceRegion, gray, Imgproc.COLOR_BGR2GRAY)

            val edges = Mat()
            Imgproc.Canny(gray, edges, 30.0, 100.0)

            val edgeCount = Core.countNonZero(edges)
            val totalPixels = roiW * roiH
            val edgeRatio = edgeCount.toFloat() / totalPixels

            edges.release()

            if (edgeRatio < PIECE_EDGE_RATIO) {
                // Not enough edges → empty intersection
                gray.release()
                return null
            }

            // ── Step 3b: Determine color via HSV in the center area ──
            val hsv = Mat()
            Imgproc.cvtColor(pieceRegion, hsv, Imgproc.COLOR_BGR2HSV)

            val (centerHsv, ringHsv) = hsvCenterRingMeans(hsv, radius)
            val hue = centerHsv[0]; val sat = centerHsv[1]; val vVal = centerHsv[2]
            val ringV = ringHsv[2]  // board brightness (for confidence)

            val isRed = (hue <= RED_HUE_LOW_MAX || hue >= RED_HUE_HIGH_MIN) &&
                        sat >= RED_SAT_MIN && vVal >= RED_VAL_MIN
            val isBlack = vVal <= BLACK_VAL_MAX ||
                          (vVal <= 130.0 && sat <= BLACK_SAT_MAX)

            val color: ChessPiece.PieceColor?
            var confidence: Float

            when {
                isRed -> {
                    color = ChessPiece.PieceColor.RED
                    val hueConf = if (hue <= RED_HUE_LOW_MAX) hue / RED_HUE_LOW_MAX
                                  else (180.0 - hue) / (180.0 - RED_HUE_HIGH_MIN)
                    confidence = (hueConf * 0.4 + sat / 255.0 * 0.3 + edgeRatio * 2.0 * 0.3)
                        .toFloat().coerceIn(0.1f, 1.0f)
                }
                isBlack -> {
                    color = ChessPiece.PieceColor.BLACK
                    confidence = ((1.0 - vVal / 255.0) * 0.4 + edgeRatio * 2.0 * 0.6)
                        .toFloat().coerceIn(0.1f, 1.0f)
                }
                else -> { color = null; confidence = 0f }
            }

            hsv.release(); gray.release()

            if (color == null) {
                Log.d(TAG, "Uncolored piece ($row,$col): HSV=(${hue.toInt()},${sat.toInt()},${vVal.toInt()}) ratio=$edgeRatio")
                return null
            }

            // ── Step 3c: Classify piece type ──
            val pieceType = classifyPiece(pieceRegion, color)
            if (pieceType == null) {
                Log.w(TAG, "Cannot classify $color piece at ($row,$col)")
                return null
            }

            val piece = ChessPiece(pieceType, color, row, col)
            return Pair(piece, confidence)

        } catch (e: Exception) {
            Log.e(TAG, "Error at ($row,$col): ${e.message}")
            return null
        } finally {
            pieceRegion.release()
        }
    }

    /**
     * Classify piece type — try real templates first, then synthetic,
     * then cross-color matching as last resort.
     */
    private fun classifyPiece(pieceRegion: Mat, color: ChessPiece.PieceColor): ChessPiece.PieceType? {
        // Try primary color first
        var type = pieceClassifier.classify(pieceRegion, color)
        if (type != null) return type

        // If primary color fails, try the other color (some pieces have similar characters)
        val otherColor = if (color == ChessPiece.PieceColor.RED)
            ChessPiece.PieceColor.BLACK else ChessPiece.PieceColor.RED
        type = pieceClassifier.classify(pieceRegion, otherColor)
        if (type != null) {
            // Found a match with the other color's templates — this can happen
            // for characters like 马/馬 which look similar for both colors.
            // Create a piece with the original (detected) color but matched type.
            Log.d(TAG, "Cross-color match: $otherColor → $type, but detected color=$color")
        }
        return type
    }

    /**
     * Compute mean HSV values for center and ring of the piece ROI.
     * Returns (centerHsvScalar, ringHsvScalar) where each scalar is (H, S, V).
     */
    private fun hsvCenterRingMeans(mat: Mat, radius: Int): Pair<DoubleArray, DoubleArray> {
        val h = mat.rows(); val w = mat.cols()
        val cx = w / 2.0; val cy = h / 2.0
        val innerR2 = (radius * 0.40).toDouble().let { it * it }
        val ringInnerR2 = (radius * 0.60).toDouble().let { it * it }
        val ringOuterR2 = (radius * 0.95).toDouble().let { it * it }.coerceAtMost(cx * cx + cy * cy)

        var cH = 0.0; var cS = 0.0; var cV = 0.0; var cN = 0
        var rH = 0.0; var rS = 0.0; var rV = 0.0; var rN = 0

        val buf = ByteArray(w * 3)
        for (y in 0 until h) {
            mat.get(y, 0, buf)
            val dy = y - cy
            for (x in 0 until w) {
                val dx = x - cx
                val d2 = dx * dx + dy * dy
                val idx = x * 3
                val hp = (buf[idx].toInt() and 0xFF).toDouble()
                val sp = (buf[idx + 1].toInt() and 0xFF).toDouble()
                val vp = (buf[idx + 2].toInt() and 0xFF).toDouble()

                if (d2 <= innerR2) {
                    cH += hp; cS += sp; cV += vp; cN++
                } else if (d2 >= ringInnerR2 && d2 <= ringOuterR2) {
                    rH += hp; rS += sp; rV += vp; rN++
                }
            }
        }

        val center = if (cN > 0) doubleArrayOf(cH/cN, cS/cN, cV/cN) else doubleArrayOf(0.0, 0.0, 0.0)
        val ring = if (rN > 0) doubleArrayOf(rH/rN, rS/rN, rV/rN) else doubleArrayOf(0.0, 0.0, 0.0)
        return Pair(center, ring)
    }

    // ========================================================================
    // Legacy: recognizeByPosition (used by CorrectionActivity)
    // ========================================================================

    fun recognizeByPosition(
        warpedMat: Mat,
        positions: List<Triple<Int, Int, ChessPiece.PieceColor>>
    ): ChessBoard? {
        val board = ChessBoard()
        for ((row, col, _) in positions) {
            val point = Point(col * CELL_SIZE + CELL_SIZE / 2.0,
                row * CELL_SIZE + CELL_SIZE / 2.0)
            val detected = detectPieceAtCell(warpedMat, point, row, col)
            if (detected != null) board.board[row][col] = detected.first
        }
        return board
    }
}
