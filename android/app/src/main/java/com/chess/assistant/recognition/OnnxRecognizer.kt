package com.chess.assistant.recognition

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.chess.assistant.model.ChessBoard
import com.chess.assistant.model.ChessPiece
import com.chess.assistant.model.FENConverter
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * ONNX-based board recognition ported from the PC bridge pipeline.
 *
 * Pipeline:
 *  1. RTMPose model detects 4 board corners (A0, A8, J0, J8)
 *  2. Perspective transform → canonical 450×500 top-down view
 *  3. Swin Transformer classifier → 90×16 class logits → FEN string
 *
 * Usage:
 *   val recognizer = OnnxRecognizer(context)
 *   val result = recognizer.recognize(bitmap)
 *   recognizer.release()  // must call when done
 */
class OnnxRecognizer(private val context: Context) {

    companion object {
        private const val TAG = "OnnxRecognizer"

        // RTMPose params
        private const val POSE_INPUT_SIZE = 256
        private const val POSE_PADDING = 1.25f

        // Swin Classifier params
        private const val CLASSIFIER_CROP_W = 400
        private const val CLASSIFIER_CROP_H = 450
        private const val CLASSIFIER_INPUT_W = 280
        private const val CLASSIFIER_INPUT_H = 315

        // Perspective transform output
        private const val WARP_W = 450
        private const val WARP_H = 500
        private const val WARP_PADDING = 50

        // ImageNet normalization
        private val IMAGENET_MEAN = floatArrayOf(123.675f, 116.28f, 103.53f)
        private val IMAGENET_STD = floatArrayOf(58.395f, 57.12f, 57.375f)

        // 16 output classes (same order as Python)
        private val CLASS_NAMES = arrayOf(
            '.', 'x',   // 0: empty, 1: other
            'K', 'A', 'B', 'N', 'R', 'C', 'P',  // 2-8: red pieces
            'k', 'a', 'b', 'n', 'r', 'c', 'p'   // 9-15: black pieces
        )

        const val RED_KING = 2
        const val RED_ROOK = 6
        const val BLACK_KING = 9
        const val BLACK_ROOK = 13
    }

    data class RecognitionResult(
        val board: ChessBoard,
        val fen: String,
        val confidence: Float,
        val warpedBitmap: Bitmap?
    )

    // ONNX environment — shared across all sessions
    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()

    // ONNX sessions — loaded lazily
    private var poseSession: OrtSession? = null
    private var classifierSession: OrtSession? = null

    // Model names read from assets
    private var poseInputName: String = "input"
    private var classifierInputName: String = "input"

    // Cache for pose output names
    private var poseOutputNames: List<String> = emptyList()

    private var loaded = false

    /**
     * Load both ONNX models from assets.
     */
    fun load() {
        if (loaded) return
        try {
            val startMs = System.currentTimeMillis()
            Log.d(TAG, "Loading ONNX models from assets...")

            // Load RTMPose model
            context.assets.open("models/4_v6-0301.onnx").use { stream ->
                val bytes = stream.readBytes()
                val options = OrtSession.SessionOptions()
                poseSession = ortEnv.createSession(bytes, options)
                poseInputName = poseSession!!.inputNames.iterator().next()
                poseOutputNames = poseSession!!.outputNames.toList()
                Log.d(TAG, "RTMPose loaded: input=$poseInputName, outputs=$poseOutputNames")
            }

            // Load Swin Classifier model
            context.assets.open("models/nano_v3-0319.onnx").use { stream ->
                val bytes = stream.readBytes()
                val options = OrtSession.SessionOptions()
                classifierSession = ortEnv.createSession(bytes, options)
                classifierInputName = classifierSession!!.inputNames.iterator().next()
                Log.d(TAG, "Swin Classifier loaded: input=$classifierInputName")
            }

            loaded = true
            val elapsed = System.currentTimeMillis() - startMs
            Log.d(TAG, "ONNX models loaded in ${elapsed}ms")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load ONNX models", e)
            throw e
        }
    }

    /**
     * Recognize a Chinese Chess board from a bitmap.
     * Must call load() first.
     */
    fun recognize(bitmap: Bitmap): RecognitionResult? {
        if (!loaded) throw IllegalStateException("Call load() first")
        val startMs = System.currentTimeMillis()
        Log.d(TAG, "Starting ONNX recognition, ${bitmap.width}x${bitmap.height}")

        // --- Convert Bitmap to OpenCV Mat (BGR) ---
        val argb = if (bitmap.config != Bitmap.Config.ARGB_8888)
            bitmap.copy(Bitmap.Config.ARGB_8888, false) else bitmap

        val srcRgba = Mat()
        Utils.bitmapToMat(argb, srcRgba)

        val src = Mat()
        Imgproc.cvtColor(srcRgba, src, Imgproc.COLOR_RGBA2BGR)
        srcRgba.release()
        if (argb !== bitmap) argb.recycle()

        try {
            // --- Step 1: Detect board corners with RTMPose ---
            val keypoints = detectCorners(src) ?: run {
                Log.w(TAG, "RTMPose corner detection failed")
                return null
            }
            Log.d(TAG, "Corners: A0=(${keypoints[0].x},${keypoints[0].y}), " +
                    "A8=(${keypoints[1].x},${keypoints[1].y}), " +
                    "J0=(${keypoints[2].x},${keypoints[2].y}), " +
                    "J8=(${keypoints[3].x},${keypoints[3].y})")

            // --- Step 2: Perspective transform ---
            val srcCorners = arrayOf(
                Point(keypoints[0].x.toDouble(), keypoints[0].y.toDouble()),  // A0: top-left
                Point(keypoints[1].x.toDouble(), keypoints[1].y.toDouble()),  // A8: top-right
                Point(keypoints[2].x.toDouble(), keypoints[2].y.toDouble()),  // J0: bottom-left
                Point(keypoints[3].x.toDouble(), keypoints[3].y.toDouble()),  // J8: bottom-right
            )
            val warped = warpBoard(src, srcCorners) ?: run {
                Log.w(TAG, "Perspective warp failed")
                return null
            }

            // Build warped bitmap for display
            val warpedRgb = Mat()
            Imgproc.cvtColor(warped, warpedRgb, Imgproc.COLOR_BGR2RGB)
            val warpedBitmap = Bitmap.createBitmap(
                warpedRgb.cols(), warpedRgb.rows(), Bitmap.Config.ARGB_8888
            )
            Utils.matToBitmap(warpedRgb, warpedBitmap)
            warpedRgb.release()

            // --- Step 3: Classify all 90 cells with Swin Transformer ---
            val layout = classifyCells(warped)

            // --- Step 4: Build board and FEN ---
            val board = ChessBoard()
            var totalConf = 0f
            var pieceCount = 0

            for (row in 0 until 10) {
                for (col in 0 until 9) {
                    val ch = layout[row][col].char
                    val conf = layout[row][col].confidence
                    if (ch == '.' || ch == 'x') continue

                    // Convert character to piece
                    val piece = fenCharToPiece(ch, row, col)
                    if (piece != null) {
                        board.board[row][col] = piece
                        totalConf += conf
                        pieceCount++
                    }
                }
            }

            val avgConf = if (pieceCount > 0) totalConf / pieceCount else 0f
            val fen = FENConverter.boardToFen(board)
            val elapsed = System.currentTimeMillis() - startMs
            Log.d(TAG, "Recognition done: $pieceCount pieces, ${"%.2f".format(avgConf)} conf, ${elapsed}ms")
            Log.d(TAG, "FEN: $fen")
            Log.d(TAG, "Side to move: ${board.sideToMove} (verify this is correct!)")

            return RecognitionResult(board, fen, avgConf, warpedBitmap)

        } catch (e: Exception) {
            Log.e(TAG, "Recognition error", e)
            return null
        } finally {
            src.release()
        }
    }

    /**
     * Release all ONNX sessions and free memory.
     */
    fun release() {
        try {
            poseSession?.close()
            poseSession = null
            classifierSession?.close()
            classifierSession = null
            loaded = false
            Log.d(TAG, "ONNX models released")
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing ONNX models", e)
        }
    }

    // ========================================================================
    // Step 1: RTMPose Corner Detection
    // ========================================================================

    private data class Keypoint(val x: Float, val y: Float)

    private fun detectCorners(bgrImage: Mat): Array<Keypoint>? {
        val h = bgrImage.rows().toFloat()
        val w = bgrImage.cols().toFloat()

        // bbox = full image
        val center = floatArrayOf(w / 2f, h / 2f)
        val scale = floatArrayOf(w * POSE_PADDING, h * POSE_PADDING)

        // Affine warp → 256×256
        val warpMat = getAffineMatrix(center, scale, 0f, POSE_INPUT_SIZE, POSE_INPUT_SIZE)
        val cropped = Mat()
        Imgproc.warpAffine(bgrImage, cropped, warpMat,
            Size(POSE_INPUT_SIZE.toDouble(), POSE_INPUT_SIZE.toDouble()),
            Imgproc.INTER_LINEAR)

        // Convert to RGB and normalize
        val rgb = Mat()
        Imgproc.cvtColor(cropped, rgb, Imgproc.COLOR_BGR2RGB)
        cropped.release()

        // Normalize: (pixel - mean) / std
        val inputBuffer = normalizeToBuffer(rgb, POSE_INPUT_SIZE, POSE_INPUT_SIZE)

        val shape = longArrayOf(1, 3, POSE_INPUT_SIZE.toLong(), POSE_INPUT_SIZE.toLong())
        val inputTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputBuffer), shape)
        val runResults = poseSession!!.run(mapOf(poseInputName to inputTensor))
        inputTensor.close()

        // Parse outputs — simcc_x and simcc_y
        val simccX = readTensor3D(runResults.get(poseOutputNames[0]).get() as OnnxTensor)
        val simccY = readTensor3D(runResults.get(poseOutputNames[1]).get() as OnnxTensor)

        // Close result tensors
        runResults.close()

        // Get keypoints from simcc (soft-argmax via location of max)
        val numKeypoints = simccX.size
        val rawKeypoints = Array(numKeypoints) { Keypoint(0f, 0f) }

        for (i in 0 until numKeypoints) {
            val rowX = simccX[i]
            val rowY = simccY[i]

            var maxX = 0f
            var maxXi = 0
            var maxY = 0f
            var maxYi = 0

            for (j in rowX.indices) {
                if (rowX[j] > maxX) { maxX = rowX[j]; maxXi = j }
            }
            for (j in rowY.indices) {
                if (rowY[j] > maxY) { maxY = rowY[j]; maxYi = j }
            }

            val xNorm = maxXi.toFloat() / (POSE_INPUT_SIZE * 2)
            val yNorm = maxYi.toFloat() / (POSE_INPUT_SIZE * 2)
            rawKeypoints[i] = Keypoint(xNorm, yNorm)
        }

        // Transform keypoints back to original image coordinates
        val invWarpMat = getAffineMatrix(center, scale, 0f, POSE_INPUT_SIZE, POSE_INPUT_SIZE, inv = true)
        return transformKeypointsBack(rawKeypoints, invWarpMat)
    }

    /**
     * Build 2×3 affine matrix matching Python's get_warp_matrix exactly.
     *
     * Maps 3 source points (center, center+src_dir, 3rd_point) to
     * 3 dest points (output_center, output_center+dst_dir, 3rd_point),
     * where the 3rd point is the perpendicular to dir (fix_aspect_ratio=true).
     */
    private fun getAffineMatrix(
        center: FloatArray,
        scale: FloatArray,
        rot: Float,
        outputW: Int,
        outputH: Int,
        inv: Boolean = false
    ): Mat {
        val srcW = scale[0]
        val srcH = scale[1]
        val dstW = outputW.toFloat()
        val dstH = outputH.toFloat()

        val rotRad = Math.toRadians(rot.toDouble()).toFloat()
        val cosR = kotlin.math.cos(rotRad)
        val sinR = kotlin.math.sin(rotRad)

        // src_dir = rotate([-0.5*srcW, 0]) by rotRad
        val srcDirX = -0.5f * srcW * cosR - 0f * sinR
        val srcDirY = -0.5f * srcW * sinR + 0f * cosR

        // dst_dir = [-0.5*dstW, 0]
        val dstDirX = -0.5f * dstW
        val dstDirY = 0f

        // --- Three src points ---
        // src[0] = center
        // src[1] = center + src_dir
        // src[2] = _get_3rd_point(src[0], src[1]):
        //   direction = src[0] - src[1] = -(src_dir)
        //   return src[1] + [-direction.y, direction.x]
        //         = center + src_dir + [srcDirY, -srcDirX]
        val src0 = Point(center[0].toDouble(), center[1].toDouble())
        val src1 = Point((center[0] + srcDirX).toDouble(), (center[1] + srcDirY).toDouble())
        val src2 = Point(
            (center[0] + srcDirX + srcDirY).toDouble(),
            (center[1] + srcDirY - srcDirX).toDouble()
        )

        // --- Three dst points ---
        // dst[0] = [dstW*0.5, dstH*0.5]
        // dst[1] = [dstW*0.5, dstH*0.5] + dst_dir
        // dst[2] = _get_3rd_point(dst[0], dst[1]):
        val dst0 = Point((dstW * 0.5).toDouble(), (dstH * 0.5).toDouble())
        val dst1 = Point((dstW * 0.5 + dstDirX).toDouble(), (dstH * 0.5 + dstDirY).toDouble())
        val dst2 = Point(
            (dstW * 0.5 + dstDirX + dstDirY).toDouble(),
            (dstH * 0.5 + dstDirY - dstDirX).toDouble()
        )

        val srcPoints = MatOfPoint2f(src0, src1, src2)
        val dstPoints = MatOfPoint2f(dst0, dst1, dst2)

        return if (inv) {
            Imgproc.getAffineTransform(dstPoints, srcPoints)
        } else {
            Imgproc.getAffineTransform(srcPoints, dstPoints)
        }
    }

    private fun transformKeypointsBack(keypoints: Array<Keypoint>, invWarpMat: Mat): Array<Keypoint> {
        // Convert normalized coords to pixel coords in warped space
        // keypoint values are in [0, 1) range (from argmax / (input_w * 2))
        // Multiply by input_size (= POSE_INPUT_SIZE) to get pixel coords in warped image
        val pts = MatOfPoint2f()
        val ptsList = keypoints.map { kp ->
            Point((kp.x * POSE_INPUT_SIZE).toDouble(), (kp.y * POSE_INPUT_SIZE).toDouble())
        }
        pts.fromArray(*ptsList.toTypedArray())

        // Apply inverse affine transform to map back to original image
        val result = MatOfPoint2f()
        Core.transform(pts, result, invWarpMat)

        return result.toArray().map { p -> Keypoint(p.x.toFloat(), p.y.toFloat()) }.toTypedArray()
    }

    // ========================================================================
    // Step 2: Perspective Transform
    // ========================================================================

    private fun warpBoard(src: Mat, corners: Array<Point>): Mat? {
        val srcMat = MatOfPoint2f(*corners)
        val padding = WARP_PADDING.toDouble()
        val dstMat = MatOfPoint2f(
            Point(padding, padding),
            Point((WARP_W - padding).toDouble(), padding),
            Point(padding, (WARP_H - padding).toDouble()),
            Point((WARP_W - padding).toDouble(), (WARP_H - padding).toDouble())
        )

        val transform = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        val warped = Mat()
        Imgproc.warpPerspective(src, warped, transform,
            Size(WARP_W.toDouble(), WARP_H.toDouble()))
        return warped
    }

    // ========================================================================
    // Step 3: Swin Transformer Cell Classification
    // ========================================================================

    private data class CellLabel(val char: Char, val confidence: Float)

    private fun classifyCells(warpedBgr: Mat): Array<Array<CellLabel>> {
        // Center crop to 400×450 then resize to 280×315
        val rgb = Mat()
        Imgproc.cvtColor(warpedBgr, rgb, Imgproc.COLOR_BGR2RGB)

        val h = rgb.rows()
        val w = rgb.cols()

        // Center crop
        val cropX = (w - CLASSIFIER_CROP_W) / 2
        val cropY = (h - CLASSIFIER_CROP_H) / 2
        val cropRect = org.opencv.core.Rect(
            max(0, cropX), max(0, cropY),
            min(CLASSIFIER_CROP_W, w), min(CLASSIFIER_CROP_H, h)
        )
        val cropped = Mat(rgb, cropRect)

        // Resize to 280×315
        val resized = Mat()
        Imgproc.resize(cropped, resized,
            Size(CLASSIFIER_INPUT_W.toDouble(), CLASSIFIER_INPUT_H.toDouble()))
        cropped.release()
        rgb.release()

        // Normalize and create input tensor
        val inputBuffer = normalizeToBuffer(resized, CLASSIFIER_INPUT_W, CLASSIFIER_INPUT_H)
        resized.release()

        val shape = longArrayOf(1, 3, CLASSIFIER_INPUT_H.toLong(), CLASSIFIER_INPUT_W.toLong())
        val inputTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputBuffer), shape)
        val runResults = classifierSession!!.run(mapOf(classifierInputName to inputTensor))
        inputTensor.close()

        // Output: [1, 90, 16] float32
        val classifierKeys = classifierSession!!.outputNames.toList()
        val outputName = classifierKeys.first()
        val outputTensor = runResults.get(outputName).get() as OnnxTensor

        val outputData = readTensor2D(outputTensor)  // [90, 16]
        runResults.close()

        // Argmax per cell
        val result = Array(10) { Array<CellLabel>(9) { CellLabel('.', 0f) } }

        for (i in 0 until 90) {
            val row = i / 9
            val col = i % 9

            val logits = outputData[i]
            var maxVal = -1e10f
            var maxIdx = 0
            for (j in logits.indices) {
                if (logits[j] > maxVal) {
                    maxVal = logits[j]
                    maxIdx = j
                }
            }

            val char = CLASS_NAMES[maxIdx]
            val confidence = maxVal
            result[row][col] = CellLabel(char, confidence)
        }

        return result
    }

    // ========================================================================
    // Helper: read ONNX tensor data
    // ========================================================================

    private fun readTensor3D(tensor: OnnxTensor): Array<FloatArray> {
        // Output shape [N, C, W] → return Array<FloatArray> sized by shape[1]×shape[2]
        val info = tensor.info
        val shape = info.shape  // e.g., [1, 4, 512]
        val dim1 = shape[1].toInt()
        val dim2 = shape[2].toInt()

        val buffer = tensor.getFloatBuffer()
        val data = FloatArray(buffer.remaining())
        buffer.get(data)

        val result = Array(dim1) { FloatArray(dim2) }
        var idx = 0
        for (i in 0 until dim1) {
            for (j in 0 until dim2) {
                result[i][j] = data[idx++]
            }
        }
        return result
    }

    private fun readTensor2D(tensor: OnnxTensor): Array<FloatArray> {
        // After batch dimension, shape [N, D1, D2] → flatten batch and return [D1, D2]
        val info = tensor.info
        val shape = info.shape
        // shape is [1, 90, 16] — we skip batch dim
        val dim1 = shape[1].toInt()
        val dim2 = shape[2].toInt()

        val buffer = tensor.getFloatBuffer()
        val data = FloatArray(buffer.remaining())
        buffer.get(data)

        val result = Array(dim1) { FloatArray(dim2) }
        var idx = 0
        for (i in 0 until dim1) {
            for (j in 0 until dim2) {
                result[i][j] = data[idx++]
            }
        }
        return result
    }

    // ========================================================================
    // Helper: image normalization
    // ========================================================================

    private fun normalizeToBuffer(mat: Mat, targetW: Int, targetH: Int): FloatArray {
        val h = mat.rows()
        val w = mat.cols()

        val channels = mat.channels()
        val totalPixels = targetH * targetW
        val result = FloatArray(3 * totalPixels)

        // Read pixel data
        val buf = ByteArray(w * channels)
        val rIdxOffset = 0
        val gIdxOffset = totalPixels
        val bIdxOffset = 2 * totalPixels

        for (y in 0 until h) {
            mat.get(y, 0, buf)
            val rowOffset = y * targetW
            for (x in 0 until w) {
                val idx = x * channels
                val r = (buf[idx].toInt() and 0xFF).toFloat()
                val g = (buf[idx + 1].toInt() and 0xFF).toFloat()
                val b = (buf[idx + 2].toInt() and 0xFF).toFloat()

                val pixelIdx = rowOffset + x
                result[rIdxOffset + pixelIdx] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
                result[gIdxOffset + pixelIdx] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
                result[bIdxOffset + pixelIdx] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
            }
        }

        return result
    }

    // ========================================================================
    // Helper: FEN character ↔ ChessPiece
    // ========================================================================

    private fun fenCharToPiece(ch: Char, row: Int, col: Int): ChessPiece? {
        // The ONNX model outputs uppercase = Red, lowercase = Black (same as PC bridge)
        // FENConverter already handles this convention
        val isRed = ch.isUpperCase()
        val color = if (isRed) ChessPiece.PieceColor.RED else ChessPiece.PieceColor.BLACK

        val type = when (ch.lowercaseChar()) {
            'k' -> ChessPiece.PieceType.KING
            'a' -> ChessPiece.PieceType.ADVISOR
            'b' -> ChessPiece.PieceType.BISHOP
            'n' -> ChessPiece.PieceType.KNIGHT
            'r' -> ChessPiece.PieceType.ROOK
            'c' -> ChessPiece.PieceType.CANNON
            'p' -> ChessPiece.PieceType.PAWN
            else -> return null
        }

        return ChessPiece(type, color, row, col)
    }

    val isLoaded: Boolean get() = loaded
}
