package com.chess.assistant

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.chess.assistant.engine.LocalPikafishEngine
import com.chess.assistant.recognition.OnnxRecognizer

/**
 * Orchestrates offline computation with phased loading to minimize memory.
 *
 * Phase 1 — RECOGNITION: Load ONNX models → recognize board → release ONNX
 * Phase 2 — ANALYSIS:    Load Pikafish engine → analyze FEN → release Pikafish
 *
 * The two phases NEVER overlap in memory — ONNX models (~40MB) and Pikafish
 * (~53MB NNUE) would together exceed reasonable mobile memory budgets.
 *
 * Usage:
 *   OfflineEngineManager.recognizeBoard(context, bitmap) { result ->
 *       // handle FEN
 *   }
 *   OfflineEngineManager.analyzePosition(context, fen) { result ->
 *       // handle best move
 *   }
 */
object OfflineEngineManager {

    private const val TAG = "OfflineEngineManager"

    /** Phase indicator for UI */
    enum class Phase {
        IDLE,
        INITIALIZING_ENGINE,
        RECOGNIZING,
        ANALYZING,
        ERROR
    }

    // Current phase (observable for UI)
    var currentPhase: Phase = Phase.IDLE
        private set

    /** Progress message for UI display */
    var progressMessage: String = ""
        private set

    // Flag: has the pikafish binary been extracted?
    private var engineInitialized = false

    /**
     * Phase 1: Recognize a board photo → produce FEN.
     * Loads ONNX, runs inference, releases ONNX, calls back with result.
     *
     * @param bitmap The captured board photo
     * @param onResult Callback with (fen, confidence, warpedBitmap) or null on failure
     */
    fun recognizeBoard(
        context: Context,
        bitmap: Bitmap,
        onResult: (fen: String?, confidence: Float, warpedBitmap: Bitmap?) -> Unit
    ) {
        currentPhase = Phase.RECOGNIZING
        progressMessage = "加载神经网络模型…"
        Log.d(TAG, "Phase 1: Starting board recognition")

        val recognizer = OnnxRecognizer(context)
        try {
            // Load ONNX models
            recognizer.load()
            progressMessage = "正在识别棋盘…"

            // Recognize
            val result = recognizer.recognize(bitmap)

            // Release ONNX immediately — free ~40MB
            progressMessage = "释放模型内存…"
            recognizer.release()

            if (result != null) {
                progressMessage = "识别完成"
                Log.d(TAG, "Recognition success: ${result.fen}, conf=${result.confidence}")
                onResult(result.fen, result.confidence, result.warpedBitmap)
            } else {
                progressMessage = "识别失败"
                Log.w(TAG, "Recognition returned null")
                onResult(null, 0f, null)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Recognition error", e)
            try { recognizer.release() } catch (_: Exception) {}
            progressMessage = "识别出错: ${e.message}"
            currentPhase = Phase.ERROR
            onResult(null, 0f, null)
        } finally {
            currentPhase = Phase.IDLE
        }
    }

    /**
     * Phase 2: Analyze a FEN position with Pikafish.
     * Extracts engine binary (once), runs analysis, releases, calls back.
     *
     * @param fen FEN string of the board position
     * @param movetime Analysis time in milliseconds
     * @param onResult Callback with AnalysisResult
     */
    fun analyzePosition(
        context: Context,
        fen: String,
        movetime: Int = 3000,
        onResult: (result: LocalPikafishEngine.AnalysisResult) -> Unit
    ) {
        currentPhase = Phase.ANALYZING
        progressMessage = "启动皮卡鱼引擎…"
        Log.d(TAG, "Phase 2: Starting engine analysis for fen=$fen")

        val engine = LocalPikafishEngine(context)
        try {
            // Initialize (extract binary — only first time)
            engine.initialize()
            progressMessage = "正在分析局面…"

            // Analyze
            val result = engine.analyze(fen, movetime)

            // Release engine — kill process, free ~53MB NNUE
            engine.release()

            if (result.error != null) {
                progressMessage = "分析出错: ${result.error}"
                currentPhase = Phase.ERROR
            } else {
                progressMessage = "分析完成"
            }

            onResult(result)

        } catch (e: Exception) {
            Log.e(TAG, "Analysis error", e)
            try { engine.release() } catch (_: Exception) {}
            progressMessage = "引擎出错: ${e.message}"
            currentPhase = Phase.ERROR
            onResult(LocalPikafishEngine.AnalysisResult(null, null, null, e.message))
        } finally {
            currentPhase = Phase.IDLE
        }
    }
}
