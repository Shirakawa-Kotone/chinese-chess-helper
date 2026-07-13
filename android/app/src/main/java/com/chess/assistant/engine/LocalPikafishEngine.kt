package com.chess.assistant.engine

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream

/**
 * Local Pikafish UCI engine — runs pikafish-armv8 as a native process on Android.
 *
 * Usage:
 *   val engine = LocalPikafishEngine(context)
 *   engine.initialize()           // extract binary + nnue from assets
 *   val result = engine.analyze(fen, movetime = 3000)
 *   engine.release()              // kill process, free resources
 *
 * Memory note: This engine should NOT be loaded at the same time as
 * OnnxRecognizer. Use OfflineEngineManager to orchestrate.
 */
class LocalPikafishEngine(private val context: Context) {

    companion object {
        private const val TAG = "LocalPikafishEngine"
        private const val ENGINE_ASSET = "engine/pikafish-armv8"
        private const val NNUE_ASSET = "engine/pikafish.nnue"
        private const val ENGINE_DIR = "pikafish_engine"
        private const val LIB_NAME = "libpikafish-armv8.so"
        private const val NNUE_FILE = "pikafish.nnue"
    }

    /**
     * Result from engine analysis, matching EngineResponse on the PC bridge.
     */
    data class AnalysisResult(
        val bestMove: String?,
        val ponder: String?,
        val score: Int?,
        val error: String? = null
    )

    private var engineFile: File? = null
    private var nnueFile: File? = null
    private var process: Process? = null
    private var writer: java.io.OutputStream? = null
    private var reader: java.io.BufferedReader? = null
    private var initialized = false

    // ========================================================================
    // Lifecycle
    // ========================================================================

    /**
     * Initialize the engine:
     * - Engine binary is found via jniLibs (nativeLibraryDir — SELinux-executable path)
     * - NNUE weights are extracted from assets to internal storage
     */
    fun initialize() {
        if (initialized) return
        val startMs = System.currentTimeMillis()
        Log.d(TAG, "Initializing Pikafish engine...")

        try {
            // Engine binary is at nativeLibraryDir (extracted from jniLibs at install time).
            // This directory is SELinux-executable, unlike app filesDir.
            val nativeDir = context.applicationInfo.nativeLibraryDir
            val binFile = File(nativeDir, LIB_NAME)
            if (!binFile.exists()) {
                throw RuntimeException("Engine binary not found at ${binFile.absolutePath}")
            }
            engineFile = binFile
            Log.d(TAG, "Engine binary found at ${binFile.absolutePath}")

            // NNUE weights: extract from assets to filesDir/ENGINE_DIR
            val dir = File(context.filesDir, ENGINE_DIR)
            if (!dir.exists()) dir.mkdirs()

            val nnue = File(dir, NNUE_FILE)
            if (!nnue.exists()) {
                context.assets.open(NNUE_ASSET).use { `in` ->
                    FileOutputStream(nnue).use { out ->
                        `in`.copyTo(out)
                    }
                }
                Log.d(TAG, "NNUE weights extracted to ${nnue.absolutePath}")
            } else {
                Log.d(TAG, "NNUE weights already exist")
            }
            nnueFile = nnue

            initialized = true
            val elapsed = System.currentTimeMillis() - startMs
            Log.d(TAG, "Pikafish initialized in ${elapsed}ms")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize engine", e)
            throw e
        }
    }

    /**
     * Analyze a FEN position using the Pikafish engine.
     *
     * @param fen FEN string (Android convention: uppercase=Black, lowercase=Red)
     * @param movetime Analysis time in milliseconds
     * @return AnalysisResult with bestMove, ponder, score
     */
    fun analyze(fen: String, movetime: Int = 3000): AnalysisResult {
        if (!initialized) throw IllegalStateException("Call initialize() first")

        val binFile = engineFile
        val nnue = nnueFile
        if (binFile == null || !binFile.exists()) {
            return AnalysisResult(null, null, null, "Engine binary not found")
        }

        // ─── FEN case convention ───
        // boardToFen() produces standard Xiangqi FEN: lowercase=Red, uppercase=Black.
        // Pikafish (UCI-derived) expects: uppercase=Red (first player), lowercase=Black.
        // Swap case to convert.
        val fenParts = fen.split(" ")
        val boardPart = if (fenParts.isNotEmpty()) {
            fenParts[0].map { c ->
                if (c.isUpperCase()) c.lowercaseChar() else c.uppercaseChar()
            }.joinToString("")
        } else fen
        val fixedFen = if (fenParts.size > 1) {
            "$boardPart ${fenParts.subList(1, fenParts.size).joinToString(" ")}"
        } else {
            boardPart
        }
        Log.d(TAG, "Analyzing fen=$fen, fixedFen=$fixedFen, movetime=${movetime}ms")

        try {
            // Launch engine process
            val pb = ProcessBuilder(binFile.absolutePath)
                .directory(binFile.parentFile)
                .redirectErrorStream(true)

            process = pb.start()
            writer = process!!.outputStream
            reader = process!!.inputStream.bufferedReader()

            // Send UCI commands
            sendCommand("uci")
            if (!waitForOutput("uciok", 5000)) {
                killProcess()
                return AnalysisResult(null, null, null, "Engine did not respond to UCI")
            }

            sendCommand("setoption name Threads value 2")
            sendCommand("setoption name Hash value 256")
            sendCommand("setoption name EvalFile value ${nnue!!.absolutePath}")
            sendCommand("isready")
            if (!waitForOutput("readyok", 5000)) {
                killProcess()
                return AnalysisResult(null, null, null, "Engine did not become ready")
            }

            sendCommand("ucinewgame")
            sendCommand("position fen $fixedFen")
            sendCommand("go movetime $movetime")

            // Read output until bestmove
            val output = readUntilBestmove((movetime + 5000).toLong())

            // Parse
            val result = parseAnalysisOutput(output)

            Log.d(TAG, "Analysis: bestMove=${result.bestMove}, ponder=${result.ponder}, score=${result.score}")
            if (result.bestMove != null && result.bestMove.length >= 4) {
                val bm = result.bestMove
                val engFromRank = bm[1] - '0'
                val engToRank = bm[3] - '0'
                Log.d(TAG, "Rank mapping: engine rank $engFromRank→app row ${9-engFromRank}, $engToRank→${9-engToRank}")
            }
            Log.d(TAG, "Engine raw output:\n$output")

            return result

        } catch (e: Exception) {
            Log.e(TAG, "Engine analysis failed", e)
            return AnalysisResult(null, null, null, "Engine error: ${e.message}")
        } finally {
            killProcess()
        }
    }

    /**
     * Release all engine resources. After this, call initialize() again to reuse.
     */
    fun release() {
        killProcess()
        initialized = false
        Log.d(TAG, "Pikafish engine released")
    }

    // ========================================================================
    // Process management
    // ========================================================================

    private fun sendCommand(cmd: String) {
        try {
            writer?.write((cmd + "\n").toByteArray())
            writer?.flush()
            Log.v(TAG, ">> $cmd")
        } catch (e: Exception) {
            Log.w(TAG, "Failed to send command: $cmd", e)
        }
    }

    private fun waitForOutput(marker: String, timeoutMs: Long): Boolean {
        val deadline = System.currentTimeMillis() + timeoutMs
        val buf = StringBuilder()

        try {
            while (System.currentTimeMillis() < deadline) {
                // Read available lines
                while (reader!!.ready()) {
                    val line = reader!!.readLine() ?: return false
                    buf.appendLine(line)
                    Log.v(TAG, "<< $line")
                    if (line.contains(marker)) return true
                }
                Thread.sleep(10)
            }
        } catch (e: Exception) {
            Log.w(TAG, "waitForOutput error", e)
        }

        Log.w(TAG, "Timeout waiting for '$marker'. Buffer: ${buf.take(500)}")
        return false
    }

    private fun readUntilBestmove(timeoutMs: Long): String {
        val deadline = System.currentTimeMillis() + timeoutMs
        val output = StringBuilder()

        try {
            while (System.currentTimeMillis() < deadline) {
                while (reader!!.ready()) {
                    val line = reader!!.readLine() ?: break
                    output.appendLine(line)
                    Log.v(TAG, "<< $line")
                    if (line.startsWith("bestmove")) {
                        return output.toString()
                    }
                }
                Thread.sleep(10)
            }

            // Check if process is still alive
            try {
                process?.exitValue()
                Log.w(TAG, "Engine process died during analysis")
            } catch (e: IllegalThreadStateException) {
                Log.w(TAG, "Timeout reading engine output")
            }
        } catch (e: Exception) {
            Log.w(TAG, "readUntilBestmove error", e)
        }

        return output.toString()
    }

    private fun killProcess() {
        try {
            sendCommand("quit")
            Thread.sleep(50)
        } catch (_: Exception) {}

        try {
            process?.destroyForcibly()
            process?.waitFor(1, java.util.concurrent.TimeUnit.SECONDS)
        } catch (_: Exception) {}

        process = null
        writer = null
        reader = null
    }

    // ========================================================================
    // Output parsing
    // ========================================================================

    /**
     * Convert engine UCI coordinates (rank 0 = bottom, Red's back rank)
     * to app coordinates (rank 0 = top, Black's back rank).
     *
     * The engine uses rank 0 = FEN row 9 (bottom, Red's side).
     * The app uses rank 0 = FEN row 0 (top, Black's side).
     * Conversion: app_rank = 9 - engine_rank
     */
    private fun convertEngineUci(move: String?): String? {
        if (move == null || move.length < 4) return move
        return try {
            val f1 = move[0]; val r1 = 9 - (move[1] - '0')
            val f2 = move[2]; val r2 = 9 - (move[3] - '0')
            "$f1$r1$f2$r2"
        } catch (_: Exception) { move }
    }

    private fun parseAnalysisOutput(output: String): AnalysisResult {
        var bestMove: String? = null
        var ponder: String? = null
        var score: Int? = null

        for (line in output.split("\n")) {
            val trimmed = line.trim()
            if (trimmed.isEmpty()) continue

            // Parse bestmove line — convert from engine coords to app coords
            if (trimmed.startsWith("bestmove")) {
                val parts = trimmed.split(" ")
                if (parts.size >= 2) bestMove = convertEngineUci(parts[1])
                if (parts.size >= 4 && parts[2] == "ponder") ponder = convertEngineUci(parts[3])
            }

            // Parse score from info lines (use the last one with score cp/mate)
            if (trimmed.startsWith("info") && "score" in trimmed) {
                val extracted = extractScore(trimmed)
                if (extracted != null) score = extracted
            }
        }

        return AnalysisResult(bestMove, ponder, score, error = null)
    }

    private fun extractScore(line: String): Int? {
        val words = line.split(" ")
        try {
            for (i in words.indices) {
                if (words[i] == "score" && i + 2 < words.size) {
                    return when (words[i + 1]) {
                        "cp" -> words[i + 2].toInt()
                        "mate" -> if (words[i + 2].toInt() > 0) 10000 else -10000
                        else -> null
                    }
                }
            }
        } catch (_: Exception) {}
        return null
    }

    val isInitialized: Boolean get() = initialized
}
