package com.chess.assistant.network

import com.google.gson.annotations.SerializedName

/**
 * Data classes for the communication protocol between Android app and PC bridge.
 *
 * Protocol:
 *   Android ──{ "fen": "..." }──→ PC Bridge
 *   PC Bridge ──{ "best_move": "h2e2", "ponder": "h7e7", "score": 120 }──→ Android
 */

/** Request sent from Android to PC */
data class EngineRequest(
    val fen: String,
    @SerializedName("movetime")
    val moveTime: Int = 3000,         // default 3 seconds
    @SerializedName("threads")
    val threads: Int = 2              // default 2 threads
)

/** Response sent from PC back to Android */
data class EngineResponse(
    @SerializedName("best_move")
    val bestMove: String?,
    val ponder: String?,
    val score: Int?,
    val error: String? = null
)

/** Connection test / health check */
data class PingPong(
    val type: String = "ping"   // server responds with { "type": "pong" }
)
