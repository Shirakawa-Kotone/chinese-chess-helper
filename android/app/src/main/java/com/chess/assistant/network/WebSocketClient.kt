package com.chess.assistant.network

import android.graphics.Bitmap
import android.util.Base64
import com.google.gson.Gson
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.*
import okhttp3.*
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit

/**
 * WebSocket client for communicating with the PC Pikafish bridge.
 *
 * Features:
 *  - Auto-connect / reconnect
 *  - Heartbeat (ping/pong) every 15s
 *  - Coroutine-based response handling
 *  - Timeout support
 */
class WebSocketClient {

    private val gson = Gson()
    private val client = OkHttpClient.Builder()
        .pingInterval(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)   // long enough for recognition + engine analysis
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    private var webSocket: WebSocket? = null
    private var connectionJob: Job? = null
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    /** Connection state */
    sealed class ConnectionState {
        data object Disconnected : ConnectionState()
        data object Connecting : ConnectionState()
        data object Connected : ConnectionState()
        data class Error(val message: String) : ConnectionState()
    }

    private val _connectionState = MutableStateFlow<ConnectionState>(ConnectionState.Disconnected)
    val connectionState: StateFlow<ConnectionState> = _connectionState.asStateFlow()

    /** Incoming messages channel */
    private val _incomingMessages = Channel<String>(Channel.BUFFERED)
    val incomingMessages: Flow<String> = _incomingMessages.receiveAsFlow()

    /** Current server URL */
    private var serverUrl: String = ""

    /**
     * Connect to the PC bridge.
     * @param host IP address (e.g., "192.168.1.100")
     * @param port Port number (e.g., 8765)
     */
    fun connect(host: String, port: Int) {
        disconnect()
        serverUrl = "ws://$host:$port"
        _connectionState.value = ConnectionState.Connecting

        connectionJob = scope.launch {
            val request = Request.Builder()
                .url(serverUrl)
                .build()

            webSocket = client.newWebSocket(request, object : WebSocketListener() {
                override fun onOpen(ws: WebSocket, response: Response) {
                    _connectionState.value = ConnectionState.Connected
                }

                override fun onMessage(ws: WebSocket, text: String) {
                    _incomingMessages.trySend(text)
                }

                override fun onClosing(ws: WebSocket, code: Int, reason: String) {
                    ws.close(1000, null)
                }

                override fun onClosed(ws: WebSocket, code: Int, reason: String) {
                    _connectionState.value = ConnectionState.Disconnected
                }

                override fun onFailure(ws: WebSocket, t: Throwable, response: Response?) {
                    val msg = t.localizedMessage ?: "Connection failed"
                    _connectionState.value = ConnectionState.Error(msg)
                }
            })
        }
    }

    /** Disconnect from the server */
    fun disconnect() {
        webSocket?.close(1000, "Client closing")
        webSocket = null
        connectionJob?.cancel()
        connectionJob = null
        _connectionState.value = ConnectionState.Disconnected
    }

    /**
     * Send a FEN position to the engine and wait for the response.
     * @param fen The FEN string of the board position
     * @param moveTime Time in ms for the engine to think (default 3000)
     * @param timeout Overall timeout in ms for the request (default 15000)
     * @return EngineResponse or null on failure
     */
    suspend fun analyzePosition(
        fen: String,
        moveTime: Int = 3000,
        timeout: Long = 15000L
    ): EngineResponse? {
        if (webSocket == null) return null

        val request = EngineRequest(
            fen = fen,
            moveTime = moveTime
        )
        val json = gson.toJson(request)

        return withTimeoutOrNull(timeout) {
            webSocket?.send(json)

            // Wait for response — parse first matching message
            incomingMessages.first { text ->
                try {
                    val response = gson.fromJson(text, EngineResponse::class.java)
                    response.bestMove != null || response.error != null
                } catch (e: Exception) {
                    false
                }
            }.let { text ->
                try {
                    gson.fromJson(text, EngineResponse::class.java)
                } catch (e: Exception) {
                    EngineResponse(
                        bestMove = null,
                        ponder = null,
                        score = null,
                        error = "Parse error: ${e.message}"
                    )
                }
            }
        }
    }

    /**
     * Send an image to the PC for ONNX-based board recognition.
     * @param bitmap The captured board photo (JPEG-compressed and sent)
     * @param timeout Overall timeout in ms (default 30000)
     * @return RecognitionResult with FEN, or null on failure
     */
    suspend fun recognizeImage(bitmap: Bitmap, timeout: Long = 30000L): RecognitionResult? {
        if (webSocket == null) return null

        // Compress bitmap to JPEG, then base64-encode
        val bos = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 85, bos)
        val imageBytes = bos.toByteArray()
        val imageB64 = Base64.encodeToString(imageBytes, Base64.NO_WRAP)

        // Build request
        val requestJson = """{"type":"recognize","image":"$imageB64"}"""

        return withTimeoutOrNull(timeout) {
            webSocket?.send(requestJson)

            incomingMessages.first { text ->
                try {
                    gson.fromJson(text, RecognitionResult::class.java).fen != null ||
                    gson.fromJson(text, RecognitionResult::class.java).error != null
                } catch (e: Exception) {
                    false
                }
            }.let { text ->
                try {
                    gson.fromJson(text, RecognitionResult::class.java)
                } catch (e: Exception) {
                    RecognitionResult(fen = null, error = "Parse error: ${e.message}")
                }
            }
        }
    }

    /** Check if currently connected */
    val isConnected: Boolean
        get() = _connectionState.value is ConnectionState.Connected

    /** Clean up resources */
    fun destroy() {
        disconnect()
        scope.cancel()
        _incomingMessages.close()
    }
}

/** Response from PC bridge for image recognition */
data class RecognitionResult(
    val fen: String?,
    val error: String?
)
