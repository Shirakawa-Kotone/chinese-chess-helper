package com.chess.assistant

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.chess.assistant.engine.LocalPikafishEngine
import com.chess.assistant.model.ChessBoard
import com.chess.assistant.model.ChessPiece
import com.chess.assistant.model.FENConverter
import com.chess.assistant.model.UciToChineseConverter
import com.chess.assistant.ui.ArrowDrawable
import com.chess.assistant.ui.BoardCanvas
import com.google.android.material.snackbar.Snackbar
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * ResultActivity (Offline Mode):
 *  1. Shows the board with pieces
 *  2. Runs Pikafish engine locally on-device (no PC needed)
 *  3. Receives best_move, ponder, and score
 *  4. Draws an arrow on the board from the origin to destination of best_move
 *  5. Displays score and move info
 *  6. "重新识别" button goes back to CameraActivity
 */
class ResultActivity : AppCompatActivity() {

    private lateinit var boardCanvas: BoardCanvas
    private lateinit var tvConnectionStatus: TextView
    private lateinit var tvChineseNotation: TextView
    private lateinit var tvBestMove: TextView
    private lateinit var tvSecondaryLabel: TextView
    private lateinit var tvChinesePonder: TextView
    private lateinit var tvPonder: TextView
    private lateinit var tvScore: TextView
    private lateinit var tvSideToMove: TextView
    private lateinit var tvFen: TextView
    private lateinit var btnRetake: Button
    private lateinit var btnSave: Button

    private val board = ChessBoard()
    private var fen: String = ""

    private var currentArrow: ArrowDrawable? = null
    private var currentResponse: LocalPikafishEngine.AnalysisResult? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_result)

        initViews()
        loadBoardState()

        // Display current FEN
        tvFen.text = fen
        boardCanvas.chessBoard = board

        // Start local engine analysis immediately
        startLocalAnalysis()

        // Button listeners
        btnRetake.setOnClickListener {
            restartCamera()
        }

        btnSave.setOnClickListener {
            saveCurrentBoard()
        }

        // Toolbar
        findViewById<com.google.android.material.appbar.MaterialToolbar>(R.id.toolbar)
            .setNavigationOnClickListener { finish() }
    }

    private fun initViews() {
        boardCanvas = findViewById(R.id.boardCanvas)
        tvConnectionStatus = findViewById(R.id.tvConnectionStatus)
        tvChineseNotation = findViewById(R.id.tvChineseNotation)
        tvBestMove = findViewById(R.id.tvBestMove)
        tvSecondaryLabel = findViewById(R.id.tvSecondaryLabel)
        tvChinesePonder = findViewById(R.id.tvChinesePonder)
        tvPonder = findViewById(R.id.tvPonder)
        tvScore = findViewById(R.id.tvScore)
        tvSideToMove = findViewById(R.id.tvSideToMove)
        tvFen = findViewById(R.id.tvFenString)
        btnRetake = findViewById(R.id.btnRetake)
        btnSave = findViewById(R.id.btnSaveBoard)
    }

    private fun loadBoardState() {
        fen = intent.getStringExtra("FEN") ?: ""
        val boardData = intent.getStringExtra("BOARD_DATA") ?: ""

        if (boardData.isNotEmpty()) {
            val parts = boardData.split(";")
            for (part in parts) {
                val values = part.split(",")
                if (values.size == 4) {
                    val row = values[0].toIntOrNull() ?: continue
                    val col = values[1].toIntOrNull() ?: continue
                    val typeOrd = values[2].toIntOrNull() ?: continue
                    val colorOrd = values[3].toIntOrNull() ?: continue

                    if (typeOrd in ChessPiece.PieceType.entries.indices &&
                        colorOrd in ChessPiece.PieceColor.entries.indices) {
                        board.board[row][col] = ChessPiece(
                            ChessPiece.PieceType.entries[typeOrd],
                            ChessPiece.PieceColor.entries[colorOrd],
                            row, col
                        )
                    }
                }
            }

            if (fen.isNotEmpty()) {
                try {
                    val parsed = FENConverter.fenToBoard(fen)
                    board.sideToMove = parsed.sideToMove
                } catch (_: Exception) { }
            }

        } else if (fen.isNotEmpty()) {
            try {
                val parsed = FENConverter.fenToBoard(fen)
                for (r in 0..9) {
                    for (c in 0..8) {
                        board.board[r][c] = parsed.board[r][c]
                    }
                }
                board.sideToMove = parsed.sideToMove
            } catch (e: Exception) {
                Toast.makeText(this, "FEN解析失败: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    /**
     * Run Pikafish engine locally on-device — no PC, no WebSocket.
     *
     * Uses OfflineEngineManager which loads the engine binary, runs UCI analysis,
     * then immediately releases resources to free memory.
     */
    private fun startLocalAnalysis() {
        val sideText = if (board.sideToMove == ChessPiece.PieceColor.RED) "红方" else "黑方"
        tvConnectionStatus.text = "(${sideText}走) 启动皮卡鱼引擎…"
        tvConnectionStatus.setTextColor(Color.parseColor("#39C5BB"))

        lifecycleScope.launch(Dispatchers.IO) {
            val scope = this
            // Run blocking engine analysis on IO thread
            OfflineEngineManager.analyzePosition(
                context = this@ResultActivity,
                fen = fen,
                movetime = 3000,
                onResult = { response ->
                    scope.launch(Dispatchers.Main) {
                        displayResult(response)
                    }
                }
            )
        }
    }

    /**
     * Display the engine analysis result.
     */
    private fun displayResult(response: LocalPikafishEngine.AnalysisResult) {
        currentResponse = response

        if (response.error != null) {
            tvConnectionStatus.text = "引擎错误: ${response.error}"
            tvConnectionStatus.setTextColor(Color.RED)
            return
        }

        tvConnectionStatus.text = "分析完成"
        tvConnectionStatus.setTextColor(Color.parseColor("#39C5BB"))

        // Side-to-move
        val isRedTurn = board.sideToMove == ChessPiece.PieceColor.RED
        tvSideToMove.text = if (isRedTurn) "红方走" else "黑方走"
        tvSideToMove.setTextColor(if (isRedTurn) Color.RED else Color.BLACK)

        // Best move — convert to Chinese notation
        val bestMove = response.bestMove ?: ""
        val ponder = response.ponder ?: ""

        // ─── Validate the recommended move ───
        val moveValid = android.util.Log.d("MoveValidation", "validating $bestMove on board")
        if (bestMove.length >= 4) {
            val parsed = FENConverter.parseUciMove(bestMove)
            if (parsed != null) {
                val (from, to) = parsed
                val piece = board.board[from.first][from.second]
                android.util.Log.d("MoveValidation",
                    "move=$bestMove from=(${from.first},${from.second}) to=(${to.first},${to.second}) " +
                    "piece=${piece?.displayName ?: "null"} color=${piece?.color}")
                if (piece == null) {
                    android.util.Log.w("MoveValidation",
                        "ILLEGAL: piece not found at source (${from.first},${from.second})!")
                } else if (piece.color != board.sideToMove) {
                    android.util.Log.w("MoveValidation",
                        "ILLEGAL: ${piece.color} piece moves but it's ${board.sideToMove} turn!")
                } else if (piece.type == ChessPiece.PieceType.PAWN) {
                    val isRed = piece.color == ChessPiece.PieceColor.RED
                    val rowDiff = to.first - from.first
                    val colDiff = to.second - from.second
                    val hasCrossedRiver = if (isRed) to.first <= 4 else to.first >= 5
                    if (colDiff != 0 && rowDiff == 0 && !hasCrossedRiver) {
                        android.util.Log.w("MoveValidation",
                            "ILLEGAL: ${piece.color} PAWN at (${from.first},${from.second}) " +
                            "moves sideways but row=${from.first} hasn't crossed river!")
                    }
                }
            }
        }

        val (bestCn, ponderCn) = UciToChineseConverter.convertPair(bestMove, ponder, board)

        // Big Chinese notation display
        tvChineseNotation.text = bestCn.ifEmpty { "—" }
        tvChineseNotation.setTextColor(
            if (isRedTurn) Color.RED else Color.BLACK
        )

        tvBestMove.text = if (bestMove.isNotEmpty()) "($bestMove)" else ""

        if (ponderCn.isNotEmpty()) {
            tvChinesePonder.text = ponderCn
            tvPonder.text = "($ponder)"
            tvSecondaryLabel.visibility = android.view.View.VISIBLE
            tvChinesePonder.visibility = android.view.View.VISIBLE
            tvPonder.visibility = android.view.View.VISIBLE
        } else {
            tvSecondaryLabel.visibility = android.view.View.GONE
            tvChinesePonder.visibility = android.view.View.GONE
            tvPonder.visibility = android.view.View.GONE
        }

        // Display score
        val score = response.score ?: 0
        val scoreText = if (score == 0) {
            "均势"
        } else if (isRedTurn) {
            if (score > 0) "红方优势 +$score" else "黑方优势 ${-score}"
        } else {
            if (score > 0) "黑方优势 +$score" else "红方优势 ${-score}"
        }
        tvScore.text = scoreText
        val redAhead = if (isRedTurn) score >= 0 else score <= 0
        tvScore.setTextColor(if (redAhead) Color.RED else Color.BLACK)

        // Draw arrow for the best move
        if (bestMove.length >= 4) {
            drawMoveArrow(bestMove)
        }
    }

    private fun drawMoveArrow(move: String) {
        val parsed = FENConverter.parseUciMove(move)
        if (parsed == null) {
            Toast.makeText(this, "走法格式错误: $move", Toast.LENGTH_SHORT).show()
            return
        }

        val (from, to) = parsed
        val fromUci = FENConverter.toUciPosition(from.first, from.second)
        val toUci = FENConverter.toUciPosition(to.first, to.second)

        currentArrow?.stopBlinking()
        currentArrow = null

        val arrow = ArrowDrawable(
            fromUci = fromUci,
            toUci = toUci,
            arrowColor = 0xFF39C5BB.toInt()
        )

        currentArrow = arrow
        boardCanvas.moveArrow = arrow
        arrow.startBlinking()
    }

    private fun restartCamera() {
        val intent = Intent(this, CameraActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        startActivity(intent)
        finish()
    }

    private fun saveCurrentBoard() {
        val prefs = getSharedPreferences("saved_boards", MODE_PRIVATE)
        val count = prefs.getInt("board_count", 0)
        val editor = prefs.edit()
        editor.putString("board_$count", fen)
        editor.putInt("board_count", count + 1)
        editor.apply()

        Snackbar.make(boardCanvas, "局面已保存 (#$count)", Snackbar.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        super.onDestroy()
        currentArrow?.stopBlinking()
    }
}
