package com.chess.assistant

import android.content.Intent
import android.graphics.Color as AndroidColor
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.chess.assistant.model.ChessBoard
import com.chess.assistant.model.ChessPiece
import com.chess.assistant.model.FENConverter
import com.chess.assistant.ui.BoardCanvas
import com.chess.assistant.ui.PieceSelectorBottomSheet

/**
 * CorrectionActivity (Offline Mode):
 *  1. Displays the recognized board as a static grid with pieces
 *  2. Shows FEN string at the top
 *  3. User can tap any intersection to change the piece there
 *  4. Shows and lets user toggle side-to-move (红方走 / 黑方走)
 *  5. "确认并分析" sends the corrected FEN to the local engine → ResultActivity
 */
class CorrectionActivity : AppCompatActivity() {

    private lateinit var boardCanvas: BoardCanvas
    private lateinit var tvFen: TextView
    private lateinit var btnConfirmSend: Button
    private lateinit var btnSideToMove: Button

    private val board = ChessBoard()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_correction)

        boardCanvas = findViewById(R.id.boardCanvas)
        tvFen = findViewById(R.id.tvFenString)
        btnConfirmSend = findViewById(R.id.btnConfirmSend)
        btnSideToMove = findViewById(R.id.btnSideToMove)

        // Load recognized board data
        loadBoardFromIntent()

        // Setup board canvas
        boardCanvas.chessBoard = board
        boardCanvas.interactive = true
        boardCanvas.onIntersectionClicked = { row, col ->
            showPieceSelector(row, col)
        }

        // Show recognition source indicator
        val source = intent.getStringExtra("SOURCE") ?: "local"
        val tvSource = findViewById<TextView>(R.id.tvRecognitionSource)
        if (tvSource != null) {
            tvSource.text = "本地神经网络识别（点击棋子可修改）"
            tvSource.setTextColor(AndroidColor.parseColor("#00AA00"))
        }

        // Setup side-to-move toggle
        btnSideToMove.setOnClickListener {
            board.sideToMove = if (board.sideToMove == ChessPiece.PieceColor.RED)
                ChessPiece.PieceColor.BLACK else ChessPiece.PieceColor.RED
            updateSideToMoveButton()
            updateFenDisplay()
        }

        // Update FEN display and side-to-move button
        updateSideToMoveButton()
        updateFenDisplay()

        // Confirm and send to local engine
        btnConfirmSend.text = "确认并分析"
        btnConfirmSend.setOnClickListener {
            confirmAndSend()
        }

        // Toolbar back button
        findViewById<com.google.android.material.appbar.MaterialToolbar>(R.id.toolbar)
            .setNavigationOnClickListener { finish() }
    }

    /**
     * Load the board from intent extras (serialized string from CameraActivity).
     */
    private fun loadBoardFromIntent() {
        val boardData = intent.getStringExtra("BOARD_DATA") ?: ""
        val fen = intent.getStringExtra("FEN")

        // First try BOARD_DATA (from local recognition)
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

            // Also parse FEN to get side-to-move when BOARD_DATA is present
            if (fen != null && FENConverter.isValidFen(fen)) {
                try {
                    val parsed = FENConverter.fenToBoard(fen)
                    board.sideToMove = parsed.sideToMove
                } catch (_: Exception) { }
            }

        } else if (fen != null && FENConverter.isValidFen(fen)) {
            // Try parsing from FEN
            try {
                val parsed = FENConverter.fenToBoard(fen)
                for (r in 0..9) {
                    for (c in 0..8) {
                        board.board[r][c] = parsed.board[r][c]
                    }
                }
                board.sideToMove = parsed.sideToMove
            } catch (e: Exception) {
                Toast.makeText(this, "FEN解析失败", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun updateSideToMoveButton() {
        if (board.sideToMove == ChessPiece.PieceColor.RED) {
            btnSideToMove.text = "红方走"
            btnSideToMove.setTextColor(AndroidColor.parseColor("#CC0000"))
        } else {
            btnSideToMove.text = "黑方走"
            btnSideToMove.setTextColor(AndroidColor.BLACK)
        }
    }

    private fun showPieceSelector(row: Int, col: Int) {
        val currentPiece = board.board[row][col]
        val bottomSheet = PieceSelectorBottomSheet.newInstance(row, col, currentPiece)

        bottomSheet.setOnPieceSelectedListener { piece, r, c ->
            board.board[r][c] = piece
            boardCanvas.chessBoard = board
            updateFenDisplay()
        }

        bottomSheet.show(supportFragmentManager, "PieceSelector")
    }

    private fun updateFenDisplay() {
        val fen = FENConverter.boardToFen(board)
        tvFen.text = fen
    }

    /**
     * Validate the board and navigate to the result/engine analysis screen.
     * Analysis runs locally on-device via Pikafish engine.
     */
    private fun confirmAndSend() {
        // Validate: both kings must be present
        val hasRedKing = board.getAllPieces().any {
            it.type == ChessPiece.PieceType.KING && it.color == ChessPiece.PieceColor.RED
        }
        val hasBlackKing = board.getAllPieces().any {
            it.type == ChessPiece.PieceType.KING && it.color == ChessPiece.PieceColor.BLACK
        }

        if (!hasRedKing || !hasBlackKing) {
            Toast.makeText(this, "棋盘必须包含双方将/帅", Toast.LENGTH_LONG).show()
            return
        }

        val fen = FENConverter.boardToFen(board)

        // Navigate to result activity (local engine analysis)
        val intent = Intent(this, ResultActivity::class.java).apply {
            putExtra("FEN", fen)
            putExtra("BOARD_DATA", serializeCurrentBoard())
        }
        startActivity(intent)
    }

    private fun serializeCurrentBoard(): String {
        val sb = StringBuilder()
        for (r in 0..9) {
            for (c in 0..8) {
                val piece = board.board[r][c]
                if (piece != null) {
                    if (sb.isNotEmpty()) sb.append(";")
                    sb.append("$r,$c,${piece.type.ordinal},${piece.color.ordinal}")
                }
            }
        }
        return sb.toString()
    }
}
