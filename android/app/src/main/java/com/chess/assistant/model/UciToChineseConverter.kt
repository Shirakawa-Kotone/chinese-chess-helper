package com.chess.assistant.model

/**
 * Converts UCI engine moves (e.g., "h2e2") to Chinese Chess notation (e.g., "车二平五").
 *
 * Chinese Chess notation format:
 *   [Piece][Source Column][进/退/平][Target Column or Step Count]
 *
 * Column numbering (from each player's perspective):
 *   Red: 右→左 一二三四五六七八九  (col 8→一, col 0→九)
 *   Black: 右→左 1 2 3 4 5 6 7 8 9  (col 0→1, col 8→9)
 *
 * Direction (进/退):
 *   Red: 进 = row decreases (advancing toward Black)
 *   Black: 进 = row increases (advancing toward Red)
 *
 * Format by piece type:
 *   平: all pieces moving horizontally → [Piece][Col][平][Dst Col]
 *   进/退 for straight-line pieces (R,C,P,K,A): → [Piece][Col][进/退][Step Count]
 *   进/退 for non-linear pieces (N,B): → [Piece][Col][进/退][Dst Col]
 */
object UciToChineseConverter {

    /** Red's perspective column numbers (col→Chinese numeral) */
    private val RED_COLUMN = arrayOf("九", "八", "七", "六", "五", "四", "三", "二", "一")

    /**
     * Determine if Red's home side is at the bottom of the board.
     *
     * Chinese Chess notation for 进/退 depends on which direction is "forward":
     *   - Red at bottom (standard): forward = decreasing row number
     *   - Red at top (board rotated): forward = increasing row number
     *
     * We detect this by checking which end of the board Red's king sits on.
     * The king always stays in its own palace (rows 0-2 or 7-9), so it
     * reliably indicates the board's orientation.
     */
    private fun isRedAtBottom(board: ChessBoard): Boolean {
        val king = board.getAllPieces().find {
            it.type == ChessPiece.PieceType.KING && it.color == ChessPiece.PieceColor.RED
        }
        // Default to standard (Red at bottom) if no king found
        return king?.row ?: 9 >= 5
    }

    /**
     * Convert a UCI move string to Chinese Chess notation.
     *
     * @param uciMove UCI move like "h2e2"
     * @param board   Current board state (needed for piece lookup)
     * @return Chinese notation string like "车二平五", or the original UCI string on failure
     */
    fun convert(uciMove: String, board: ChessBoard): String {
        val parsed = FENConverter.parseUciMove(uciMove) ?: return uciMove
        val (from, to) = parsed
        val (fromRow, fromCol) = from
        val (toRow, toCol) = to

        val piece = board.board[fromRow][fromCol] ?: return uciMove
        val isRed = piece.color == ChessPiece.PieceColor.RED

        val pieceName = piece.displayName  // "车","马","炮","帅","仕","相","兵"
        val srcCol = if (isRed) redColumn(fromCol) else blackColumn(fromCol)

        val rowDiff = toRow - fromRow
        val isHorizontal = rowDiff == 0

        // Advance/retreat direction depends on which side of the board Red is on.
        // Red at bottom (standard): forward = decreasing row (moving up).
        // Red at top (rotated):     forward = increasing row (moving down).
        val redAtBottom = isRedAtBottom(board)
        val isAdvance = if (isRed) {
            if (redAtBottom) rowDiff < 0 else rowDiff > 0
        } else {
            if (redAtBottom) rowDiff > 0 else rowDiff < 0
        }

        // Non-linear pieces use destination column instead of step count
        val useDstCol = piece.type == ChessPiece.PieceType.KNIGHT ||
                        piece.type == ChessPiece.PieceType.BISHOP

        return if (isHorizontal) {
            val dstCol = if (isRed) redColumn(toCol) else blackColumn(toCol)
            "$pieceName${srcCol}平$dstCol"
        } else if (useDstCol) {
            val dstCol = if (isRed) redColumn(toCol) else blackColumn(toCol)
            val direction = if (isAdvance) "进" else "退"
            "$pieceName$srcCol$direction$dstCol"
        } else {
            val steps = kotlin.math.abs(rowDiff)
            val direction = if (isAdvance) "进" else "退"
            "$pieceName$srcCol$direction$steps"
        }
    }

    /**
     * Convert both best move and ponder to Chinese notation.
     *
     * @param bestMove UCI best move
     * @param ponder   UCI ponder (response)
     * @param board    Current board state
     * @return Pair of (bestMoveChinese, ponderChinese), falling back to UCI on error
     */
    fun convertPair(bestMove: String?, ponder: String?, board: ChessBoard): Pair<String, String> {
        val bmCn = if (!bestMove.isNullOrEmpty()) convert(bestMove, board) else ""
        val pCn = if (!ponder.isNullOrEmpty()) {
            // Ponder is the opponent's response, so we need to apply bestMove first
            // to see which piece is at the ponder's source position
            val boardAfterMove = applyMove(board, bestMove ?: return Pair(bmCn, ""))
            convert(ponder, boardAfterMove)
        } else ""
        return Pair(bmCn, pCn)
    }

    /**
     * Apply a UCI move to a board copy and return the resulting board.
     */
    private fun applyMove(board: ChessBoard, uciMove: String): ChessBoard {
        val parsed = FENConverter.parseUciMove(uciMove) ?: return board
        val (from, to) = parsed
        val newBoard = board.copy()
        newBoard.board[to.first][to.second] = newBoard.board[from.first][from.second]?.copy(
            row = to.first, col = to.second
        )
        newBoard.board[from.first][from.second] = null
        return newBoard
    }

    /** Red column number (col→Chinese numeral) */
    private fun redColumn(col: Int): String = when (col) {
        in 0..8 -> RED_COLUMN[col]
        else -> "$col"
    }

    /** Black column number (col→Arabic numeral string) */
    private fun blackColumn(col: Int): String = "${col + 1}"
}
