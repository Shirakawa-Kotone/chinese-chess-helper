package com.chess.assistant.model

/**
 * Represents the state of a Chinese Chess board (10 rows × 9 columns).
 * Row 0 = top (black's back rank), Row 9 = bottom (red's back rank).
 * Col 0 = left (file 'a'), Col 8 = right (file 'i').
 */
class ChessBoard {

    /** board[row][col] — null means empty intersection */
    val board: Array<Array<ChessPiece?>> = Array(10) { Array(9) { null } }

    /** Who moves next — default Red */
    var sideToMove: ChessPiece.PieceColor = ChessPiece.PieceColor.RED

    /** Copy the board state */
    fun copy(): ChessBoard {
        val copy = ChessBoard()
        for (r in 0 until 10) {
            for (c in 0 until 9) {
                copy.board[r][c] = board[r][c]
            }
        }
        copy.sideToMove = sideToMove
        return copy
    }

    /** Place a piece on the board */
    fun setPiece(row: Int, col: Int, piece: ChessPiece?) {
        board[row][col] = piece
    }

    /** Get piece at position */
    fun getPiece(row: Int, col: Int): ChessPiece? = board[row][col]

    /** Clear the board */
    fun clear() {
        for (r in 0 until 10) {
            for (c in 0 until 9) {
                board[r][c] = null
            }
        }
    }

    /** Count pieces of a given color */
    fun countPieces(color: ChessPiece.PieceColor): Int {
        var count = 0
        for (r in 0 until 10) {
            for (c in 0 until 9) {
                val p = board[r][c]
                if (p != null && p.color == color) count++
            }
        }
        return count
    }

    /** Get all pieces on the board */
    fun getAllPieces(): List<ChessPiece> {
        val pieces = mutableListOf<ChessPiece>()
        for (r in 0 until 10) {
            for (c in 0 until 9) {
                val p = board[r][c]
                if (p != null) pieces.add(p)
            }
        }
        return pieces
    }
}
