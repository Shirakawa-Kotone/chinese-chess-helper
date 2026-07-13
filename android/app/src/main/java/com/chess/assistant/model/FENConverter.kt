package com.chess.assistant.model

/**
 * Converts between ChessBoard and FEN notation for Chinese Chess.
 *
 * Standard Chinese Chess FEN:
 *  - Lowercase = Red pieces
 *  - Uppercase = Black pieces
 *  - r=车, n=马, b=相, a=仕, k=帅, c=炮, p=兵
 *  - R=車, N=馬, B=象, A=士, K=將, C=砲, P=卒
 *  - Digits 1-9 = consecutive empty intersections
 *  - '/' separates ranks (rows)
 *  - Rank order: top (row 0, black side) to bottom (row 9, red side)
 *
 *  Example: "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
 */
object FENConverter {

    /** Convert a ChessBoard to FEN string */
    fun boardToFen(board: ChessBoard): String {
        val sb = StringBuilder()

        for (row in 0 until 10) {
            var emptyCount = 0
            for (col in 0 until 9) {
                val piece = board.board[row][col]
                if (piece == null) {
                    emptyCount++
                } else {
                    if (emptyCount > 0) {
                        sb.append(emptyCount)
                        emptyCount = 0
                    }
                    sb.append(piece.type.toFenChar(piece.color))
                }
            }
            if (emptyCount > 0) {
                sb.append(emptyCount)
            }
            if (row < 9) sb.append('/')
        }

        // Side to move
        sb.append(' ')
        sb.append(if (board.sideToMove == ChessPiece.PieceColor.RED) 'w' else 'b')

        // Castling rights (not used in Chinese Chess)
        sb.append(" - - 0 1")

        return sb.toString()
    }

    /** Parse a FEN string into a ChessBoard */
    @Throws(IllegalArgumentException::class)
    fun fenToBoard(fen: String): ChessBoard {
        val board = ChessBoard()
        val parts = fen.trim().split(" ")

        if (parts.size < 2) {
            throw IllegalArgumentException("FEN string too short: $fen")
        }

        val boardPart = parts[0]
        val ranks = boardPart.split("/")

        if (ranks.size != 10) {
            throw IllegalArgumentException("Expected 10 ranks, got ${ranks.size}: $fen")
        }

        for (row in 0 until 10) {
            var col = 0
            for (ch in ranks[row]) {
                if (col >= 9) {
                    throw IllegalArgumentException("Rank $row has more than 9 columns: $fen")
                }
                if (ch.isDigit()) {
                    val emptyCount = ch.digitToInt()
                    col += emptyCount
                } else {
                    val type = when (ch.lowercaseChar()) {
                        'r' -> ChessPiece.PieceType.ROOK
                        'n' -> ChessPiece.PieceType.KNIGHT
                        'b' -> ChessPiece.PieceType.BISHOP
                        'a' -> ChessPiece.PieceType.ADVISOR
                        'k' -> ChessPiece.PieceType.KING
                        'c' -> ChessPiece.PieceType.CANNON
                        'p' -> ChessPiece.PieceType.PAWN
                        else -> throw IllegalArgumentException("Unknown piece char: $ch")
                    }
                    val color = if (ch.isLowerCase())
                        ChessPiece.PieceColor.RED else ChessPiece.PieceColor.BLACK

                    board.board[row][col] = ChessPiece(type, color, row, col)
                    col++
                }
            }
            if (col != 9) {
                throw IllegalArgumentException("Rank $row has $col columns, expected 9: $fen")
            }
        }

        // Side to move
        board.sideToMove = if (parts[1] == "w")
            ChessPiece.PieceColor.RED else ChessPiece.PieceColor.BLACK

        return board
    }

    /**
     * Convert board coordinates (row, col) to UCI notation (e.g. "h2").
     * UCI files: a=0(Left) through i=8(Right)
     * UCI ranks: 0=Top through 9=Bottom (same as row)
     */
    fun toUciPosition(row: Int, col: Int): String {
        val file = ('a' + col).toChar()
        return "$file$row"
    }

    /**
     * Parse UCI position (e.g. "h2") to board coordinates.
     * Returns Pair(row, col) or null if invalid.
     */
    fun fromUciPosition(uci: String): Pair<Int, Int>? {
        if (uci.length < 2) return null
        val col = uci[0] - 'a'
        if (col < 0 || col > 8) return null
        val row = uci.substring(1).toIntOrNull() ?: return null
        if (row < 0 || row > 9) return null
        return Pair(row, col)
    }

    /**
     * Parse a full UCI move string like "h2e2" → Pair(from, to) coordinates.
     */
    fun parseUciMove(uci: String): Pair<Pair<Int, Int>, Pair<Int, Int>>? {
        if (uci.length < 4) return null
        val from = uci.substring(0, 2)
        val to = uci.substring(2, 4)
        val fromCoord = fromUciPosition(from) ?: return null
        val toCoord = fromUciPosition(to) ?: return null
        return Pair(fromCoord, toCoord)
    }

    /** Validates that a FEN string is well-formed */
    fun isValidFen(fen: String): Boolean {
        return try {
            fenToBoard(fen)
            true
        } catch (e: Exception) {
            false
        }
    }
}
