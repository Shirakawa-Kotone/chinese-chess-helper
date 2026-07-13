package com.chess.assistant.model

/**
 * Represents one piece on a Chinese Chess board.
 *
 * @param type  The piece type (KING, ADVISOR, BISHOP, KNIGHT, ROOK, CANNON, PAWN)
 * @param color Red or Black
 * @param row   0-based row index (0 = top/black side, 9 = bottom/red side)
 * @param col   0-based column index (0 = left/file 'a', 8 = right/file 'i')
 */
data class ChessPiece(
    val type: PieceType,
    val color: PieceColor,
    val row: Int,
    val col: Int
) {
    enum class PieceType(val chineseName: String, val redSymbol: Char, val blackSymbol: Char) {
        KING("将/帅", 'k', 'K'),
        ADVISOR("士/仕", 'a', 'A'),
        BISHOP("象/相", 'b', 'B'),
        KNIGHT("马", 'n', 'N'),
        ROOK("车", 'r', 'R'),
        CANNON("炮", 'c', 'C'),
        PAWN("兵/卒", 'p', 'P');

        fun toFenChar(color: PieceColor): Char {
            return if (color == PieceColor.RED) redSymbol else blackSymbol
        }

        companion object {
            fun fromFenChar(c: Char): Pair<PieceType, PieceColor>? {
                val lower = c.lowercaseChar()
                val color = if (c.isLowerCase()) PieceColor.RED else PieceColor.BLACK
                val type = entries.find { it.redSymbol == lower || it.blackSymbol == lower }
                return type?.let { it to color }
            }
        }
    }

    enum class PieceColor {
        RED, BLACK;

        fun toChinese() = if (this == RED) "红" else "黑"
    }

    /** Display name for the correction UI */
    val displayName: String
        get() = when (type) {
            PieceType.KING -> if (color == PieceColor.RED) "帅" else "将"
            PieceType.ADVISOR -> if (color == PieceColor.RED) "仕" else "士"
            PieceType.BISHOP -> if (color == PieceColor.RED) "相" else "象"
            PieceType.KNIGHT -> "马"
            PieceType.ROOK -> "车"
            PieceType.CANNON -> "炮"
            PieceType.PAWN -> if (color == PieceColor.RED) "兵" else "卒"
        }
}
