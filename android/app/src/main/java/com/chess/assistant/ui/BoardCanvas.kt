package com.chess.assistant.ui

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import com.chess.assistant.model.ChessBoard
import com.chess.assistant.model.ChessPiece
import kotlin.math.max
import kotlin.math.min

/**
 * Custom View that draws a Chinese Chess board with pieces.
 * Used in both the CorrectionActivity (interactive) and ResultActivity (display only).
 *
 * Features:
 *  - Draws 9×10 grid with river and palace diagonals
 *  - Renders pieces as colored circles with Chinese characters
 *  - Supports click detection for piece correction
 *  - Supports overlay arrow drawing for engine moves
 */
class BoardCanvas @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    // Board state
    var chessBoard: ChessBoard? = null
        set(value) {
            field = value
            invalidate()
        }

    // Interaction mode
    var interactive: Boolean = false
        set(value) {
            field = value
            isClickable = value
            invalidate()
        }

    // Move arrow overlay (optional)
    var moveArrow: ArrowDrawable? = null
        set(value) {
            field = value
            invalidate()
        }

    // Highlighted intersection (for selection)
    private var highlightedRow: Int = -1
    private var highlightedCol: Int = -1

    // Drawing configurations
    private val boardPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val pieceCirclePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val pieceTextPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val highlightPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG)

    // Board grid metrics
    private var cellSize = 0f
    private var boardLeft = 0f
    private var boardTop = 0f
    private var pieceRadius = 0f

    // Column label constants
    private val RED_LABELS = arrayOf("一", "二", "三", "四", "五", "六", "七", "八", "九")
    private val BLACK_LABELS = arrayOf("1", "2", "3", "4", "5", "6", "7", "8", "9")

    // Click listener
    var onIntersectionClicked: ((row: Int, col: Int) -> Unit)? = null

    private fun calculateMetrics() {
        val density = resources.displayMetrics.density
        val padding = 20f * density
        val labelHeight = 14f * density    // extra space for column labels (~0.7 cell)
        val available = min(width, height) - padding * 2 - labelHeight * 2
        cellSize = available / 9f
        pieceRadius = cellSize * 0.42f

        boardLeft = (width - cellSize * 8) / 2f
        boardTop = (height - cellSize * 9) / 2f + labelHeight  // shift down to center
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        calculateMetrics()

        drawBoard(canvas)
        drawColumnLabels(canvas)
        drawPieces(canvas)

        // Draw arrow overlay
        moveArrow?.let { arrow ->
            arrow.bounds = Rect(
                boardLeft.toInt(),
                boardTop.toInt(),
                (boardLeft + cellSize * 8).toInt(),
                (boardTop + cellSize * 9).toInt()
            )
            arrow.draw(canvas)
        }

        // Highlight selected intersection
        if (highlightedRow >= 0 && highlightedCol >= 0) {
            val cx = boardLeft + highlightedCol * cellSize
            val cy = boardTop + highlightedRow * cellSize
            highlightPaint.style = Paint.Style.STROKE
            highlightPaint.strokeWidth = 4f
            highlightPaint.color = 0xFF39C5BB.toInt()
            canvas.drawCircle(cx, cy, pieceRadius + 4f, highlightPaint)
            highlightPaint.style = Paint.Style.FILL
            highlightPaint.alpha = 60
            canvas.drawCircle(cx, cy, pieceRadius + 4f, highlightPaint)
        }
    }

    /**
     * Draw the board grid, river, and palace.
     */
    private fun drawBoard(canvas: Canvas) {
        // Board background
        boardPaint.color = 0xFFF0D9B5.toInt()
        boardPaint.style = Paint.Style.FILL
        canvas.drawRect(
            boardLeft - cellSize * 0.5f,
            boardTop - cellSize * 0.5f,
            boardLeft + cellSize * 8.5f,
            boardTop + cellSize * 9.5f,
            boardPaint
        )

        // Grid lines
        boardPaint.color = 0xFF333333.toInt()
        boardPaint.style = Paint.Style.STROKE
        boardPaint.strokeWidth = 1.5f

        // Horizontal lines (10 lines)
        for (row in 0..9) {
            val y = boardTop + row * cellSize
            canvas.drawLine(boardLeft, y, boardLeft + 8 * cellSize, y, boardPaint)
        }

        // Vertical lines — full lines on the leftmost and rightmost columns
        // For columns 1-7, they only extend to the river (rows 0-4 and 5-9 separately)
        for (col in 0..8) {
            val x = boardLeft + col * cellSize
            if (col == 0 || col == 8) {
                // Edge columns: full vertical line
                canvas.drawLine(x, boardTop, x, boardTop + 9 * cellSize, boardPaint)
            } else {
                // Inner columns: broken at the river
                canvas.drawLine(x, boardTop, x, boardTop + 4 * cellSize, boardPaint)
                canvas.drawLine(x, boardTop + 5 * cellSize, x, boardTop + 9 * cellSize, boardPaint)
            }
        }

        // Palace diagonals
        boardPaint.strokeWidth = 1.0f
        // Black palace (top, columns 3-5, rows 0-2)
        val palaceTL = PointF(boardLeft + 3 * cellSize, boardTop)
        val palaceTR = PointF(boardLeft + 5 * cellSize, boardTop)
        val palaceBL = PointF(boardLeft + 3 * cellSize, boardTop + 2 * cellSize)
        val palaceBR = PointF(boardLeft + 5 * cellSize, boardTop + 2 * cellSize)
        canvas.drawLine(palaceTL.x, palaceTL.y, palaceBR.x, palaceBR.y, boardPaint)
        canvas.drawLine(palaceTR.x, palaceTR.y, palaceBL.x, palaceBL.y, boardPaint)

        // Red palace (bottom, columns 3-5, rows 7-9)
        val palace2TL = PointF(boardLeft + 3 * cellSize, boardTop + 7 * cellSize)
        val palace2TR = PointF(boardLeft + 5 * cellSize, boardTop + 7 * cellSize)
        val palace2BL = PointF(boardLeft + 3 * cellSize, boardTop + 9 * cellSize)
        val palace2BR = PointF(boardLeft + 5 * cellSize, boardTop + 9 * cellSize)
        canvas.drawLine(palace2TL.x, palace2TL.y, palace2BR.x, palace2BR.y, boardPaint)
        canvas.drawLine(palace2TR.x, palace2TR.y, palace2BL.x, palace2BL.y, boardPaint)

        // River text
        boardPaint.color = 0xFF666666.toInt()
        boardPaint.style = Paint.Style.FILL
        boardPaint.textSize = cellSize * 0.4f
        boardPaint.textAlign = Paint.Align.CENTER
        val riverY = boardTop + 4.5f * cellSize
        val textOffset = boardPaint.textSize * 0.35f
        canvas.drawText("楚 河", boardLeft + 2 * cellSize, riverY + textOffset, boardPaint)
        canvas.drawText("漢 界", boardLeft + 6 * cellSize, riverY + textOffset, boardPaint)
    }

    /**
     * Draw column labels for Chinese Chess notation reference.
     *
     * Top: Black's column numbers (1-9, from Black's right = col 0)
     * Bottom: Red's column numbers (九〜一, from Red's right = col 8)
     */
    private fun drawColumnLabels(canvas: Canvas) {
        labelPaint.textSize = cellSize * 0.35f
        labelPaint.textAlign = Paint.Align.CENTER
        labelPaint.style = Paint.Style.FILL

        // --- Bottom: Red's column numbers (col 8→一, col 0→九) ---
        labelPaint.color = 0xFFCC0000.toInt()
        val bottomY = boardTop + 9 * cellSize + cellSize * 0.55f
        for (col in 0..8) {
            val cx = boardLeft + col * cellSize
            canvas.drawText(RED_LABELS[col], cx, bottomY, labelPaint)
        }

        // --- Top: Black's column numbers (col 0→1, col 8→9) ---
        labelPaint.color = 0xFF1A1A1A.toInt()
        val topY = boardTop - cellSize * 0.35f
        for (col in 0..8) {
            val cx = boardLeft + col * cellSize
            canvas.drawText(BLACK_LABELS[col], cx, topY, labelPaint)
        }
    }

    /**
     * Draw pieces at their intersections.
     */
    private fun drawPieces(canvas: Canvas) {
        val board = chessBoard ?: return

        for (row in 0..9) {
            for (col in 0..8) {
                val piece = board.board[row][col] ?: continue
                drawPiece(canvas, piece, row, col)
            }
        }
    }

    /**
     * Draw a single piece at the given intersection.
     */
    private fun drawPiece(canvas: Canvas, piece: ChessPiece, row: Int, col: Int) {
        val cx = boardLeft + col * cellSize
        val cy = boardTop + row * cellSize

        val isRed = piece.color == ChessPiece.PieceColor.RED

        // Piece shadow
        pieceCirclePaint.color = 0x40000000
        pieceCirclePaint.style = Paint.Style.FILL
        canvas.drawCircle(cx + 2f, cy + 2f, pieceRadius, pieceCirclePaint)

        // Piece outer circle (color)
        pieceCirclePaint.color = if (isRed) 0xFFCC0000.toInt() else 0xFF1A1A1A.toInt()
        pieceCirclePaint.style = Paint.Style.FILL
        canvas.drawCircle(cx, cy, pieceRadius, pieceCirclePaint)

        // Piece inner circle (lighter)
        pieceCirclePaint.color = if (isRed) 0xFFEE6666.toInt() else 0xFF444444.toInt()
        canvas.drawCircle(cx, cy, pieceRadius * 0.85f, pieceCirclePaint)

        // Piece text
        pieceTextPaint.textAlign = Paint.Align.CENTER
        pieceTextPaint.color = if (isRed) 0xFFFF0000.toInt() else 0xFF000000.toInt()
        pieceTextPaint.style = Paint.Style.FILL
        pieceTextPaint.isFakeBoldText = true

        // Adjust text size to fit the piece
        val text = piece.displayName
        val maxTextWidth = pieceRadius * 1.4f
        var textSize = pieceRadius * 1.0f
        pieceTextPaint.textSize = textSize
        while (pieceTextPaint.measureText(text) > maxTextWidth && textSize > 8f) {
            textSize -= 1f
            pieceTextPaint.textSize = textSize
        }

        // Draw text centered
        val textY = cy - (pieceTextPaint.descent() + pieceTextPaint.ascent()) / 2f
        canvas.drawText(text, cx, textY, pieceTextPaint)

        // Final outer border
        pieceCirclePaint.color = if (isRed) 0xFF990000.toInt() else 0xFF111111.toInt()
        pieceCirclePaint.style = Paint.Style.STROKE
        pieceCirclePaint.strokeWidth = 2f
        canvas.drawCircle(cx, cy, pieceRadius, pieceCirclePaint)
    }

    /**
     * Convert a touch position to board intersection coordinates.
     */
    private fun pixelToBoard(x: Float, y: Float): Pair<Int, Int>? {
        if (cellSize <= 0) return null

        val col = ((x - boardLeft) / cellSize + 0.5f).toInt()
        val row = ((y - boardTop) / cellSize + 0.5f).toInt()

        if (row < 0 || row > 9 || col < 0 || col > 8) return null

        // Check if touch is within the piece radius of the intersection
        val px = boardLeft + col * cellSize
        val py = boardTop + row * cellSize
        val dist = Math.sqrt(((x - px) * (x - px) + (y - py) * (y - py)).toDouble())

        return if (dist <= pieceRadius * 1.3f) Pair(row, col) else null
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!interactive) return super.onTouchEvent(event)

        if (event.action == MotionEvent.ACTION_UP) {
            val coord = pixelToBoard(event.x, event.y)
            if (coord != null) {
                highlightedRow = coord.first
                highlightedCol = coord.second
                invalidate()
                onIntersectionClicked?.invoke(coord.first, coord.second)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    /** Clear selection highlight */
    fun clearHighlight() {
        highlightedRow = -1
        highlightedCol = -1
        invalidate()
    }
}
