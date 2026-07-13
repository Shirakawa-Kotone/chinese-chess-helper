package com.chess.assistant.ui

import android.animation.ValueAnimator
import android.graphics.*
import android.graphics.drawable.Drawable
import android.view.animation.LinearInterpolator
import com.chess.assistant.model.FENConverter
import kotlin.math.*

/**
 * Draws an animated arrow on a chess board canvas.
 * The arrow goes from a source intersection to a destination intersection,
 * representing the engine's recommended move.
 *
 * @param fromUci Source position in UCI notation (e.g., "h2")
 * @param toUci   Destination position in UCI notation (e.g., "e2")
 * @param arrowColor   Arrow color (default: red)
 */
class ArrowDrawable(
    private val fromUci: String,
    private val toUci: String,
    private var arrowColor: Int = 0xFF39C5BB.toInt()
) : Drawable() {

    /** Arrow head size in pixels */
    private val arrowHeadSize = 28f

    /** Arrow stroke width */
    private val strokeWidth = 12f

    /** Blinking animation */
    private var animator: ValueAnimator? = null
    private var blinkAlpha = 1.0f

    /** Current alpha value (0-255) */
    private var currentAlpha = 255

    // Board grid parameters (set when drawing)
    private var cellSize = 0f
    private var offsetX = 0f
    private var offsetY = 0f

    /** Parse UCI coordinates */
    private var fromCol: Int = 0
    private var fromRow: Int = 0
    private var toCol: Int = 0
    private var toRow: Int = 0

    init {
        val fromCoord = FENConverter.fromUciPosition(fromUci)
        val toCoord = FENConverter.fromUciPosition(toUci)
        if (fromCoord != null && toCoord != null) {
            fromRow = fromCoord.first
            fromCol = fromCoord.second
            toRow = toCoord.first
            toCol = toCoord.second
        }
    }

    /**
     * Convert board coordinates to pixel position on the canvas.
     */
    private fun boardToPixel(row: Int, col: Int): PointF {
        return PointF(
            offsetX + col * cellSize,
            offsetY + row * cellSize
        )
    }

    /** Start the blinking animation */
    fun startBlinking() {
        animator?.cancel()
        animator = ValueAnimator.ofFloat(0.5f, 1.0f).apply {
            duration = 600
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            interpolator = LinearInterpolator()
            addUpdateListener { anim ->
                blinkAlpha = anim.animatedValue as Float
                invalidateSelf()
            }
            start()
        }
    }

    /** Stop blinking */
    fun stopBlinking() {
        animator?.cancel()
        animator = null
        blinkAlpha = 1.0f
        invalidateSelf()
    }

    override fun draw(canvas: Canvas) {
        val rect = bounds
        cellSize = rect.height() / 9f
        offsetX = rect.left.toFloat()
        offsetY = rect.top.toFloat()

        val from = boardToPixel(fromRow, fromCol)
        val to = boardToPixel(toRow, toCol)
        val baseAlpha = (currentAlpha * blinkAlpha).toInt()

        // Arrow direction angle (radians), source → destination
        val angle = atan2((to.y - from.y).toDouble(), (to.x - from.x).toDouble()).toFloat()

        // Shorten ends to avoid overlapping piece circles
        val shorten = cellSize * 0.22f
        val sx = from.x + cos(angle.toDouble()).toFloat() * shorten
        val sy = from.y + sin(angle.toDouble()).toFloat() * shorten
        val tx = to.x - cos(angle.toDouble()).toFloat() * shorten
        val ty = to.y - sin(angle.toDouble()).toFloat() * shorten

        // Arrowhead V — two wing points extending back from tip
        val headLen = cellSize * 0.55f
        val spread = 0.48  // ~27.5° each wing, ~55° total V
        val w1x = tx - cos(angle.toDouble() - spread).toFloat() * headLen
        val w1y = ty - sin(angle.toDouble() - spread).toFloat() * headLen
        val w2x = tx - cos(angle.toDouble() + spread).toFloat() * headLen
        val w2y = ty - sin(angle.toDouble() + spread).toFloat() * headLen

        // Draw order: shadow → shaft → head

        // 1. Shadow glow (behind everything)
        val shadow = Paint().apply {
            color = arrowColor
            alpha = (baseAlpha * 0.2f).toInt()
            strokeWidth = strokeWidth * 3f
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            isAntiAlias = true
        }
        canvas.drawLine(sx, sy, tx, ty, shadow)

        // 2. Main shaft
        val shaft = Paint().apply {
            color = arrowColor
            alpha = baseAlpha
            strokeWidth = this@ArrowDrawable.strokeWidth
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            isAntiAlias = true
        }
        canvas.drawLine(sx, sy, tx, ty, shaft)

        // 3. Arrow head: filled triangle with crisp outline
        val headPath = Path().apply {
            moveTo(tx, ty)
            lineTo(w1x, w1y)
            lineTo(w2x, w2y)
            close()
        }
        val headFill = Paint().apply {
            color = arrowColor
            alpha = baseAlpha
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        canvas.drawPath(headPath, headFill)

        val headStroke = Paint().apply {
            color = arrowColor
            alpha = baseAlpha
            style = Paint.Style.STROKE
            strokeWidth = 2f
            strokeJoin = Paint.Join.ROUND
            isAntiAlias = true
        }
        canvas.drawPath(headPath, headStroke)
    }

    override fun setAlpha(alpha: Int) {
        currentAlpha = alpha
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        // Not needed
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}
