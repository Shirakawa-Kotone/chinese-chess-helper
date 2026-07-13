package com.chess.assistant.ui

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.GridLayout
import android.widget.TextView
import com.google.android.material.bottomsheet.BottomSheetDialogFragment
import com.chess.assistant.R
import com.chess.assistant.model.ChessPiece

/**
 * Bottom sheet dialog for selecting/replacing a piece on the board.
 * Shows all possible piece types for both colors plus an empty slot option.
 */
class PieceSelectorBottomSheet : BottomSheetDialogFragment() {

    private var selectedRow: Int = -1
    private var selectedCol: Int = -1
    private var currentPiece: ChessPiece? = null
    private var onPieceSelected: ((ChessPiece?, Int, Int) -> Unit)? = null

    companion object {
        private const val ARG_ROW = "row"
        private const val ARG_COL = "col"
        private const val ARG_COLOR = "color"
        private const val ARG_TYPE = "type"

        fun newInstance(
            row: Int,
            col: Int,
            currentPiece: ChessPiece?
        ): PieceSelectorBottomSheet {
            val fragment = PieceSelectorBottomSheet()
            val args = Bundle()
            args.putInt(ARG_ROW, row)
            args.putInt(ARG_COL, col)
            currentPiece?.let {
                args.putInt(ARG_COLOR, it.color.ordinal)
                args.putInt(ARG_TYPE, it.type.ordinal)
            }
            fragment.arguments = args
            return fragment
        }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        return inflater.inflate(R.layout.fragment_piece_selector, container, false)
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        selectedRow = arguments?.getInt(ARG_ROW, -1) ?: -1
        selectedCol = arguments?.getInt(ARG_COL, -1) ?: -1
        val colorOrdinal = arguments?.getInt(ARG_COLOR, -1) ?: -1
        val typeOrdinal = arguments?.getInt(ARG_TYPE, -1) ?: -1

        if (colorOrdinal >= 0 && typeOrdinal >= 0) {
            currentPiece = ChessPiece(
                ChessPiece.PieceType.entries[typeOrdinal],
                ChessPiece.PieceColor.entries[colorOrdinal],
                selectedRow, selectedCol
            )
        }

        // Set position hint
        val positionHint = view.findViewById<TextView>(R.id.tvPositionHint)
        val fileChar = ('a' + selectedCol).toChar()
        positionHint.text = "位置: ${fileChar}${selectedRow} (行$selectedRow, 列$selectedCol)"

        // Build piece buttons
        val grid = view.findViewById<GridLayout>(R.id.gridPieces)
        grid.removeAllViews()

        // Add "Empty" button
        addPieceButton(grid, null)

        // Add all piece types for both colors
        for (color in ChessPiece.PieceColor.entries) {
            for (type in ChessPiece.PieceType.entries) {
                val piece = ChessPiece(type, color, selectedRow, selectedCol)
                addPieceButton(grid, piece)
            }
        }

        // Highlight the current piece
        if (currentPiece != null) {
            for (i in 0 until grid.childCount) {
                val child = grid.getChildAt(i)
                val tag = child.tag
                if (tag is ChessPiece &&
                    tag.type == currentPiece!!.type &&
                    tag.color == currentPiece!!.color
                ) {
                    child.setBackgroundColor(0x22000000.toInt())  // light highlight
                    child.alpha = 1.0f
                }
            }
        }
    }

    private fun addPieceButton(grid: GridLayout, piece: ChessPiece?) {
        val button = Button(requireContext())
        val params = GridLayout.LayoutParams().apply {
            width = 0
            height = GridLayout.LayoutParams.WRAP_CONTENT
            columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f)
            setMargins(4, 4, 4, 4)
        }

        if (piece == null) {
            button.text = "空"
            button.setTextColor(0xFF666666.toInt())
            button.setBackgroundResource(android.R.drawable.btn_default)
        } else {
            val isRed = piece.color == ChessPiece.PieceColor.RED
            button.text = piece.displayName
            button.setTextColor(if (isRed) 0xFFFF0000.toInt() else 0xFF000000.toInt())
            button.setBackgroundResource(
                if (isRed) android.R.drawable.btn_default
                else android.R.drawable.btn_default
            )
        }

        button.tag = piece
        button.layoutParams = params
        button.setTextSize(14f)
        button.isAllCaps = false

        button.setOnClickListener {
            onPieceSelected?.invoke(piece, selectedRow, selectedCol)
            dismiss()
        }

        grid.addView(button)
    }

    fun setOnPieceSelectedListener(listener: (ChessPiece?, Int, Int) -> Unit) {
        onPieceSelected = listener
    }
}
