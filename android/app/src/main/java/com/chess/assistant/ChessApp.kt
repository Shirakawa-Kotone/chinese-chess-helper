package com.chess.assistant

import android.app.Application
import android.util.Log

/**
 * Application class — loads the OpenCV native library directly.
 * The .so files are bundled in the APK via the OpenCV module's jniLibs.
 */
class ChessApp : Application() {

    companion object {
        private const val TAG = "ChessApp"
        private var openCvInitialized = false

        fun isOpenCvReady(): Boolean = openCvInitialized
    }

    override fun onCreate() {
        super.onCreate()
        loadOpenCV()
    }

    private fun loadOpenCV() {
        try {
            System.loadLibrary("opencv_java4")
            openCvInitialized = true
            Log.d(TAG, "OpenCV native library loaded successfully")
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Failed to load OpenCV native library: ${e.message}")

            // Fallback: try OpenCVLoader.initDebug()
            try {
                val loaded = org.opencv.android.OpenCVLoader.initDebug()
                if (loaded) {
                    openCvInitialized = true
                    Log.d(TAG, "OpenCV initialized via initDebug fallback")
                } else {
                    Log.e(TAG, "OpenCVLoader.initDebug() also returned false")
                }
            } catch (e2: Exception) {
                Log.e(TAG, "All OpenCV initialization methods failed: ${e2.message}")
            }
        }
    }
}
