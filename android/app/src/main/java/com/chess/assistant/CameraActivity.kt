package com.chess.assistant

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.provider.Settings
import android.view.View
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.snackbar.Snackbar
import com.google.common.util.concurrent.ListenableFuture
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * CameraActivity (Offline Mode):
 *  1. Shows CameraX preview
 *  2. User presses "拍照识别" to snap a photo
 *  3. Runs ONNX recognition locally on-device (no PC needed)
 *  4. On success → opens CorrectionActivity
 *  5. On failure → shows error, user can retry
 *
 * This is a fully offline rework of the original PC-bridge version.
 * All computation (image recognition + engine analysis) runs on-device.
 */
class CameraActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "CameraActivity"
        private const val MAX_IMAGE_DIM = 1600
    }

    private lateinit var previewView: PreviewView
    private lateinit var btnCapture: Button
    private lateinit var tvOfflineMode: TextView
    private lateinit var loadingOverlay: View
    private lateinit var loadingSpinner: ProgressBar
    private lateinit var loadingText: TextView

    // CameraX
    private var imageCapture: ImageCapture? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var camera: Camera? = null

    // Guard against double-processing after resume
    private var isProcessing = false

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            bindCameraUseCases()
        } else {
            Toast.makeText(this, R.string.permission_camera_denied, Toast.LENGTH_LONG).show()
        }
    }

    // ========================================================================
    // Lifecycle
    // ========================================================================

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_camera)

        initViews()
        waitForOpenCvThenStart()
    }

    override fun onResume() {
        super.onResume()
        isProcessing = false
        if (imageCapture != null) {
            btnCapture.isEnabled = true
        }
    }

    // ========================================================================
    // Initialization
    // ========================================================================

    private fun initViews() {
        previewView = findViewById(R.id.viewFinder)
        btnCapture = findViewById(R.id.btnCapture)
        tvOfflineMode = findViewById(R.id.tvOfflineMode)
        loadingOverlay = findViewById(R.id.loadingOverlay)
        loadingSpinner = findViewById(R.id.loadingSpinner)
        loadingText = findViewById(R.id.loadingText)

        btnCapture.isEnabled = false
        btnCapture.setOnClickListener { takePhoto() }
    }

    private fun waitForOpenCvThenStart() {
        if (ChessApp.isOpenCvReady()) {
            requestCameraPermission()
        } else {
            loadingSpinner.visibility = View.VISIBLE
            loadingText.visibility = View.VISIBLE
            loadingText.text = "初始化 OpenCV…"

            lifecycleScope.launch {
                var attempts = 0
                while (!ChessApp.isOpenCvReady() && attempts < 50) {
                    delay(200)
                    attempts++
                }
                loadingSpinner.visibility = View.GONE
                loadingText.visibility = View.GONE

                if (ChessApp.isOpenCvReady()) {
                    requestCameraPermission()
                } else {
                    Snackbar.make(previewView, "OpenCV 初始化失败，请重试", Snackbar.LENGTH_LONG)
                        .setAction("重试") { waitForOpenCvThenStart() }
                        .show()
                }
            }
        }
    }

    // ========================================================================
    // Camera
    // ========================================================================

    private fun requestCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED -> {
                bindCameraUseCases()
            }
            shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) -> {
                Snackbar.make(previewView, R.string.permission_camera_denied, Snackbar.LENGTH_LONG)
                    .setAction(R.string.open_settings) {
                        startActivity(
                            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                                data = android.net.Uri.fromParts("package", packageName, null)
                            }
                        )
                    }.show()
            }
            else -> {
                requestPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }

    private fun bindCameraUseCases() {
        val cameraProviderFuture: ListenableFuture<ProcessCameraProvider> =
            ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                .setTargetRotation(previewView.display?.rotation ?: android.view.Surface.ROTATION_0)
                .build()

            try {
                cameraProvider?.unbindAll()
                camera = cameraProvider?.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture
                )
                btnCapture.isEnabled = true
            } catch (e: Exception) {
                android.util.Log.e("Camera", "Camera bind failed", e)
                Snackbar.make(previewView, "相机启动失败: ${e.localizedMessage}", Snackbar.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    // ========================================================================
    // Photo Capture → Local ONNX Recognition (fully offline)
    // ========================================================================

    private fun takePhoto() {
        val capture = imageCapture ?: return
        if (isProcessing) return
        btnCapture.isEnabled = false
        isProcessing = true

        val photoFile = java.io.File.createTempFile("chess_", ".jpg", cacheDir)
        val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile).build()

        capture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    val mat = try {
                        org.opencv.imgcodecs.Imgcodecs.imread(photoFile.absolutePath)
                    } catch (e: Exception) {
                        android.util.Log.w(TAG, "imread failed: ${e.message}")
                        null
                    }

                    if (mat != null && !mat.empty()) {
                        val bitmap = Bitmap.createBitmap(
                            mat.cols(), mat.rows(), Bitmap.Config.ARGB_8888
                        )
                        org.opencv.android.Utils.matToBitmap(mat, bitmap)
                        mat.release()
                        recognizeLocally(bitmap)
                    } else {
                        mat?.release()
                        android.util.Log.w(TAG, "imread empty, fallback to BitmapFactory")
                        val opts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                        }
                        val bitmap = BitmapFactory.decodeFile(photoFile.absolutePath, opts)
                        if (bitmap != null) {
                            recognizeLocally(bitmap)
                        } else {
                            onCaptureError("无法加载拍摄的照片")
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    onCaptureError("拍照失败: ${exception.localizedMessage}")
                    resumeCapture()
                }
            }
        )
    }

    /**
     * Run ONNX board recognition locally on the device — no PC needed.
     *
     * Uses OfflineEngineManager which loads ONNX models, runs inference,
     * then immediately releases them to free memory.
     */
    private fun recognizeLocally(bitmap: Bitmap) {
        showLoading(true)
        loadingText.text = "加载神经网络模型…"

        lifecycleScope.launch(Dispatchers.IO) {
            val scope = this
            val scaled = downscaleBitmap(bitmap)

            // Run heavy ONNX inference on IO thread
            OfflineEngineManager.recognizeBoard(
                context = this@CameraActivity,
                bitmap = scaled
            ) { fen, confidence, warpedBitmap ->

                // Switch to Main thread for UI updates
                scope.launch(Dispatchers.Main) {
                    showLoading(false)

                    if (fen != null) {
                        android.util.Log.d(TAG, "Local recognition: fen=$fen, conf=$confidence")
                        val intent = Intent(this@CameraActivity, CorrectionActivity::class.java).apply {
                            putExtra("FEN", fen)
                            putExtra("CONFIDENCE", confidence)
                            putExtra("SOURCE", "local_onnx")
                        }
                        startActivity(intent)
                    } else {
                        val errMsg = OfflineEngineManager.progressMessage
                        android.util.Log.w(TAG, "Local recognition failed: $errMsg")
                        Snackbar.make(previewView, "识别失败: $errMsg", Snackbar.LENGTH_LONG)
                            .setAction("重试") { resumeCapture() }
                            .show()
                        resumeCapture()
                    }
                }
            }
        }
    }

    private fun onCaptureError(message: String) {
        showLoading(false)
        isProcessing = false
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    private fun showLoading(show: Boolean) {
        loadingOverlay.visibility = if (show) View.VISIBLE else View.GONE
        loadingSpinner.visibility = if (show) View.VISIBLE else View.GONE
        loadingText.visibility = if (show) View.VISIBLE else View.GONE
    }

    private fun resumeCapture() {
        btnCapture.isEnabled = true
        isProcessing = false
    }

    /**
     * Downscale a bitmap so the longest edge is ≤ MAX_IMAGE_DIM.
     */
    private fun downscaleBitmap(bitmap: Bitmap): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val long = maxOf(w, h)
        if (long <= MAX_IMAGE_DIM) return bitmap

        val scale = MAX_IMAGE_DIM.toFloat() / long
        val newW = (w * scale).toInt()
        val newH = (h * scale).toInt()
        val scaled = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        if (scaled !== bitmap) bitmap.recycle()
        return scaled
    }
}
