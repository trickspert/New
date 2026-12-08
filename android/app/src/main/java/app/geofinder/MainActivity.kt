package app.geofinder

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Base64
import android.util.Log
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.exifinterface.media.ExifInterface
import androidx.webkit.WebViewAssetLoader
import app.geofinder.core.ClipPreprocess
import app.geofinder.core.PhotoInfo
import app.geofinder.core.Place
import app.geofinder.core.Report
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity() {
    private lateinit var web: WebView
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var engine: Engine? = null
    @Volatile private var engineError: String? = null
    @Volatile private var pageReady = false
    private var pendingUri: Uri? = null
    private var useCountryPrior = true
    private var onlineAddress = false

    private val pickImage = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) analyze(uri)
    }

    private val askMediaLocation = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        pickImage.launch(arrayOf("image/*"))
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val loader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()
        web = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = false
            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
                    loader.shouldInterceptRequest(request.url)

                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val url = request.url
                    if (url.host == "appassets.androidplatform.net") return false
                    openExternal(url.toString()) // links (Google Maps etc.) open in their own apps
                    return true
                }

                override fun onPageFinished(view: WebView, url: String) {
                    pageReady = true
                    pushEngineState()
                    pendingUri?.let { pendingUri = null; analyze(it) }
                }
            }
            addJavascriptInterface(Bridge(), "Android")
        }
        setContentView(web)
        web.loadUrl("https://appassets.androidplatform.net/assets/web/index.html")

        worker.execute {
            try {
                engine = Engine.load(applicationContext) { msg -> js("onEngineStatus(${q(msg)}, false)") }
            } catch (t: Throwable) {
                Log.e(TAG, "engine load failed", t)
                engineError = "Could not load the AI models: ${t.message}"
            }
            pushEngineState()
        }
        handleShare(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShare(intent)
    }

    override fun onDestroy() {
        worker.shutdownNow()
        engine?.close()
        super.onDestroy()
    }

    private fun handleShare(intent: Intent?) {
        if (intent?.action != Intent.ACTION_SEND) return
        val uri = if (Build.VERSION.SDK_INT >= 33) intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        else @Suppress("DEPRECATION") intent.getParcelableExtra(Intent.EXTRA_STREAM)
        if (uri == null) return
        if (pageReady) analyze(uri) else pendingUri = uri
    }

    private fun pushEngineState() {
        if (!pageReady) return
        when {
            engineError != null -> js("onEngineStatus(${q(engineError!!)}, false, true)")
            engine != null -> js("onEngineStatus('Ready. Choose a photo.', true)")
        }
    }

    inner class Bridge {
        @JavascriptInterface
        fun pickPhoto() = runOnUiThread {
            val needAsk = Build.VERSION.SDK_INT >= 29 &&
                checkSelfPermission(Manifest.permission.ACCESS_MEDIA_LOCATION) != PackageManager.PERMISSION_GRANTED
            if (needAsk) askMediaLocation.launch(Manifest.permission.ACCESS_MEDIA_LOCATION)
            else pickImage.launch(arrayOf("image/*"))
        }

        @JavascriptInterface
        fun setOptions(countryPrior: Boolean, online: Boolean) {
            useCountryPrior = countryPrior
            onlineAddress = online
        }

        @JavascriptInterface
        fun openUrl(url: String) = openExternal(url)
    }

    private fun openExternal(url: String) {
        if (!(url.startsWith("https://") || url.startsWith("geo:"))) return
        runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) }
    }

    // ------------------------------------------------------------------------------------- analysis
    private fun analyze(uri: Uri) {
        js("onBusy('Reading photo…')")
        worker.execute {
            try {
                val eng = engine ?: run {
                    js("onBusy('Still loading the AI models, the photo will be analysed in a moment…')")
                    while (engine == null && engineError == null) Thread.sleep(200)
                    engine ?: throw IllegalStateException(engineError)
                }
                val photo = readExif(uri)
                val bitmap = decode(uri)
                js("onPreview(${q(previewDataUrl(bitmap))})")
                js("onBusy('Looking at the photo… (a few seconds)')")
                val pixels = IntArray(bitmap.width * bitmap.height)
                bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                val rgb = ClipPreprocess.Rgb.fromArgb(pixels, bitmap.width, bitmap.height)
                bitmap.recycle()
                val model = eng.locator.locate(rgb, useCountryPrior)
                val exifPlace: Place? = if (photo.hasGps) eng.locator.places.describe(photo.lat!!, photo.lon!!) else null
                js("onResult(${Report.json(model, photo, exifPlace)})")
                if (onlineAddress) {
                    val (lat, lon) = if (photo.hasGps) photo.lat!! to photo.lon!! else model.regions[0].lat to model.regions[0].lon
                    nominatim(lat, lon, if (photo.hasGps) 16 else 10)?.let { js("onAddress(${q(it)})") }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "analysis failed", t)
                js("onError(${q(t.message ?: t.javaClass.simpleName)})")
            }
        }
    }

    /** GPS, camera and date from EXIF. Asks Android for the unredacted file when allowed. */
    private fun readExif(uri: Uri): PhotoInfo {
        val candidates = mutableListOf<Uri>()
        if (Build.VERSION.SDK_INT >= 29 &&
            checkSelfPermission(Manifest.permission.ACCESS_MEDIA_LOCATION) == PackageManager.PERMISSION_GRANTED
        ) {
            runCatching {
                val media = if (MediaStore.AUTHORITY == uri.authority) uri else MediaStore.getMediaUri(this, uri)
                if (media != null) candidates.add(MediaStore.setRequireOriginal(media))
            }
        }
        candidates.add(uri)
        for (u in candidates) {
            val info = runCatching {
                contentResolver.openInputStream(u)!!.use { stream ->
                    val exif = ExifInterface(stream)
                    val ll = exif.latLong
                    val make = exif.getAttribute(ExifInterface.TAG_MAKE)?.trim().orEmpty()
                    val modelName = exif.getAttribute(ExifInterface.TAG_MODEL)?.trim().orEmpty()
                    PhotoInfo(
                        lat = ll?.getOrNull(0), lon = ll?.getOrNull(1),
                        camera = listOf(make, modelName).filter { it.isNotEmpty() }.joinToString(" ").ifEmpty { null },
                        takenAt = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL),
                    )
                }
            }.getOrNull() ?: continue
            if (info.hasGps || u == candidates.last()) return info
        }
        return PhotoInfo()
    }

    /**
     * Decodes with automatic EXIF rotation (like the desktop app). Large photos are decoded at a reduced
     * size whose shortest side stays at least ~3x the model input (336 px), which barely changes the result
     * but keeps memory and time in check.
     */
    private fun decode(uri: Uri): Bitmap {
        val source = ImageDecoder.createSource(contentResolver, uri)
        return ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = false
            val shortest = min(info.size.width, info.size.height)
            var sample = 1
            while (shortest / (sample * 2) >= 1008) sample *= 2
            if (sample > 1) decoder.setTargetSampleSize(sample)
        }.let { if (it.config != Bitmap.Config.ARGB_8888) it.copy(Bitmap.Config.ARGB_8888, false) else it }
    }

    private fun previewDataUrl(b: Bitmap): String {
        val s = 720f / max(b.width, b.height)
        val small = if (s < 1f) Bitmap.createScaledBitmap(b, (b.width * s).toInt(), (b.height * s).toInt(), true) else b
        val out = ByteArrayOutputStream()
        small.compress(Bitmap.CompressFormat.JPEG, 80, out)
        if (small !== b) small.recycle()
        return "data:image/jpeg;base64," + Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
    }

    /** Full address from OpenStreetMap Nominatim (optional, needs internet; one request per photo). */
    private fun nominatim(lat: Double, lon: Double, zoom: Int): String? = runCatching {
        val url = URL("https://nominatim.openstreetmap.org/reverse?format=jsonv2&accept-language=en" +
            "&zoom=$zoom&lat=$lat&lon=$lon")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            setRequestProperty("User-Agent", "GeoFinder-Android/1.0 (offline photo locator)")
            connectTimeout = 6000; readTimeout = 6000
        }
        conn.inputStream.bufferedReader().use { it.readText() }.let { body ->
            Regex("\"display_name\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").find(body)?.groupValues?.get(1)
                ?.replace("\\\"", "\"")?.replace("\\\\", "\\")
        }
    }.getOrNull()

    // ------------------------------------------------------------------------------------- JS glue
    private fun js(code: String) = runOnUiThread { if (pageReady) web.evaluateJavascript(code, null) }

    private fun q(s: String): String = Report.str(StringBuilder(), s).toString()

    companion object {
        private const val TAG = "GeoFinder"
    }
}
