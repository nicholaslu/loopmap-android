package loopmap.engine

/**
 * Kotlin binding of libloopmap_android.so: camera poses from a folder of images (LoopMap).
 * Options and the output: native/include/loopmap_api.h. The model file is separate, not in this AAR.
 * run() blocks for minutes: call it from a worker thread; cancel() may be called from any thread.
 */
object LoopMapNative {
    init { System.loadLibrary("loopmap_android") }

    const val OK = 0
    const val BAD_OPTIONS = 1
    const val FAILED = 2
    const val CANCELLED = 3

    fun interface Listener {
        /** On the thread that called run(). stage: images, encoder, trunk or head; fraction: 0 to 1 of the whole job. */
        fun onProgress(stage: String, fraction: Double)
    }

    @JvmStatic external fun version(): String
    @JvmStatic external fun create(): Long
    /** options: "key=value" lines. Returns OK or an error code; then see lastError(). */
    @JvmStatic external fun run(handle: Long, options: String, listener: Listener?): Int
    @JvmStatic external fun cancel(handle: Long)
    @JvmStatic external fun lastError(handle: Long): String
    /** JSON: device, times, peak memory. */
    @JvmStatic external fun report(handle: Long): String
    /** Not while run() is active. */
    @JvmStatic external fun destroy(handle: Long)
}
