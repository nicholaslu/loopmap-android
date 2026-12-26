# libloopmap_android.so finds these by name.
-keep class loopmap.engine.LoopMapNative { native <methods>; }
-keepclassmembers class * implements loopmap.engine.LoopMapNative$Listener {
    void onProgress(java.lang.String, double);
}
-keep interface loopmap.engine.LoopMapNative$Listener { *; }
