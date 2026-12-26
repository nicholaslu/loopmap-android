// The library as an AAR: libloopmap_android.so, its Kotlin class, the R8 rules the JNI code needs and
// the licence texts. The model is not inside. ../../build_android.sh puts the files into place.
plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "loopmap.engine"
    compileSdk = 35
    ndkVersion = "27.3.13750724"
    buildToolsVersion = "35.0.0"

    defaultConfig {
        minSdk = 26
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    packaging {
        // Stripped by build_android.sh already; keep it byte-identical.
        jniLibs.keepDebugSymbols += "**/libloopmap_android.so"
    }
}
