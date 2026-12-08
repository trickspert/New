plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "app.geofinder"
    compileSdk = 36

    defaultConfig {
        applicationId = "app.geofinder.offline"
        minSdk = 28 // Android 9: ImageDecoder (HEIC, automatic rotation)
        targetSdk = 36
        versionCode = 1
        versionName = "1.0.0"
        // 64-bit ARM phones + x86_64 emulators. ONNX Runtime ships ~20 MB of native code per ABI.
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Signed with the local debug key so the APK installs directly (sideloading).
            // For Play Store distribution, configure your own release keystore here.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    // Models are memory-mapped straight out of the APK, so they must be stored uncompressed.
    androidResources { noCompress += listOf("onnx", "bin") }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { jniLibs.useLegacyPackaging = false }
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

// Fail early with a clear message if the models haven't been exported.
val checkModels by tasks.registering {
    val f = file("src/main/assets/models/geoclip_image_int8.onnx")
    doLast {
        if (!f.exists()) throw GradleException(
            "Model files missing. Run: python scripts/export_mobile.py  (from the repository root) first."
        )
    }
}
tasks.named("preBuild") { dependsOn(checkModels) }

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("androidx.activity:activity-ktx:1.13.0")
    implementation("androidx.webkit:webkit:1.18.0")
}
