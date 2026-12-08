plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    testImplementation(kotlin("test-junit5"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    // Desktop build of the same ONNX Runtime the app uses, to check the models in unit tests.
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    testImplementation("org.json:json:20260814")
}

tasks.test {
    useJUnitPlatform()
    maxHeapSize = "4g"
    // Exported assets (scripts/export_mobile.py) and golden reference data; tests that need them are skipped if absent.
    systemProperty("geofinder.assets", providers.gradleProperty("geofinderAssets")
        .getOrElse(rootProject.file("app/src/main/assets").absolutePath))
    systemProperty("geofinder.golden", providers.gradleProperty("geofinderGolden")
        .getOrElse(file("src/test/resources/golden").absolutePath))
    testLogging { events("passed", "skipped", "failed"); showStandardStreams = true }
}
