pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "GeoFinder"
include(":core")
// The Android app needs the Android SDK; skip it with -PcoreOnly to build/test the core on any JVM.
if (!providers.gradleProperty("coreOnly").isPresent) include(":app")
