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
        maven { url = uri("https://jitpack.io") }
    }
}

rootProject.name = "ChessAssistant"
include(":app")

// OpenCV Android SDK — points to extracted SDK directory
val opencvSdkDir = File(rootDir.parentFile, "OpenCV-android-sdk/sdk")
if (opencvSdkDir.exists()) {
    include(":opencv")
    project(":opencv").projectDir = opencvSdkDir
}
