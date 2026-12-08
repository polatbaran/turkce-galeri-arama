plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
  alias(libs.plugins.ksp)
}

// Model files are produced by ml/export_onnx.py, ml/quantize.py and ml/make_android_fixtures.py into <repo>/models
// (git-ignored) and copied into the assets before every build.
val copyModels = tasks.register<Sync>("copyModels") {
  val models = rootProject.layout.projectDirectory.dir("../models").asFile
  val required = listOf("text_encoder_int8.onnx", "image_encoder_int8.onnx", "tokenizer/vocab.txt")
  required.forEach {
    check(File(models, it).exists()) { "models/$it missing: run the scripts in ml/ first" }
  }
  from(required.map { File(models, it) })
  into(layout.projectDirectory.dir("src/main/assets"))
}
tasks.matching { it.name.matches(Regex("pre.*Build")) }.configureEach { dependsOn(copyModels) }

android {
  namespace = "io.github.polatbaran.galeriarama"
  compileSdk = 37
  defaultConfig {
    applicationId = "io.github.polatbaran.galeriarama"
    minSdk = 29
    targetSdk = 36
    versionCode = 1
    versionName = "0.1"
    testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
  }

  // One APK per ABI: arm64-v8a for phones, x86_64 for the emulator (sizes reported separately).
  splits {
    abi {
      isEnable = true
      reset()
      include("arm64-v8a", "x86_64")
      isUniversalApk = false
    }
  }

  buildTypes {
    release {
      // Signed with the debug key so the release build can be installed for measurements.
      signingConfig = signingConfigs.getByName("debug")
      isMinifyEnabled = false
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    aidl = false
    buildConfig = false
    shaders = false
  }
  androidResources { noCompress += listOf("onnx") }

  packaging {
    resources {
      excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
  }
}

kotlin {
  jvmToolchain(17)
}

dependencies {
  val composeBom = platform(libs.androidx.compose.bom)
  implementation(composeBom)
  androidTestImplementation(composeBom)

  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.lifecycle.runtime.ktx)
  implementation(libs.androidx.activity.compose)
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)

  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  debugImplementation(libs.androidx.compose.ui.tooling)

  implementation(libs.onnxruntime.android)
  implementation(libs.androidx.room.runtime)
  implementation(libs.androidx.room.ktx)
  ksp(libs.androidx.room.compiler)
  implementation(libs.androidx.work.runtime.ktx)
  implementation(libs.coil.compose)

  testImplementation(libs.junit)
  testImplementation(libs.json)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
}
