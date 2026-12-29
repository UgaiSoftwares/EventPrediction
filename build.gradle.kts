plugins {
    kotlin("jvm") version "2.4.21"
    application
    id("org.jlleitschuh.gradle.ktlint") version "15.0.0"
}

repositories {
    mavenCentral()
}

kotlin {
    jvmToolchain(21)
}

dependencies {
    implementation("org.apache.jena:jena-arq:6.2.0")
    implementation("ai.djl:api:0.41.0")
    runtimeOnly("ai.djl.pytorch:pytorch-engine:0.41.0")
}

ktlint {
    version.set("2.0.0")
}

application {
    mainClass.set("eventprediction.MainKt")
}
