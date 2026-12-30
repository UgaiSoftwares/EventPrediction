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
    implementation("ai.djl.huggingface:tokenizers:0.41.0")
    implementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    runtimeOnly("ai.djl.pytorch:pytorch-engine:0.41.0")
    testImplementation("junit:junit:4.13.2")
}

ktlint {
    version.set("2.0.0")
}

application {
    mainClass.set("eventprediction.MainKt")
}

// The published jRDF2Vec jar bundles an older Jena. Keep only its walk index on our classpath.
val jrdf2vec =
    configurations.create("jrdf2vec") {
        isTransitive = false
    }

val jrdf2vecWalkIndex =
    tasks.register<Jar>("jrdf2vecWalkIndex") {
        archiveBaseName.set("jrdf2vec-walk-index")
        archiveVersion.set("1.2")
        from({ jrdf2vec.map { zipTree(it) } }) {
            include("de/uni_mannheim/informatik/dws/jrdf2vec/walk_generation/data_structures/**")
            include("META-INF/LICENSE*")
        }
    }

dependencies {
    add(jrdf2vec.name, "de.uni-mannheim.informatik.dws:jrdf2vec:1.2")
    implementation(files(jrdf2vecWalkIndex))
}
