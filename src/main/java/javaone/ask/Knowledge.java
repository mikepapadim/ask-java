package javaone.ask;

import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import javaone.ask.corpus.Corpus;
import javaone.ask.embed.JitLLMEmbeddingModel;
import javaone.ask.store.JVectorStore;
import javaone.ask.store.Projection;
import org.eclipse.microprofile.config.inject.ConfigProperty;

/**
 * What the app knows: the chunks, their vectors in a JVector graph built on the GPU at start-up, and the
 * embedding model that turns a question into a vector (also on the GPU). Also how this process started.
 */
@ApplicationScoped
public class Knowledge {

    @ConfigProperty(name = "ask.data", defaultValue = "data")
    Path data;

    @ConfigProperty(name = "ask.jeps", defaultValue = "corpus/jeps")
    Path jepPages;

    @ConfigProperty(name = "ask.embedding-model")
    Path embeddingModel;

    @ConfigProperty(name = "ask.gpu-index", defaultValue = "true")
    boolean gpuIndex;

    @ConfigProperty(name = "quarkus.http.port", defaultValue = "8080")
    int port;

    List<Corpus.Chunk> chunks;
    JVectorStore store;
    Projection map;
    /** Per chunk: its index in {@link Corpus#AREAS}. */
    byte[] areas;
    /** Each JEP's release, status and feature, from its page. */
    Map<String, Corpus.Jep> jepInfo;
    /** Superseded JEP -> the newest delivered JEP of the same feature ("JEP 424" -> "JEP 454"). */
    Map<String, String> newest;
    /** Each JEP's chunks (ordinals), in order. */
    Map<String, List<Integer>> chunksOf;
    JitLLMEmbeddingModel embedder;
    long vectorsLoadMillis;
    int jeps;
    /** From the {@code java} command to the end of start-up, read off the process's own start time. */
    long jvmToReadyMillis;
    /** Whether this JVM runs with a Leyden AOT cache ({@code -XX:AOTCache}). */
    String aotCache;

    void start(@Observes StartupEvent e) throws Exception {
        long t0 = System.nanoTime();
        chunks = Corpus.load(data.resolve("chunks.tsv"));
        List<float[]> vectors = JVectorStore.read(data.resolve("vectors.f32"));
        vectorsLoadMillis = (System.nanoTime() - t0) / 1_000_000;
        if (vectors.size() != chunks.size()) {
            throw new IllegalStateException(vectors.size() + " vectors for " + chunks.size() + " chunks: run bin/index.sh again");
        }
        jeps = (int) chunks.stream().map(Corpus.Chunk::source).distinct().count();
        step(1, "corpus", "%,d chunks of %d JEPs, with their vectors, from %s", vectorsLoadMillis, chunks.size(), jeps, data);
        store = JVectorStore.build(vectors, gpuIndex);
        step(2, "index", "JVector graph over %,d x %d vectors, built on the %s: %s", store.report.millis(),
                store.report.size(), store.report.dimension(), store.report.where(), store.report.detail());
        map = Projection.build(vectors, gpuIndex);
        jepInfo = Corpus.jeps(jepPages);
        newest = Corpus.newest(jepInfo);
        chunksOf = new HashMap<>();
        areas = new byte[chunks.size()];
        for (int i = 0; i < areas.length; i++) {
            String src = chunks.get(i).source();
            var info = jepInfo.get(src);
            areas[i] = (byte) Corpus.AREAS.indexOf(info != null ? info.area() : "other");
            chunksOf.computeIfAbsent(src, k -> new ArrayList<>()).add(i);
        }
        step(3, "map", "the page's map of the corpus: 2 principal components by power iteration, %d TornadoVM kernel launches on the %s",
                map.report.millis(), map.report.iterations() * 4, map.report.where());
        embedder = new JitLLMEmbeddingModel(embeddingModel, 1024);
        step(4, "embeddings", "%s on the GPU (jitLLM + TornadoVM): turns each question into a vector",
                embedder.loadMillis, embedder.name());
        System.out.printf("  5  answers     Qwen3.8-27B on the GPU (Quarkus LangChain4j jitLLM): loads with the first question%n");
        aotCache = ManagementFactory.getRuntimeMXBean().getInputArguments().stream()
                .filter(a -> a.startsWith("-XX:AOTCache=")).map(a -> a.substring("-XX:AOTCache=".length())).findFirst().orElse(null);
        jvmToReadyMillis = ProcessHandle.current().info().startInstant()
                .map(s -> Duration.between(s, Instant.now()).toMillis()).orElse(-1L);
        System.out.printf("%n  Java %s, %s: ready %,d ms after `java` started%n", Runtime.version().feature(),
                aotCache != null ? "Leyden AOT cache " + Path.of(aotCache).getFileName() : "no AOT cache (bin/train-aot.sh makes one)",
                jvmToReadyMillis);
        System.out.printf("  Open http://localhost:%d%n%n", port);
    }

    private static void step(int n, String name, String what, long millis, Object... args) {
        if (n == 1) System.out.printf("%nAsk Java: starting%n");
        System.out.printf("  %d  %-11s %-100s %,7d ms%n", n, name, what.formatted(args), millis);
    }

    void stop(@Observes ShutdownEvent e) {
        if (embedder != null) embedder.close();
    }

    public List<Corpus.Chunk> chunks() {
        return chunks;
    }

    public JVectorStore store() {
        return store;
    }

    public Projection map() {
        return map;
    }

    public byte[] areas() {
        return areas;
    }

    /** The JEP's page facts, or null for a source without a page. */
    public Corpus.Jep jep(String source) {
        return jepInfo.get(source);
    }

    /** The newest delivered JEP of this JEP's feature, or the JEP itself when nothing supersedes it. */
    public String newest(String source) {
        return newest.getOrDefault(source, source);
    }

    public List<Integer> chunksOf(String source) {
        return chunksOf.getOrDefault(source, List.of());
    }

    public JitLLMEmbeddingModel embedder() {
        return embedder;
    }

    /** How this process started, for the page. */
    Map<String, Object> startup() {
        return Map.of("jvmToReadyMillis", jvmToReadyMillis, "leyden", aotCache != null, "aotCache",
                aotCache != null ? Path.of(aotCache).getFileName().toString() : "", "corpusMillis", vectorsLoadMillis,
                "jeps", jeps);
    }
}
