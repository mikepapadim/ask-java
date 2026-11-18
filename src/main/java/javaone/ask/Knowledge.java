package javaone.ask;

import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import java.nio.file.Path;
import java.util.List;
import javaone.ask.corpus.Corpus;
import javaone.ask.embed.JitLLMEmbeddingModel;
import javaone.ask.store.JVectorStore;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;

/**
 * What the app knows: the chunks, their vectors in a JVector graph built on the GPU at start-up, and the
 * embedding model that turns a question into a vector (also on the GPU).
 */
@ApplicationScoped
public class Knowledge {

    private static final Logger LOG = Logger.getLogger(Knowledge.class);

    @ConfigProperty(name = "ask.data", defaultValue = "data")
    Path data;

    @ConfigProperty(name = "ask.embedding-model")
    Path embeddingModel;

    @ConfigProperty(name = "ask.gpu-index", defaultValue = "true")
    boolean gpuIndex;

    List<Corpus.Chunk> chunks;
    JVectorStore store;
    JitLLMEmbeddingModel embedder;
    long vectorsLoadMillis;

    void start(@Observes StartupEvent e) throws Exception {
        long t0 = System.nanoTime();
        chunks = Corpus.load(data.resolve("chunks.tsv"));
        List<float[]> vectors = JVectorStore.read(data.resolve("vectors.f32"));
        vectorsLoadMillis = (System.nanoTime() - t0) / 1_000_000;
        if (vectors.size() != chunks.size()) {
            throw new IllegalStateException(vectors.size() + " vectors for " + chunks.size() + " chunks: run the indexer again");
        }
        LOG.infof("%,d chunks and vectors loaded in %d ms", chunks.size(), vectorsLoadMillis);
        store = JVectorStore.build(vectors, gpuIndex);
        LOG.infof("JVector graph: %,d x %d built on the %s in %,d ms (%s)", store.report.size(), store.report.dimension(),
                store.report.where(), store.report.millis(), store.report.detail());
        embedder = new JitLLMEmbeddingModel(embeddingModel, 1024);
        LOG.infof("%s on the GPU, loaded in %,d ms", embedder.name(), embedder.loadMillis);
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

    public JitLLMEmbeddingModel embedder() {
        return embedder;
    }
}
