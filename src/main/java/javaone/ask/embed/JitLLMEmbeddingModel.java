package javaone.ask.embed;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.beehive.jitllm.api.EmbeddingSession;
import org.beehive.jitllm.api.LocalModel;
import org.beehive.jitllm.api.LocalModels;
import org.beehive.jitllm.api.ModelOptions;
import org.beehive.jitllm.api.TextGenerationModel;

/**
 * A LangChain4j {@link EmbeddingModel} on the GPU: Qwen3-Embedding in jitLLM, through TornadoVM. The vector is the
 * model's last-token hidden state, L2-normalised ({@link EmbeddingSession}).
 *
 * <p>Queries get Qwen3-Embedding's instruction prefix; documents are embedded as they are, as the model is trained.
 */
public final class JitLLMEmbeddingModel implements EmbeddingModel, AutoCloseable {

    /** Qwen3-Embedding's query instruction for retrieval. */
    public static final String QUERY_PREFIX =
            "Instruct: Given a question about Java, retrieve passages of OpenJDK documentation that answer it\nQuery:";

    private final LocalModel model;
    private final EmbeddingSession session;
    public final long loadMillis;
    private final String name;
    private volatile long lastMillis;
    private volatile int lastTokens;

    public JitLLMEmbeddingModel(Path gguf, int contextLength) {
        long t0 = System.nanoTime();
        System.setProperty("use.tornadovm", "true");
        try {
            this.model = LocalModels.load(gguf, ModelOptions.builder().contextLength(contextLength).build());
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        this.session = EmbeddingSession.open((TextGenerationModel) model);
        this.loadMillis = (System.nanoTime() - t0) / 1_000_000;
        this.name = gguf.getFileName().toString().replaceFirst("\\.gguf$", "");
    }

    @Override
    public synchronized Response<List<Embedding>> embedAll(List<TextSegment> segments) {
        List<Embedding> out = new ArrayList<>(segments.size());
        for (TextSegment s : segments) {
            out.add(Embedding.from(vector(s.text())));
        }
        return Response.from(out);
    }

    /** One text, as a document. */
    public synchronized float[] vector(String text) {
        long t0 = System.nanoTime();
        float[] v = session.embed(text);
        lastMillis = (System.nanoTime() - t0) / 1_000_000;
        lastTokens = session.tokens(text).size() + 1;
        return v;
    }

    /** A question, with the retrieval instruction in front. */
    public float[] embedQuery(String question) {
        return vector(QUERY_PREFIX + question);
    }

    /** The GGUF's name, without the extension. */
    public String name() {
        return name;
    }

    /** Milliseconds of the last {@link #vector} on the GPU. */
    public long lastMillis() {
        return lastMillis;
    }

    public int lastTokens() {
        return lastTokens;
    }

    @Override
    public int dimension() {
        return session.dimension();
    }

    @Override
    public void close() {
        session.close();
        model.close();
    }
}
