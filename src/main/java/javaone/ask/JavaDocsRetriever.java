package javaone.ask;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import javaone.ask.corpus.Corpus;
import javaone.ask.store.JVectorStore;

/**
 * A LangChain4j {@link ContentRetriever}: the question is embedded on the GPU (Qwen3-Embedding, jitLLM), then the
 * JVector graph returns the nearest chunks. {@link #retrieveTimed} also says how long each step took.
 */
@ApplicationScoped
public class JavaDocsRetriever implements ContentRetriever {

    public static final int TOP_K = 5;

    @Inject
    Knowledge knowledge;

    public record Source(int n, String source, String title, String url, float score, String text) {}

    public record Retrieval(List<Source> sources, long embedMillis, int queryTokens, long searchMicros) {}

    @Override
    public List<Content> retrieve(Query query) {
        List<Content> out = new ArrayList<>();
        for (Source s : retrieveTimed(query.text()).sources()) {
            out.add(Content.from(TextSegment.from(s.text(), Metadata.from(Map.of("source", s.source(), "url", s.url(), "score", s.score())))));
        }
        return out;
    }

    public Retrieval retrieveTimed(String question) {
        var emb = knowledge.embedder();
        float[] q = emb.embedQuery(question);
        long embedMs = emb.lastMillis();
        int qTokens = emb.lastTokens();
        long t0 = System.nanoTime();
        List<JVectorStore.Hit> hits = knowledge.store().search(q, TOP_K);
        long searchUs = (System.nanoTime() - t0) / 1_000;
        List<Source> sources = new ArrayList<>();
        int n = 1;
        for (var h : hits) {
            Corpus.Chunk c = knowledge.chunks().get(h.ordinal());
            sources.add(new Source(n++, c.source(), c.title(), c.url(), h.score(), c.text()));
        }
        return new Retrieval(sources, embedMs, qTokens, searchUs);
    }

    /** The sources as the prompt shows them: numbered, with their titles. */
    public static String format(List<Source> sources) {
        StringBuilder sb = new StringBuilder();
        for (Source s : sources) {
            sb.append('[').append(s.n()).append("] ").append(s.title()).append('\n').append(s.text()).append("\n\n");
        }
        return sb.toString();
    }
}
