package javaone.ask;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javaone.ask.corpus.Corpus;
import javaone.ask.store.JVectorStore;

/**
 * A LangChain4j {@link ContentRetriever}: the question is embedded on the GPU (Qwen3-Embedding, jitLLM), then the
 * JVector graph returns the nearest chunks. {@link #retrieveTimed} also says how long each step took.
 */
@ApplicationScoped
public class JavaDocsRetriever implements ContentRetriever {

    public static final int TOP_K = 5;
    /**
     * Candidates fetched from the graph before diversification: enough that five features survive the per-feature
     * cap when one feature (virtual threads: three JEPs) fills the nearest forty.
     */
    static final int CANDIDATES = 100;
    /** The beam of the search path drawn on the page's map. */
    static final int TRACE_BEAM = 40;
    /** At most this many chunks of one feature (all its JEPs): five sources should be more than one JEP's paragraphs. */
    static final int PER_SOURCE = 2;

    @Inject
    Knowledge knowledge;

    @Inject
    Telemetry telemetry;

    /**
     * One source of the answer. {@code release} is the JDK release that delivered it ("22", or "" when unknown);
     * {@code replaced} is the superseded JEP the search found first, when the source is its newer version.
     */
    public record Source(int n, int ordinal, String source, String title, String url, float score, String text, String release,
                         String replaced, String context) {}

    /** {@code query} is the question's vector. */
    public record Retrieval(List<Source> sources, long embedMillis, int queryTokens, long searchMicros, float[] query) {}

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
        telemetry.phase("embed");
        float[] q = emb.embedQuery(question);
        long embedMs = emb.lastMillis();
        int qTokens = emb.lastTokens();
        telemetry.phase("search");
        long t0 = System.nanoTime();
        List<JVectorStore.Hit> hits = knowledge.store().search(q, CANDIDATES);
        long searchUs = (System.nanoTime() - t0) / 1_000;
        List<Source> sources = pick(hits, q);
        return new Retrieval(sources, embedMs, qTokens, searchUs, q);
    }

    /**
     * The sources, from the graph's nearest chunks: at most {@link #PER_SOURCE} chunks of one feature (more only when
     * fewer than {@link #TOP_K} features are near), and the newest
     * delivered version of a feature in place of its earlier rounds. A question about calling C finds the incubator
     * and preview JEPs of the FFM API first (JDK 17-21), whose API names have since changed; the answer should come
     * from the final JEP 454 (JDK 22), so the hit is replaced by JEP 454's paragraph closest to the question.
     */
    List<Source> pick(List<JVectorStore.Hit> hits, float[] q) {
        record Pick(int ordinal, float score, String replaced) {}
        List<Pick> picks = new ArrayList<>();
        Set<Integer> taken = new HashSet<>();
        Map<String, Integer> perFeature = new HashMap<>();
        // first at most PER_SOURCE chunks per feature; when that leaves fewer than TOP_K (one or two features fill
        // the candidates), more paragraphs of the same features rather than fewer sources
        for (int cap : new int[] {PER_SOURCE, TOP_K}) {
            for (var h : hits) {
                if (picks.size() == TOP_K) break;
                Corpus.Chunk hit = knowledge.chunks().get(h.ordinal());
                String src = knowledge.newest(hit.source());
                if (perFeature.getOrDefault(src, 0) >= cap) continue;
                int ord = h.ordinal();
                float score = h.score();
                String replaced = null;
                if (!src.equals(hit.source())) {
                    ord = -1;
                    for (int c : knowledge.chunksOf(src)) {
                        if (taken.contains(c)) continue;
                        float s = knowledge.store().score(q, c);
                        if (ord < 0 || s > score) {
                            ord = c;
                            score = s;
                        }
                    }
                    if (ord < 0) continue;
                    replaced = hit.source();
                }
                if (!taken.add(ord)) continue;
                perFeature.merge(src, 1, Integer::sum);
                picks.add(new Pick(ord, score, replaced));
            }
        }
        picks.sort(Comparator.comparingDouble(p -> -p.score()));
        List<Source> out = new ArrayList<>();
        for (Pick p : picks) {
            Corpus.Chunk c = knowledge.chunks().get(p.ordinal());
            var jep = knowledge.jep(c.source());
            out.add(new Source(out.size() + 1, p.ordinal(), c.source(), c.title(), c.url(), p.score(), c.text(),
                    jep != null ? jep.release() : "", p.replaced(), jep != null ? Corpus.context(jep) : ""));
        }
        return out;
    }

    /** The sources as the prompt shows them: numbered, with their titles. */
    public static String format(List<Source> sources) {
        StringBuilder sb = new StringBuilder();
        for (Source s : sources) {
            sb.append('[').append(s.n()).append("] ").append(s.title());
            if (!s.context().isEmpty()) sb.append(" (").append(s.context()).append(')');
            sb.append('\n').append(s.text()).append("\n\n");
        }
        return sb.toString();
    }
}
