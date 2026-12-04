package javaone.ask;

import io.smallrye.mutiny.Multi;
import io.smallrye.mutiny.infrastructure.Infrastructure;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.QueryParam;
import jakarta.ws.rs.core.MediaType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import javaone.ask.corpus.Corpus;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import org.jboss.resteasy.reactive.RestStreamElementType;

/**
 * {@code GET /api/ask?q=...}: a server-sent event stream. First the sources (with the GPU embedding and JVector
 * search times), then the answer token by token, then the generation's numbers.
 */
@Path("/api")
public class AskResource {

    @Inject
    JavaDocsRetriever retriever;

    @Inject
    JavaExpert expert;

    @Inject
    Knowledge knowledge;

    @Inject
    Telemetry telemetry;

    /** Hops of the search trace sent to the page's map (the first ones are the interesting ones). */
    static final int TRACE_HOPS = 160;

    /** The chat model loads with the first question (the provider is lazy): that answer starts later. */
    private static final AtomicBoolean CHAT_MODEL_LOADED = new AtomicBoolean();

    /** One event on the stream; {@code type} says which fields are set. */
    public record Event(String type, String text, List<JavaDocsRetriever.Source> sources, Map<String, Object> stats) {
        static Event token(String t) {
            return new Event("token", t, null, null);
        }
    }

    @GET
    @Path("/ask")
    @Produces(MediaType.SERVER_SENT_EVENTS)
    @RestStreamElementType(MediaType.APPLICATION_JSON)
    public Multi<Event> ask(@QueryParam("q") String question) {
        return Multi.createFrom().deferred(() -> {
            var r = retriever.retrieveTimed(question);
            String context = JavaDocsRetriever.format(r.sources());
            boolean cold = !CHAT_MODEL_LOADED.getAndSet(true);
            // what the model is given, as the AI service's templates put it together
            String prompt = "SYSTEM: " + JavaExpert.SYSTEM + "\n\nUSER: Sources:\n" + context + "Question: " + question;
            // for the map: where the question lands and the path a best-first search takes to its neighbours
            // (traced after the timed search, so it adds nothing to the numbers above)
            var trace = knowledge.store().trace(r.query(), JavaDocsRetriever.CANDIDATES, TRACE_HOPS);
            Map<String, Object> stats = new LinkedHashMap<>();
            stats.put("embedMillis", r.embedMillis());
            stats.put("queryTokens", r.queryTokens());
            stats.put("searchMicros", r.searchMicros());
            stats.put("indexSize", knowledge.store().size());
            stats.put("coldModel", cold);
            stats.put("map", Map.of("query", knowledge.map().project(r.query()), "hops", trace.hops(), "visited", trace.visited()));
            Event sources = new Event("sources", prompt, r.sources(), stats);
            telemetry.phase("prefill");
            long t0 = System.nanoTime();
            long wall0 = System.currentTimeMillis() - r.embedMillis();
            AtomicLong first = new AtomicLong(), last = new AtomicLong();
            AtomicInteger tokens = new AtomicInteger();
            // The jitLLM provider hands each decoded token to LangChain4j a character at a time: the characters of
            // one token arrive together, so a gap of more than a millisecond starts the next token.
            Multi<Event> answer = expert.ask(question, context)
                    .onItem().invoke(piece -> {
                        long now = System.nanoTime();
                        if (tokens.get() == 0) {
                            first.set(now);
                            telemetry.phase("decode");
                        }
                        if (tokens.get() == 0 || now - last.get() > 1_000_000) {
                            tokens.incrementAndGet();
                            telemetry.token();
                        }
                        last.set(now);
                    })
                    // one event per 30 ms for the page, not one per character
                    .group().intoLists().every(Duration.ofMillis(30))
                    .filter(l -> !l.isEmpty())
                    .map(l -> Event.token(String.join("", l)));
            Multi<Event> done = Multi.createFrom().item(() -> {
                telemetry.phase("idle");
                long end = System.nanoTime();
                double genS = (last.get() - first.get()) / 1e9;
                double tps = tokens.get() > 1 && genS > 0 ? (tokens.get() - 1) / genS : 0;
                long ttft = (first.get() - t0) / 1_000_000;
                System.out.printf("Q %s%n  embed %d ms (GPU) · search %.1f ms over %,d chunks (CPU) · sources %s%n"
                                + "  Qwen3.8-27B (GPU): first token %,d ms%s · %d tokens at %.1f tok/s%n",
                        question, r.embedMillis(), r.searchMicros() / 1000.0, knowledge.store().size(),
                        r.sources().stream().map(JavaDocsRetriever.Source::source).distinct().toList(),
                        ttft, cold ? " (incl. loading the model)" : "", tokens.get(), tps);
                return new Event("done", null, null, Map.of(
                        "ttftMillis", ttft,
                        "tokens", tokens.get(),
                        "tokensPerSecond", tps,
                        "totalMillis", (end - t0) / 1_000_000,
                        "gpu", gpuPeaks(wall0)));
            });
            return Multi.createBy().concatenating().streams(Multi.createFrom().item(sources), answer, done);
        }).onCancellation().invoke(() -> telemetry.phase("idle"))
                .onFailure().recoverWithItem(t -> {
                    telemetry.phase("idle");
                    return new Event("error", rootMessage(t), null, null);
                })
                .runSubscriptionOn(Infrastructure.getDefaultWorkerPool());
    }

    /** The GPU's busiest moments since {@code sinceMillis}, from the telemetry samples (empty without nvidia-smi). */
    Map<String, Object> gpuPeaks(long sinceMillis) {
        int util = 0;
        double power = 0;
        long mem = 0, total = 0;
        int n = 0;
        for (var s : telemetry.history()) {
            if (s.t() < sinceMillis) continue;
            n++;
            util = Math.max(util, s.util());
            power = Math.max(power, s.powerW());
            mem = Math.max(mem, s.memUsedMiB());
            total = s.memTotalMiB();
        }
        if (n == 0) return Map.of();
        return Map.of("peakUtil", util, "peakPowerW", power, "memUsedMiB", mem, "memTotalMiB", total, "samples", n);
    }

    /** The first line of the deepest cause's message: what the page shows when a request fails. */
    static String rootMessage(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null && c.getCause() != c) c = c.getCause();
        String m = c.getMessage() != null ? c.getMessage() : c.getClass().getSimpleName();
        return m.lines().findFirst().orElse(m).strip();
    }

    /**
     * The map, once per page: every chunk's position (float32 x, y pairs, little-endian, base64), its area and its
     * JEP (indexes into {@code areas} and {@code jeps}), and how the projection was made.
     */
    @GET
    @Path("/map")
    @Produces(MediaType.APPLICATION_JSON)
    public Map<String, Object> map() {
        var chunks = knowledge.chunks();
        float[] pts = knowledge.map().points();
        ByteBuffer xy = ByteBuffer.allocate(pts.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float f : pts) xy.putFloat(f);
        List<Map<String, String>> jeps = new ArrayList<>();
        Map<String, Integer> jepIndex = new HashMap<>();
        ByteBuffer jep = ByteBuffer.allocate(chunks.size() * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (var c : chunks) {
            int j = jepIndex.computeIfAbsent(c.source(), k -> {
                jeps.add(Map.of("id", c.source(), "title", c.title(), "url", c.url()));
                return jeps.size() - 1;
            });
            jep.putShort((short) j);
        }
        var rep = knowledge.map().report;
        return Map.of(
                "n", chunks.size(),
                "xy", Base64.getEncoder().encodeToString(xy.array()),
                "area", Base64.getEncoder().encodeToString(knowledge.areas()),
                "jep", Base64.getEncoder().encodeToString(jep.array()),
                "areas", Corpus.AREAS,
                "jeps", jeps,
                "projection", Map.of("where", rep.where(), "millis", rep.millis(), "iterations", rep.iterations()));
    }

    /** GPU samples, every half second: the last two minutes first, then live. */
    @GET
    @Path("/telemetry")
    @Produces(MediaType.SERVER_SENT_EVENTS)
    @RestStreamElementType(MediaType.APPLICATION_JSON)
    public Multi<Telemetry.Sample> telemetry() {
        return telemetry.stream();
    }

    /** What runs where, for the page's header. */
    @GET
    @Path("/status")
    @Produces(MediaType.APPLICATION_JSON)
    public Map<String, Object> status() {
        var rep = knowledge.store().report;
        return Map.of(
                "chunks", knowledge.chunks().size(),
                "index", Map.of("where", rep.where(), "millis", rep.millis(), "size", rep.size(), "dimension", rep.dimension(), "detail", rep.detail()),
                "embedding", Map.of("model", knowledge.embedder().name(), "loadMillis", knowledge.embedder().loadMillis, "dimension", knowledge.embedder().dimension()),
                "gpu", telemetry.gpu(),
                "map", Map.of("where", knowledge.map().report.where(), "millis", knowledge.map().report.millis(),
                        "launches", knowledge.map().report.iterations() * 4),
                "startup", knowledge.startup(),
                "java", Runtime.version().toString());
    }
}
