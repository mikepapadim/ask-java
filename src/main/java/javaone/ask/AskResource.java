package javaone.ask;

import io.smallrye.mutiny.Multi;
import io.smallrye.mutiny.infrastructure.Infrastructure;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.QueryParam;
import jakarta.ws.rs.core.MediaType;
import java.time.Duration;
import java.util.List;
import java.util.Map;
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
            Event sources = new Event("sources", prompt, r.sources(), Map.of(
                    "embedMillis", r.embedMillis(), "queryTokens", r.queryTokens(), "searchMicros", r.searchMicros(),
                    "indexSize", knowledge.store().size(), "coldModel", cold));
            long t0 = System.nanoTime();
            AtomicLong first = new AtomicLong(), last = new AtomicLong();
            AtomicInteger tokens = new AtomicInteger();
            // The jitLLM provider hands each decoded token to LangChain4j a character at a time: the characters of
            // one token arrive together, so a gap of more than a millisecond starts the next token.
            Multi<Event> answer = expert.ask(question, context)
                    .onItem().invoke(piece -> {
                        long now = System.nanoTime();
                        if (tokens.get() == 0) first.set(now);
                        if (tokens.get() == 0 || now - last.get() > 1_000_000) tokens.incrementAndGet();
                        last.set(now);
                    })
                    // one event per 30 ms for the page, not one per character
                    .group().intoLists().every(Duration.ofMillis(30))
                    .filter(l -> !l.isEmpty())
                    .map(l -> Event.token(String.join("", l)));
            Multi<Event> done = Multi.createFrom().item(() -> {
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
                        "totalMillis", (end - t0) / 1_000_000));
            });
            return Multi.createBy().concatenating().streams(Multi.createFrom().item(sources), answer, done);
        }).onFailure().recoverWithItem(t -> new Event("error", rootMessage(t), null, null))
                .runSubscriptionOn(Infrastructure.getDefaultWorkerPool());
    }

    /** The first line of the deepest cause's message: what the page shows when a request fails. */
    static String rootMessage(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null && c.getCause() != c) c = c.getCause();
        String m = c.getMessage() != null ? c.getMessage() : c.getClass().getSimpleName();
        return m.lines().findFirst().orElse(m).strip();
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
                "gpu", Gpu.name(),
                "startup", knowledge.startup(),
                "java", Runtime.version().toString());
    }
}
