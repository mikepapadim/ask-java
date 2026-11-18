package javaone.ask;

import io.smallrye.mutiny.Multi;
import io.smallrye.mutiny.infrastructure.Infrastructure;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.QueryParam;
import jakarta.ws.rs.core.MediaType;
import java.util.List;
import java.util.Map;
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
            Event sources = new Event("sources", null, r.sources(), Map.of(
                    "embedMillis", r.embedMillis(), "queryTokens", r.queryTokens(), "searchMicros", r.searchMicros(),
                    "indexSize", knowledge.store().size()));
            long t0 = System.nanoTime();
            AtomicLong first = new AtomicLong();
            AtomicInteger pieces = new AtomicInteger();
            Multi<Event> tokens = expert.ask(question, JavaDocsRetriever.format(r.sources()))
                    .onItem().invoke(t -> {
                        if (pieces.getAndIncrement() == 0) first.set(System.nanoTime());
                    })
                    .map(Event::token);
            Multi<Event> done = Multi.createFrom().item(() -> {
                long end = System.nanoTime();
                double genS = (end - first.get()) / 1e9;
                return new Event("done", null, null, Map.of(
                        "ttftMillis", (first.get() - t0) / 1_000_000,
                        "pieces", pieces.get(),
                        "piecesPerSecond", pieces.get() > 1 && genS > 0 ? (pieces.get() - 1) / genS : 0,
                        "totalMillis", (end - t0) / 1_000_000));
            });
            return Multi.createBy().concatenating().streams(Multi.createFrom().item(sources), tokens, done);
        }).runSubscriptionOn(Infrastructure.getDefaultWorkerPool());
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
                "embedding", Map.of("model", "Qwen3-Embedding-0.6B (Q8_0)", "loadMillis", knowledge.embedder().loadMillis, "dimension", knowledge.embedder().dimension()),
                "gpu", Gpu.name(),
                "java", Runtime.version().toString());
    }
}
